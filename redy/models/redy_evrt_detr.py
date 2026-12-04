"""ReDy instantiation on EvRT-DETR (ReDy^EvRT-DETR, Table 1, Appendix C.1 Table 1).

Implements the complete path-level lightweight architecture matching EvRT-DETR's
three-scale feature and recurrent-state interfaces:
    - LightweightSpatialBackbone (~0.57M params)
    - LightweightHybridEncoder   (~0.60M params)
    - DepthwiseSeparableConvLSTM (~1.79M params)
    Total lightweight path:      ~2.96M params.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from redy.allocator import AllocationDecision, ReDyAllocator, extract_representation

EvRTMemory = List[Optional[List[Dict[str, torch.Tensor]]]]


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm operating on NCHW tensors."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2).contiguous()


class ConvNormAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        activate: bool = True,
    ) -> None:
        modules: List[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activate:
            modules.append(nn.SiLU(inplace=True))
        super().__init__(*modules)


class LightweightStageBlock(nn.Module):
    """LayerNorm + 3x3 depthwise conv + 1/2 bottleneck pointwise residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels // 2
        self.norm = LayerNorm2d(channels)
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=True
        )
        self.pointwise_down = nn.Conv2d(channels, hidden, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.pointwise_up = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.norm(x)
        y = self.depthwise(y)
        y = self.pointwise_up(self.act(self.pointwise_down(y)))
        return residual + y


class LightweightSpatialBackbone(nn.Module):
    """Four-stage spatial hierarchy (64/128/256/512) outputting 1/8, 1/16, 1/32 features (~0.57M params)."""

    stage_channels = (64, 128, 256, 512)

    def __init__(self, input_channels: int = 20) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvNormAct(input_channels, 32, 3, stride=2),
            ConvNormAct(32, 32, 3),
            ConvNormAct(32, 64, 3),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        transitions: List[nn.Module] = [nn.Identity()]
        for in_c, out_c in zip(self.stage_channels[:-1], self.stage_channels[1:]):
            transitions.append(ConvNormAct(in_c, out_c, kernel_size=1, stride=2))
        self.transitions = nn.ModuleList(transitions)
        self.blocks = nn.ModuleList(
            [LightweightStageBlock(c) for c in self.stage_channels]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feat = self.stem(x)
        outputs: List[torch.Tensor] = []
        for idx, (transition, block) in enumerate(zip(self.transitions, self.blocks)):
            feat = block(transition(feat))
            if idx >= 1:
                outputs.append(feat)
        return outputs


class ContextFusionBlock(nn.Module):
    """Depthwise context fusion block with 2x pointwise expansion."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.norm = LayerNorm2d(channels)
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
            bias=True,
        )
        self.pointwise_expand = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.pointwise_project = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.norm(x)
        y = self.depthwise(y)
        y = self.pointwise_project(self.act(self.pointwise_expand(y)))
        return residual + y


class LightweightDownsample(nn.Sequential):
    def __init__(self, channels: int) -> None:
        super().__init__(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=channels,
                bias=True,
            ),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
        )


class LightweightHybridEncoder(nn.Module):
    """Lightweight HybridEncoder with internal width 128 and 256-ch outputs (~0.60M params)."""

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (128, 256, 512),
        width: int = 128,
        output_channels: int = 256,
    ) -> None:
        super().__init__()
        self.input_projections = nn.ModuleList(
            [nn.Conv2d(c, width, kernel_size=1, bias=True) for c in in_channels]
        )
        self.coarse_context = ContextFusionBlock(width, kernel_size=7)
        self.top_down_blocks = nn.ModuleList([ContextFusionBlock(width) for _ in range(2)])
        self.downsamples = nn.ModuleList([LightweightDownsample(width) for _ in range(2)])
        self.bottom_up_blocks = nn.ModuleList([ContextFusionBlock(width) for _ in range(2)])
        self.output_projections = nn.ModuleList(
            [nn.Conv2d(width, output_channels, kernel_size=1, bias=True) for _ in range(3)]
        )

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        if len(features) != 3:
            raise ValueError(f"Expected 3 spatial feature scales, got {len(features)}")
        p3, p4, p5 = [proj(f) for proj, f in zip(self.input_projections, features)]

        p5 = self.coarse_context(p5)
        td4 = self.top_down_blocks[0](p4 + F.interpolate(p5, size=p4.shape[-2:], mode="nearest"))
        td3 = self.top_down_blocks[1](p3 + F.interpolate(td4, size=p3.shape[-2:], mode="nearest"))

        bu4 = self.bottom_up_blocks[0](td4 + self.downsamples[0](td3))
        bu5 = self.bottom_up_blocks[1](p5 + self.downsamples[1](bu4))

        return [proj(f) for proj, f in zip(self.output_projections, (td3, bu4, bu5))]


class DepthwiseSeparableConvLSTMCell(nn.Module):
    """256-channel depthwise-separable ConvLSTM cell."""

    def __init__(self, channels: int = 256) -> None:
        super().__init__()
        joined = channels * 2
        self.depthwise = nn.Conv2d(
            joined, joined, kernel_size=3, padding=1, groups=joined, bias=True
        )
        self.gates = nn.Conv2d(joined, channels * 4, kernel_size=1, bias=True)

    def forward(
        self,
        feature: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        joined = torch.cat((feature, hidden), dim=1)
        i_gate, f_gate, o_gate, g_gate = self.gates(self.depthwise(joined)).chunk(4, dim=1)
        new_cell = torch.sigmoid(f_gate) * cell + torch.sigmoid(i_gate) * torch.tanh(g_gate)
        new_hidden = torch.sigmoid(o_gate) * torch.tanh(new_cell)
        return new_hidden, new_cell


class DepthwiseSeparableConvLSTM(nn.Module):
    """Three-scale depthwise-separable ConvLSTM matching EvRT-DETR memory (~1.79M params)."""

    def __init__(self, channels: int = 256, num_scales: int = 3) -> None:
        super().__init__()
        self.cells = nn.ModuleList(
            [DepthwiseSeparableConvLSTMCell(channels) for _ in range(num_scales)]
        )
        self.output_projections = nn.ModuleList(
            [nn.Conv2d(channels, channels, kernel_size=1, bias=True) for _ in range(num_scales)]
        )

    def forward(
        self,
        features: List[torch.Tensor],
        memory: EvRTMemory,
    ) -> Tuple[List[torch.Tensor], EvRTMemory]:
        if len(features) != len(self.cells) or len(memory) != len(self.cells):
            raise ValueError(f"Expected {len(self.cells)} scales, got {len(features)} / {len(memory)}")

        outputs: List[torch.Tensor] = []
        new_memory: EvRTMemory = []
        for feat, scale_mem, cell, proj in zip(
            features, memory, self.cells, self.output_projections
        ):
            if scale_mem is None or len(scale_mem) != 1:
                raise ValueError("Expected one hidden/cell state dict per scale")
            prev = scale_mem[0]
            h_t, c_t = cell(feat, prev["hidden"], prev["cell"])
            outputs.append(feat + proj(h_t))
            new_memory.append([{"hidden": h_t, "cell": c_t}])
        return outputs, new_memory


class LightweightEvRTDETRPath(nn.Module):
    """Complete lightweight path for EvRT-DETR (Appendix C.1 Table 1: 2.96M params)."""

    def __init__(self, input_channels: int = 20) -> None:
        super().__init__()
        self.spatial_backbone = LightweightSpatialBackbone(input_channels=input_channels)
        self.hybrid_encoder = LightweightHybridEncoder()
        self.temporal_module = DepthwiseSeparableConvLSTM()

    def forward(
        self,
        x: torch.Tensor,
        memory: EvRTMemory,
    ) -> Tuple[List[torch.Tensor], EvRTMemory, torch.Tensor]:
        spatial = self.spatial_backbone(x)
        encoded = self.hybrid_encoder(spatial)
        z_light = extract_representation(encoded, channels_last=False)
        temporal_features, new_memory = self.temporal_module(encoded, memory)
        return temporal_features, new_memory, z_light

    def parameter_breakdown(self) -> Dict[str, int]:
        spatial = sum(p.numel() for p in self.spatial_backbone.parameters())
        encoder = sum(p.numel() for p in self.hybrid_encoder.parameters())
        temporal = sum(p.numel() for p in self.temporal_module.parameters())
        return {
            "lightweight_spatial_backbone": spatial,
            "lightweight_hybrid_encoder": encoder,
            "depthwise_separable_convlstm": temporal,
            "complete_lightweight_path": spatial + encoder + temporal,
        }


class ReDyEvRTDETRDetector(nn.Module):
    """Dual-path ReDy wrapper pairing an official EvRT-DETR pipeline with LightweightEvRTDETRPath."""

    def __init__(
        self,
        full_spatial: nn.Module,
        full_encoder: nn.Module,
        full_temporal: nn.Module,
        shared_decoder: nn.Module,
        input_channels: int = 20,
        freeze_full_detector: bool = True,
    ) -> None:
        super().__init__()
        self.full_spatial = full_spatial
        self.full_encoder = full_encoder
        self.full_temporal = full_temporal
        self.shared_decoder = shared_decoder
        self.lightweight_path = LightweightEvRTDETRPath(input_channels=input_channels)

        if freeze_full_detector:
            for mod in (
                self.full_spatial,
                self.full_encoder,
                self.full_temporal,
                self.shared_decoder,
            ):
                for param in mod.parameters():
                    param.requires_grad_(False)

    def forward_full_path(
        self, x: torch.Tensor, memory: EvRTMemory
    ) -> Tuple[List[torch.Tensor], EvRTMemory]:
        encoded = self.full_encoder(self.full_spatial(x))
        return self.full_temporal(encoded, memory)

    @torch.inference_mode()
    def forward_step(
        self,
        x: torch.Tensor,
        prev_memory: EvRTMemory,
        allocator: ReDyAllocator,
        run_decoder: bool = True,
    ) -> Tuple[Optional[Dict[str, torch.Tensor]], EvRTMemory, AllocationDecision]:
        light_features, light_memory, z_light = self.lightweight_path(x, prev_memory)
        decision = allocator.step(z_light)

        if decision.use_full_backbone:
            features, committed_memory = self.forward_full_path(x, prev_memory)
        else:
            features, committed_memory = light_features, light_memory

        decoded = self.shared_decoder(features) if run_decoder else None
        return decoded, committed_memory, decision

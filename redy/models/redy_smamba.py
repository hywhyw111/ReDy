"""ReDy instantiation on SMamba (ReDy^SMamba, Table 1, Table 2, Appendix C.1)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from redy.allocator import AllocationDecision, ReDyAllocator, extract_representation
from redy.models.lightweight_block import build_lightweight_blocks
from redy.models.redy_rvt import (
    BackboneFeatures,
    RecurrentStates,
    detach_recurrent_states,
    states_to_backbone_features,
)


class ReDySMambaDetector(nn.Module):
    """Dual-path ReDy instantiation on an official SMamba detector (Appendix C.1).

    Full backbone F_F:
        patch/pos embed -> sparse Mamba/SCMM blocks -> ConvLSTM -> downsample
    Lightweight backbone F_L:
        patch/pos embed -> LightweightBlock         -> ConvLSTM -> downsample

    Both paths share the pretrained embedding, downsampling layers, ConvLSTM units,
    PAFPN, YOLOX head, and four-stage recurrent state interface.
    """

    def __init__(
        self,
        full_detector: nn.Module,
        stage_dims: Optional[Sequence[int]] = None,
        bottleneck_ratio: float = 0.5,
        layer_scale_init: float = 1e-3,
        freeze_full_detector: bool = True,
    ) -> None:
        super().__init__()
        self.full_detector = full_detector
        self.stages = list(self.full_detector.backbone.stages)

        if stage_dims is None:
            stage_dims = [int(d) for d in self.full_detector.backbone.stage_dims]
        self.stage_dims = [int(d) for d in stage_dims]

        self.lightweight_blocks = build_lightweight_blocks(
            stage_dims=self.stage_dims,
            bottleneck_ratio=bottleneck_ratio,
            layer_scale_init=layer_scale_init,
            channels_last=False,
        )

        if freeze_full_detector:
            for param in self.full_detector.parameters():
                param.requires_grad_(False)

    def lightweight_parameter_count(self) -> int:
        return sum(p.numel() for p in self.lightweight_blocks.parameters())

    def forward_full_backbone(
        self,
        x: torch.Tensor,
        prev_states: Optional[RecurrentStates] = None,
    ) -> Tuple[BackboneFeatures, RecurrentStates]:
        features, states = self.full_detector.forward_backbone(
            x=x, previous_states=prev_states
        )
        return features, states

    def forward_lightweight_backbone(
        self,
        x: torch.Tensor,
        prev_states: Optional[RecurrentStates] = None,
        return_representation: bool = True,
    ) -> Tuple[BackboneFeatures, RecurrentStates, Optional[torch.Tensor]]:
        backbone = self.full_detector.backbone
        feat = backbone.patch_embed(x)
        if getattr(backbone, "pos_embed", None) is not None:
            pos = backbone.pos_embed
            if not getattr(backbone, "channel_first", True):
                pos = pos.permute(0, 2, 3, 1)
            feat = feat + pos

        states: RecurrentStates = []
        pre_recurrence_features: List[torch.Tensor] = []

        for stage_idx, (stage, light_block) in enumerate(
            zip(self.stages, self.lightweight_blocks)
        ):
            q_nchw = light_block(feat)
            if return_representation:
                pre_recurrence_features.append(q_nchw)
            prev_stage = prev_states[stage_idx] if prev_states is not None else None
            h_t, c_t = stage.lstm(q_nchw, prev_stage)
            states.append((h_t, c_t))
            feat = stage.downsample(h_t)

        z_light = (
            extract_representation(pre_recurrence_features, channels_last=False)
            if return_representation
            else None
        )
        return states_to_backbone_features(states), states, z_light

    def forward_detect(
        self,
        backbone_features: BackboneFeatures,
        targets: Optional[torch.Tensor] = None,
    ):
        return self.full_detector.forward_detect(
            backbone_features=backbone_features, targets=targets
        )

    @torch.inference_mode()
    def forward_step(
        self,
        x: torch.Tensor,
        prev_states: Optional[RecurrentStates],
        allocator: ReDyAllocator,
        run_detection: bool = True,
    ) -> Tuple[Optional[torch.Tensor], RecurrentStates, AllocationDecision]:
        light_features, light_states, z_light = self.forward_lightweight_backbone(
            x, prev_states, return_representation=True
        )
        decision = allocator.step(z_light)

        if decision.use_full_backbone or prev_states is None:
            features, full_states = self.forward_full_backbone(x, prev_states)
            committed_states = detach_recurrent_states(full_states)
        else:
            features = light_features
            committed_states = detach_recurrent_states(light_states)

        predictions = None
        if run_detection:
            predictions, _ = self.forward_detect(features)
        return predictions, committed_states, decision

    def save_lightweight_checkpoint(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.lightweight_blocks.state_dict(), path)

    def load_lightweight_checkpoint(
        self,
        path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
    ) -> None:
        state = torch.load(path, map_location=map_location, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        remapped = {
            k.replace(".scale", ".layer_scale") if k.endswith(".scale") else k: v
            for k, v in state.items()
        }
        self.lightweight_blocks.load_state_dict(remapped, strict=True)

"""ReDy instantiation on RVT (ReDy^RVT, primary backbone in Table 1, Fig. 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from redy.allocator import (
    AllocationDecision,
    CausalBaselineAllocator,
    ReDyAllocator,
    extract_representation,
)
from redy.models.lightweight_block import build_lightweight_blocks


def _nhwc_to_nchw(x: torch.Tensor) -> torch.Tensor:
    return x.permute(0, 3, 1, 2).contiguous()

RecurrentState = Tuple[torch.Tensor, torch.Tensor]
RecurrentStates = List[RecurrentState]
BackboneFeatures = Dict[int, torch.Tensor]
AllocatorType = Union[ReDyAllocator, CausalBaselineAllocator]


def detach_recurrent_states(states: RecurrentStates) -> RecurrentStates:
    """Detach hidden and cell states across all stages."""
    return [(h.detach(), c.detach()) for h, c in states]


def states_to_backbone_features(states: RecurrentStates) -> BackboneFeatures:
    """Map stage-wise ConvLSTM hidden states to PAFPN input dict {1: h1, ..., L: hL}."""
    return {stage_idx + 1: state[0] for stage_idx, state in enumerate(states)}


class ReDyRVTDetector(nn.Module):
    """Dual-path ReDy wrapper around a pretrained RVT detector (Fig. 3 & Fig. 4).

    Full backbone F_F:
        x^(l) -> Downsample^(l) -> MaxViT^(l) -> ConvLSTM^(l)
    Lightweight backbone F_L:
        x^(l) -> Downsample^(l) -> LightweightBlock^(l) -> ConvLSTM^(l)

    Both paths share the pretrained downsampling layers, ConvLSTM units, PAFPN,
    and YOLOX detection head. Only the four LightweightBlock modules (0.362M
    parameters for RVT-B) are trainable during two-stage distillation.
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
            if hasattr(self.full_detector.backbone, "stage_dims"):
                stage_dims = [int(d) for d in self.full_detector.backbone.stage_dims]
            else:
                stage_dims = [64, 128, 256, 512]
        self.stage_dims = [int(d) for d in stage_dims]

        self.lightweight_blocks = build_lightweight_blocks(
            stage_dims=self.stage_dims,
            bottleneck_ratio=bottleneck_ratio,
            layer_scale_init=layer_scale_init,
            channels_last=True,
        )

        if freeze_full_detector:
            self.freeze_full_detector()

    def freeze_full_detector(self) -> None:
        """Freeze F_F, shared recurrent units {R^(l)}, and shared detector D."""
        for param in self.full_detector.parameters():
            param.requires_grad_(False)

    def lightweight_parameter_count(self) -> int:
        return sum(p.numel() for p in self.lightweight_blocks.parameters())

    def full_parameter_count(self) -> int:
        return sum(p.numel() for p in self.full_detector.parameters())

    def forward_full_backbone(
        self,
        x: torch.Tensor,
        prev_states: Optional[RecurrentStates] = None,
    ) -> Tuple[BackboneFeatures, RecurrentStates]:
        """Run full backbone F_F(x_t, h_{t-1}) -> (f_t^F, h_t^F) (Eq. 4)."""
        features, states = self.full_detector.forward_backbone(
            x=x, previous_states=prev_states
        )
        return features, states

    def forward_full_with_stage_features(
        self,
        x: torch.Tensor,
        prev_states: Optional[RecurrentStates] = None,
    ) -> Tuple[BackboneFeatures, RecurrentStates, List[torch.Tensor], List[torch.Tensor]]:
        """Run F_F stage-by-stage, returning downsampled inputs u_t^F and pre-LSTM features q_t^F."""
        states: RecurrentStates = []
        downsampled_inputs: List[torch.Tensor] = []
        pre_recurrence_features: List[torch.Tensor] = []
        feat = x

        for stage_idx, stage in enumerate(self.stages):
            u_nhwc = stage.downsample_cf2cl(feat)
            downsampled_inputs.append(u_nhwc.detach())
            q_nhwc = u_nhwc
            for block in stage.att_blocks:
                q_nhwc = block(q_nhwc)
            pre_recurrence_features.append(q_nhwc.detach())
            q_nchw = _nhwc_to_nchw(q_nhwc)
            prev_stage = prev_states[stage_idx] if prev_states is not None else None
            h_t, c_t = stage.lstm(q_nchw, prev_stage)
            states.append((h_t, c_t))
            feat = h_t

        return (
            states_to_backbone_features(states),
            states,
            downsampled_inputs,
            pre_recurrence_features,
        )

    def forward_lightweight_from_downsampled(
        self,
        downsampled_inputs: Sequence[torch.Tensor],
        prev_states: Optional[RecurrentStates] = None,
    ) -> RecurrentStates:
        """Teacher-forced lightweight transition for Phase A distillation (Eq. 8)."""
        states: RecurrentStates = []
        for stage_idx, (stage, light_block) in enumerate(
            zip(self.stages, self.lightweight_blocks)
        ):
            q_nhwc = light_block(downsampled_inputs[stage_idx])
            q_nchw = _nhwc_to_nchw(q_nhwc)
            prev_stage = prev_states[stage_idx] if prev_states is not None else None
            h_t, c_t = stage.lstm(q_nchw, prev_stage)
            states.append((h_t, c_t))
        return states

    def forward_lightweight_backbone(
        self,
        x: torch.Tensor,
        prev_states: Optional[RecurrentStates] = None,
        return_representation: bool = True,
    ) -> Tuple[BackboneFeatures, RecurrentStates, Optional[torch.Tensor]]:
        """Run lightweight backbone F_L(x_t, h_{t-1}) -> (f_t^L, h_t^L, z_t^L) (Eq. 3 & 14)."""
        states: RecurrentStates = []
        pre_recurrence_features: List[torch.Tensor] = []
        feat = x

        for stage_idx, (stage, light_block) in enumerate(
            zip(self.stages, self.lightweight_blocks)
        ):
            u_nhwc = stage.downsample_cf2cl(feat)
            q_nhwc = light_block(u_nhwc)
            if return_representation:
                pre_recurrence_features.append(q_nhwc)
            q_nchw = _nhwc_to_nchw(q_nhwc)
            prev_stage = prev_states[stage_idx] if prev_states is not None else None
            h_t, c_t = stage.lstm(q_nchw, prev_stage)
            states.append((h_t, c_t))
            feat = h_t

        z_light = (
            extract_representation(pre_recurrence_features, channels_last=True)
            if return_representation
            else None
        )
        return states_to_backbone_features(states), states, z_light

    def forward_detect(
        self,
        backbone_features: BackboneFeatures,
        targets: Optional[torch.Tensor] = None,
    ):
        """Run shared neck and YOLOX detection head D(f_t) (Eq. 6)."""
        return self.full_detector.forward_detect(
            backbone_features=backbone_features, targets=targets
        )

    @torch.inference_mode()
    def forward_step(
        self,
        x: torch.Tensor,
        prev_states: Optional[RecurrentStates],
        allocator: AllocatorType,
        state_update: str = "lightweight",
        run_detection: bool = True,
    ) -> Tuple[Optional[torch.Tensor], RecurrentStates, AllocationDecision]:
        """Execute one causal online inference window (Algorithm 2).

        Args:
            x: Padded event window tensor x_t of shape [1, C, H, W].
            prev_states: Shared recurrent state h_{t-1} from previous window (or None).
            allocator: ReDyAllocator or CausalBaselineAllocator.
            state_update: 'lightweight' (default ReDy) or 'frozen' (Table 3 ablation,
                which retains h_{t-1} unchanged when a_t = 0).
            run_detection: Whether to run shared detection module D(f_t).

        Returns:
            (predictions, committed_states, decision)
        """
        if state_update not in ("lightweight", "frozen"):
            raise ValueError(f"state_update must be 'lightweight' or 'frozen', got {state_update!r}")

        # Periodic / random baselines do not require z_t^L before deciding a_t.
        if isinstance(allocator, CausalBaselineAllocator) and allocator.method in (
            "periodic",
            "random",
            "event_count",
            "voxel_diff",
        ):
            decision = allocator.step(event_tensor=x)
            if decision.use_full_backbone or prev_states is None:
                features, full_states = self.forward_full_backbone(x, prev_states)
                committed_states = detach_recurrent_states(full_states)
            elif state_update == "frozen":
                committed_states = prev_states
                features = states_to_backbone_features(committed_states)
            else:
                features, light_states, _ = self.forward_lightweight_backbone(
                    x, prev_states, return_representation=False
                )
                committed_states = detach_recurrent_states(light_states)
        else:
            # Standard Algorithm 2: always compute lightweight candidate (f_t^L, h_t^L, z_t^L).
            light_features, light_states, z_light = self.forward_lightweight_backbone(
                x, prev_states, return_representation=True
            )
            decision = allocator.step(z_light=z_light)

            if decision.use_full_backbone or prev_states is None:
                # Reprocess the same window from the same previous committed state h_{t-1}.
                features, full_states = self.forward_full_backbone(x, prev_states)
                committed_states = detach_recurrent_states(full_states)
            elif state_update == "frozen":
                committed_states = prev_states
                features = states_to_backbone_features(committed_states)
            else:
                committed_states = detach_recurrent_states(light_states)
                features = light_features

        predictions = None
        if run_detection:
            predictions, _ = self.forward_detect(features)
        return predictions, committed_states, decision

    def save_lightweight_checkpoint(self, path: Union[str, Path]) -> None:
        """Save only the distilled lightweight block weights (theta_L)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.lightweight_blocks.state_dict(), path)

    def load_lightweight_checkpoint(
        self,
        path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
    ) -> None:
        """Load distilled lightweight block weights (supports both clean and legacy keys)."""
        state = torch.load(path, map_location=map_location, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        # Map legacy `scale` parameter name to `layer_scale` if loading an older checkpoint.
        remapped = {
            k.replace(".scale", ".layer_scale") if k.endswith(".scale") else k: v
            for k, v in state.items()
        }
        self.lightweight_blocks.load_state_dict(remapped, strict=True)

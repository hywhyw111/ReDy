"""Lightweight spatial block A^(l) used by the ReDy lightweight backbone (Fig. 4, Eq. 7)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class LightweightBlock(nn.Module):
    """Lightweight spatial transform replacing expensive attention/SSM blocks.

    Architecture (Section "Lightweight Backbone Distillation", Fig. 4):
        LayerNorm -> 3x3 Depthwise Conv -> 1x1 Pointwise Conv (C -> C/2)
        -> GELU -> 1x1 Pointwise Conv (C/2 -> C) -> Channel-wise LayerScale
        -> Residual connection.

    For RVT-B stage dimensions [64, 128, 256, 512], the four lightweight blocks
    introduce 0.362M parameters in total.

    Args:
        dim: Number of feature channels C at stage l.
        bottleneck_ratio: Channel reduction ratio for the pointwise MLP (default: 0.5).
        layer_scale_init: Initial value for channel-wise LayerScale (default: 1e-3).
        channels_last: If True, expects/returns [B, H, W, C] (RVT / SAST-CB).
            If False, expects/returns [B, C, H, W] (SMamba).
    """

    def __init__(
        self,
        dim: int,
        bottleneck_ratio: float = 0.5,
        layer_scale_init: float = 1e-3,
        channels_last: bool = True,
    ) -> None:
        super().__init__()
        hidden_dim = max(1, int(dim * bottleneck_ratio))
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.channels_last = channels_last

        self.norm = nn.LayerNorm(dim)
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.pw_down = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.act = nn.GELU()
        self.pw_up = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        self.layer_scale = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.channels_last:
            residual = x
            y = self.norm(x)
            y = y.permute(0, 3, 1, 2)
            y = self.pw_up(self.act(self.pw_down(self.dw_conv(y))))
            y = y.permute(0, 2, 3, 1)
            return residual + self.layer_scale.view(1, 1, 1, -1) * y

        residual = x
        y = x.permute(0, 2, 3, 1)
        y = self.norm(y)
        y = y.permute(0, 3, 1, 2)
        y = self.pw_up(self.act(self.pw_down(self.dw_conv(y))))
        return residual + self.layer_scale.view(1, -1, 1, 1) * y


def build_lightweight_blocks(
    stage_dims: Sequence[int],
    bottleneck_ratio: float = 0.5,
    layer_scale_init: float = 1e-3,
    channels_last: bool = True,
) -> nn.ModuleList:
    """Create a ModuleList of per-stage LightweightBlock modules."""
    return nn.ModuleList(
        [
            LightweightBlock(
                dim=int(dim),
                bottleneck_ratio=bottleneck_ratio,
                layer_scale_init=layer_scale_init,
                channels_last=channels_last,
            )
            for dim in stage_dims
        ]
    )

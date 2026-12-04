"""Representation Dynamics-Guided Allocator (Eq. 14-18, Algorithm 2) and causal baselines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def extract_representation(
    stage_features: Sequence[torch.Tensor],
    channels_last: bool = False,
) -> torch.Tensor:
    """Construct compact multi-stage descriptor z_t (Eq. 1 & Eq. 14).

        z_t = Concat_{l=1}^L [ GAP( |feature_t^(l)| ) ]

    Args:
        stage_features: Per-stage tensors of shape [B, H, W, C] (channels_last=True)
            or [B, C, H, W] (channels_last=False).
        channels_last: Tensor layout flag.

    Returns:
        1D concatenated channel descriptor tensor of shape [sum_l C_l].
    """
    reduce_dims = (0, 1, 2) if channels_last else (0, 2, 3)
    descriptors = [feat.abs().mean(dim=reduce_dims) for feat in stage_features]
    return torch.cat(descriptors, dim=0)


def predict_representation(
    z_prev: torch.Tensor,
    z_prev2: torch.Tensor,
) -> torch.Tensor:
    """Predict expected current representation from recent trajectory (Eq. 1 & Eq. 15).

        z_hat_t = z_{t-1} + (z_{t-1} - z_{t-2})
    """
    return z_prev + (z_prev - z_prev2)


def compute_dynamics_residual(
    z_curr: torch.Tensor,
    z_prev: torch.Tensor,
    z_prev2: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    """Compute normalized representation dynamics residual r_t (Eq. 1 & Eq. 16).

        r_t = ||z_t - z_hat_t||_2 / (||z_t||_2 + eps)
    """
    z_hat = predict_representation(z_prev, z_prev2)
    numerator = torch.linalg.vector_norm(z_curr - z_hat)
    denominator = torch.linalg.vector_norm(z_curr) + eps
    return float((numerator / denominator).item())


def compute_repr_difference(
    z_curr: torch.Tensor,
    z_prev: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    """Consecutive representation difference baseline (Fig. 5).

        d_t = ||z_t - z_{t-1}||_2 / (||z_t||_2 + eps)
    """
    numerator = torch.linalg.vector_norm(z_curr - z_prev)
    denominator = torch.linalg.vector_norm(z_curr) + eps
    return float((numerator / denominator).item())


def compute_input_variation(
    x_curr: torch.Tensor,
    x_prev: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    """Normalized raw input variation v_t (Eq. 2 & Voxel Difference baseline in Fig. 5).

        v_t = ||x_t - x_{t-1}||_2 / (||x_{t-1}||_2 + eps)
    """
    diff_norm = torch.linalg.vector_norm((x_curr - x_prev).reshape(-1))
    prev_norm = torch.linalg.vector_norm(x_prev.reshape(-1)) + eps
    return float((diff_norm / prev_norm).item())


def compute_event_count_change(
    x_curr: torch.Tensor,
    prev_count: Optional[float],
    eps: float = 1e-6,
) -> Tuple[float, float]:
    """Relative change in event activity (EventCount baseline in Fig. 5)."""
    curr_count = float(x_curr.abs().sum().item())
    if prev_count is None or prev_count < eps:
        return 0.0, curr_count
    score = abs(curr_count - prev_count) / (prev_count + eps)
    return float(score), curr_count


@dataclass(frozen=True)
class AllocationDecision:
    """Per-window conditional computation decision a_t in {0, 1}."""

    action: int  # 1 = invoke full backbone F_F, 0 = retain lightweight update F_L
    residual: float  # r_t^L (or baseline score)
    threshold: float  # tau_t used at window t
    triggered_by_residual: bool = False
    triggered_by_max_interval: bool = False
    is_init_window: bool = False

    @property
    def use_full_backbone(self) -> bool:
        return self.action == 1


@dataclass
class AllocationStats:
    """Aggregated statistics over one or more event sequences (Appendix Table 3)."""

    total_windows: int = 0
    full_windows: int = 0
    lightweight_windows: int = 0
    init_full_windows: int = 0
    residual_only_full: int = 0
    forced_only_full: int = 0
    both_triggered_full: int = 0
    residual_sum: float = 0.0
    residual_count: int = 0
    final_threshold_sum: float = 0.0
    num_sequences: int = 0

    def record(self, decision: AllocationDecision) -> None:
        self.total_windows += 1
        if decision.use_full_backbone:
            self.full_windows += 1
            if decision.is_init_window:
                self.init_full_windows += 1
            elif decision.triggered_by_residual and decision.triggered_by_max_interval:
                self.both_triggered_full += 1
            elif decision.triggered_by_residual:
                self.residual_only_full += 1
            elif decision.triggered_by_max_interval:
                self.forced_only_full += 1
        else:
            self.lightweight_windows += 1

        if not decision.is_init_window:
            self.residual_sum += decision.residual
            self.residual_count += 1

    def merge(self, other: "AllocationStats") -> None:
        for key in asdict(self):
            setattr(self, key, getattr(self, key) + getattr(other, key))

    def summary(self) -> Dict[str, Any]:
        realized_budget = (
            self.full_windows / self.total_windows if self.total_windows else 0.0
        )
        forced_only_ratio = (
            self.forced_only_full / self.full_windows if self.full_windows else 0.0
        )
        return {
            **asdict(self),
            "realized_budget": realized_budget,
            "forced_only_ratio": forced_only_ratio,
            "forced_only_window_ratio": (
                self.forced_only_full / self.total_windows
                if self.total_windows
                else 0.0
            ),
            "mean_residual": (
                self.residual_sum / self.residual_count
                if self.residual_count
                else None
            ),
            "mean_final_threshold": (
                self.final_threshold_sum / self.num_sequences
                if self.num_sequences
                else None
            ),
        }


class ReDyAllocator:
    """Budget-aware representation dynamics allocator (Eq. 14-18, Algorithm 2).

    At every temporal window t:
        1. Receives lightweight candidate representation z_t^L.
        2. For t <= 2 (0-indexed step < 2), invokes the full backbone (a_t = 1)
           to initialize the shared recurrent state and representation trajectory.
        3. For t > 2, predicts z_hat_t^L = z_{t-1}^L + (z_{t-1}^L - z_{t-2}^L)
           and computes r_t^L = ||z_t^L - z_hat_t^L||_2 / (||z_t^L||_2 + eps).
        4. Decides a_t = 1[r_t^L > tau_t or m_t >= M].
        5. Updates m_{t+1} and online threshold:
               tau_{t+1} = max(0, tau_t + eta * (a_t - rho)).

    Args:
        target_budget: Target full backbone ratio rho in (0, 1).
        init_threshold: Initial adaptive threshold tau_1 (calibrated on held-out split).
        step_size: Online threshold update step size eta.
        max_lightweight_steps: Maximum consecutive lightweight updates M
            (default: 5; set None for unconstrained M = inf).
        eps: Numerical stability constant epsilon (default: 1e-8).
    """

    def __init__(
        self,
        target_budget: float = 0.20,
        init_threshold: float = 0.0,
        step_size: float = 0.0,
        max_lightweight_steps: Optional[int] = 5,
        eps: float = 1e-8,
    ) -> None:
        if not 0.0 <= target_budget <= 1.0:
            raise ValueError(f"target_budget must be in [0, 1], got {target_budget}")
        if max_lightweight_steps is not None and max_lightweight_steps < 0:
            raise ValueError(
                f"max_lightweight_steps must be >= 0 or None, got {max_lightweight_steps}"
            )
        self.target_budget = float(target_budget)
        self.init_threshold = float(init_threshold)
        self.step_size = float(step_size)
        self.max_lightweight_steps = max_lightweight_steps
        self.eps = float(eps)

        self.threshold: float = self.init_threshold
        self.consecutive_lightweight_steps: int = 0
        self.step_idx: int = 0
        self._trajectory: List[torch.Tensor] = []

    def reset(self) -> None:
        """Reset allocator state at the start of a new sequence."""
        self.threshold = self.init_threshold
        self.consecutive_lightweight_steps = 0
        self.step_idx = 0
        self._trajectory.clear()

    def step(self, z_light: torch.Tensor) -> AllocationDecision:
        """Evaluate window t and return AllocationDecision (Algorithm 2 lines 6-26)."""
        z_curr = z_light.detach()
        tau_curr = self.threshold

        if self.step_idx < 2:
            # First two windows initialize the shared recurrent state and trajectory.
            decision = AllocationDecision(
                action=1,
                residual=0.0,
                threshold=tau_curr,
                is_init_window=True,
            )
        else:
            residual = compute_dynamics_residual(
                z_curr=z_curr,
                z_prev=self._trajectory[-1],
                z_prev2=self._trajectory[-2],
                eps=self.eps,
            )
            triggered_by_residual = residual > tau_curr
            triggered_by_max_interval = (
                self.max_lightweight_steps is not None
                and self.consecutive_lightweight_steps >= self.max_lightweight_steps
            )
            action = 1 if (triggered_by_residual or triggered_by_max_interval) else 0
            decision = AllocationDecision(
                action=action,
                residual=residual,
                threshold=tau_curr,
                triggered_by_residual=triggered_by_residual,
                triggered_by_max_interval=triggered_by_max_interval,
                is_init_window=False,
            )

        # Always append z_t^L to maintain a continuous lightweight trajectory.
        self._trajectory.append(z_curr)
        if len(self._trajectory) > 2:
            self._trajectory.pop(0)

        # Update consecutive lightweight counter m_{t+1} (Algorithm 2 lines 20 & 23).
        if decision.use_full_backbone:
            self.consecutive_lightweight_steps = 0
        else:
            self.consecutive_lightweight_steps += 1

        # Online threshold update tau_{t+1} = max(0, tau_t + eta * (a_t - rho)) (Eq. 18).
        self.threshold = max(
            0.0,
            tau_curr + self.step_size * (float(decision.action) - self.target_budget),
        )
        self.step_idx += 1
        return decision


class CausalBaselineAllocator:
    """Causal online baseline allocators compared in Fig. 5 and Table 3.

    Supported methods:
        - ``periodic``: Invokes full backbone every round(1 / rho) windows
          (intervals of 5, 3, 2 for rho = 0.20, 0.33, 0.50).
        - ``random``: Independent Bernoulli(rho) draws after initial window.
        - ``event_count``: Relative event activity change + Eq. (18) threshold rule.
        - ``voxel_diff``: Input variation v_t (Eq. 2) + Eq. (18) threshold rule.
        - ``repr_diff``: Consecutive representation difference + Eq. (18) threshold rule.
    """

    METHODS = ("periodic", "random", "event_count", "voxel_diff", "repr_diff")

    def __init__(
        self,
        method: str,
        target_budget: float = 0.20,
        init_threshold: float = 0.0,
        step_size: float = 0.0,
        max_lightweight_steps: Optional[int] = 5,
        period: Optional[int] = None,
        seed: int = 42,
        eps: float = 1e-8,
    ) -> None:
        if method not in self.METHODS:
            raise ValueError(f"Unknown baseline method {method!r}; choose from {self.METHODS}")
        self.method = method
        self.target_budget = float(target_budget)
        self.init_threshold = float(init_threshold)
        self.step_size = float(step_size)
        self.max_lightweight_steps = max_lightweight_steps
        self.period = period if period is not None else max(1, int(round(1.0 / max(target_budget, 1e-6))))
        self.seed = int(seed)
        self.eps = float(eps)

        self.threshold: float = self.init_threshold
        self.consecutive_lightweight_steps: int = 0
        self.step_idx: int = 0
        self._rng = np.random.default_rng(self.seed)
        self._prev_event: Optional[torch.Tensor] = None
        self._prev_count: Optional[float] = None
        self._prev_z: Optional[torch.Tensor] = None

    def reset(self, sequence_seed_offset: int = 0) -> None:
        self.threshold = self.init_threshold
        self.consecutive_lightweight_steps = 0
        self.step_idx = 0
        self._rng = np.random.default_rng(self.seed + sequence_seed_offset)
        self._prev_event = None
        self._prev_count = None
        self._prev_z = None

    def step(
        self,
        z_light: Optional[torch.Tensor] = None,
        event_tensor: Optional[torch.Tensor] = None,
    ) -> AllocationDecision:
        tau_curr = self.threshold

        if self.method == "periodic":
            use_full = (self.step_idx % self.period) == 0
            decision = AllocationDecision(
                action=1 if use_full else 0,
                residual=0.0,
                threshold=0.0,
                is_init_window=(self.step_idx == 0),
            )
            self.step_idx += 1
            return decision

        if self.method == "random":
            if self.step_idx == 0:
                decision = AllocationDecision(
                    action=1, residual=0.0, threshold=0.0, is_init_window=True
                )
            else:
                use_full = bool(self._rng.random() < self.target_budget)
                decision = AllocationDecision(
                    action=1 if use_full else 0, residual=0.0, threshold=0.0
                )
            self.step_idx += 1
            return decision

        # Score-based causal baselines share the exact same threshold-update rule (Eq. 18).
        score = 0.0
        if self.method == "event_count":
            if event_tensor is None:
                raise ValueError("event_tensor is required for 'event_count' baseline")
            score, curr_count = compute_event_count_change(event_tensor, self._prev_count)
            self._prev_count = curr_count
        elif self.method == "voxel_diff":
            if event_tensor is None:
                raise ValueError("event_tensor is required for 'voxel_diff' baseline")
            if self._prev_event is not None:
                score = compute_input_variation(event_tensor, self._prev_event, eps=self.eps)
            self._prev_event = event_tensor.detach()
        elif self.method == "repr_diff":
            if z_light is None:
                raise ValueError("z_light is required for 'repr_diff' baseline")
            z_curr = z_light.detach()
            if self._prev_z is not None:
                score = compute_repr_difference(z_curr, self._prev_z, eps=self.eps)
            self._prev_z = z_curr

        if self.step_idx < 2:
            decision = AllocationDecision(
                action=1, residual=0.0, threshold=tau_curr, is_init_window=True
            )
        else:
            triggered_by_score = score > tau_curr
            triggered_by_max_interval = (
                self.max_lightweight_steps is not None
                and self.consecutive_lightweight_steps >= self.max_lightweight_steps
            )
            action = 1 if (triggered_by_score or triggered_by_max_interval) else 0
            decision = AllocationDecision(
                action=action,
                residual=score,
                threshold=tau_curr,
                triggered_by_residual=triggered_by_score,
                triggered_by_max_interval=triggered_by_max_interval,
                is_init_window=False,
            )

        if decision.use_full_backbone:
            self.consecutive_lightweight_steps = 0
        else:
            self.consecutive_lightweight_steps += 1

        self.threshold = max(
            0.0,
            tau_curr + self.step_size * (float(decision.action) - self.target_budget),
        )
        self.step_idx += 1
        return decision

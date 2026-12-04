"""Motivating Analyses 2 & 3: State-Freezing Intervention and Impact Grid (Fig. 2(b-c), Eq. 2).

Performs controlled counterfactual recurrent state freezing on a pretrained RVT-B:
  - Freezes all ConvLSTM hidden and cell states for s in {1, 2, 3} consecutive
    windows and resumes full-backbone processing afterwards.
  - Measures the cumulative detection loss increase I_t^(5) over the current
    and next five annotated windows (Eq. 2).
  - Cross-tabulates single-window freeze impact (s = 1) against quintiles (Q1-Q5)
    of raw input variation v_t and full-backbone trajectory residual r_t (Fig. 2(c)).

Example:
    python scripts/analysis/state_freezing_analysis.py \
        --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
        --dataset-cfg config/dataset/gen4.yaml \
        --data-root /path/to/gen4 \
        --split val \
        --output-dir outputs/analysis/state_freezing
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from redy.allocator import (
    compute_dynamics_residual,
    compute_input_variation,
    extract_representation,
)
from redy.data_utils import (
    build_rvt_detector,
    compute_yolox_detection_loss,
    get_sequence_meta,
    list_sequence_dirs,
    load_dataset_config,
    make_label_source,
    set_detector_loss_mode,
    write_json,
)
from redy.models.redy_rvt import (
    RecurrentStates,
    states_to_backbone_features,
)


@dataclass
class CounterfactualBranch:
    sequence: str
    start_idx: int
    freeze_length: int
    states: RecurrentStates
    input_variation: float
    trajectory_residual: float
    cumulative_impact: float = 0.0
    num_labeled_windows: int = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Motivating analyses 2 & 3: recurrent state freezing & impact grid"
    )
    p.add_argument("--full-checkpoint", type=Path, required=True)
    p.add_argument("--dataset-cfg", type=Path, default=Path("config/dataset/gen4.yaml"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--partition-split-32", type=int, default=None, choices=(1, 2, 4))
    p.add_argument("--freeze-lengths", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--horizon", type=int, default=5, help="Future window horizon (Eq. 2: 5).")
    p.add_argument("--stride", type=int, default=19, help="Stride between intervention starts.")
    p.add_argument("--warmup-windows", type=int, default=10)
    p.add_argument("--max-sequences", type=int, default=None)
    p.add_argument("--max-windows", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def clone_states(states: Optional[RecurrentStates]) -> Optional[RecurrentStates]:
    if states is None:
        return None
    return [(h.detach().clone(), c.detach().clone()) for h, c in states]


@torch.no_grad()
def run_sequence(
    seq_dir: Path,
    dataset_cfg,
    detector,
    padder,
    device: torch.device,
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    meta = get_sequence_meta(seq_dir, dataset_cfg)
    label_source = make_label_source(seq_dir, dataset_cfg)
    completed: List[Dict[str, object]] = []
    active: List[CounterfactualBranch] = []

    control_states: Optional[RecurrentStates] = None
    prev_event: Optional[torch.Tensor] = None
    trajectory: List[torch.Tensor] = []

    with h5py.File(meta.event_repr_path, "r") as h5f:
        data = h5f["data"]
        n_win = int(data.shape[0])
        if args.max_windows is not None:
            n_win = min(n_win, args.max_windows)

        for idx in range(n_win):
            event = (
                torch.from_numpy(data[idx])
                .unsqueeze(0)
                .to(device=device, dtype=torch.float32)
            )
            event = padder.pad_tensor_ev_repr(event)

            can_start = (
                idx >= args.warmup_windows
                and idx + args.horizon < n_win
                and (idx - args.warmup_windows) % args.stride == 0
            )
            fork_states = clone_states(control_states) if can_start else None

            control_features, control_states = detector.forward_backbone(
                x=event, previous_states=control_states
            )
            z_t = extract_representation(
                [s[0].detach() for s in control_states], channels_last=False
            )

            v_t = (
                compute_input_variation(event, prev_event, eps=args.eps)
                if prev_event is not None
                else 0.0
            )
            r_t = (
                compute_dynamics_residual(z_t, trajectory[-1], trajectory[-2], eps=args.eps)
                if len(trajectory) == 2
                else 0.0
            )

            if can_start and fork_states is not None:
                for freeze_len in args.freeze_lengths:
                    active.append(
                        CounterfactualBranch(
                            sequence=seq_dir.name,
                            start_idx=idx,
                            freeze_length=freeze_len,
                            states=clone_states(fork_states),
                            input_variation=v_t,
                            trajectory_residual=r_t,
                        )
                    )

            # Advance counterfactual branches that have resumed after freezing.
            branch_features: List[Dict[int, torch.Tensor]] = []
            for branch in active:
                if idx >= branch.start_idx + branch.freeze_length:
                    feats, new_states = detector.forward_backbone(
                        x=event, previous_states=branch.states
                    )
                    branch.states = clone_states(new_states)
                    branch_features.append(feats)
                else:
                    # State remains frozen (Appendix B Eq. 4).
                    branch_features.append(states_to_backbone_features(branch.states))

            label = label_source._get_labels_from_repr_idx(idx) if active else None
            if label is not None:
                control_loss = float(
                    compute_yolox_detection_loss(detector, control_features, label).item()
                )
                for branch, b_feats in zip(active, branch_features):
                    b_loss = float(
                        compute_yolox_detection_loss(detector, b_feats, label).item()
                    )
                    branch.cumulative_impact += b_loss - control_loss
                    branch.num_labeled_windows += 1

            still_active: List[CounterfactualBranch] = []
            for branch in active:
                if idx == branch.start_idx + args.horizon:
                    completed.append(
                        {
                            "sequence": branch.sequence,
                            "window_idx": branch.start_idx,
                            "freeze_length": branch.freeze_length,
                            "input_variation": branch.input_variation,
                            "trajectory_residual": branch.trajectory_residual,
                            "cumulative_impact": branch.cumulative_impact,
                            "num_labeled_windows": branch.num_labeled_windows,
                        }
                    )
                else:
                    still_active.append(branch)
            active = still_active

            prev_event = event.detach()
            trajectory.append(z_t)
            if len(trajectory) > 2:
                trajectory.pop(0)

    return completed


def build_quintile_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Compute sequence-balanced mean of I_t^(5) over 5x5 (v_t, r_t) quintiles (Fig. 2(c))."""
    single = df[df["freeze_length"] == 1].copy()
    single["input_q"] = pd.qcut(single["input_variation"], q=5, labels=False) + 1
    single["residual_q"] = pd.qcut(single["trajectory_residual"], q=5, labels=False) + 1

    rows = []
    for iq in range(1, 6):
        for rq in range(1, 6):
            cell = single[(single["input_q"] == iq) & (single["residual_q"] == rq)]
            seq_balanced = (
                float(cell.groupby("sequence")["cumulative_impact"].mean().mean())
                if len(cell) > 0
                else float("nan")
            )
            rows.append(
                {
                    "input_quintile": f"Q{iq}",
                    "residual_quintile": f"Q{rq}",
                    "mean_impact": seq_balanced,
                    "num_samples": int(len(cell)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset_cfg = load_dataset_config(args.dataset_cfg, data_root=args.data_root)
    detector, _, padder = build_rvt_detector(
        dataset_cfg=dataset_cfg,
        checkpoint=args.full_checkpoint,
        device=device,
        partition_split_32=args.partition_split_32,
        eval_mode=False,
    )
    set_detector_loss_mode(detector)

    seq_dirs = list_sequence_dirs(
        dataset_cfg, split=args.split, max_sequences=args.max_sequences
    )
    records: List[Dict[str, object]] = []
    for seq_dir in tqdm(seq_dirs, desc="State-freezing interventions"):
        records.extend(run_sequence(seq_dir, dataset_cfg, detector, padder, device, args))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(args.output_dir / "interventions.csv", index=False)

    summary: Dict[str, object] = {
        "split": args.split,
        "num_sequences": len(seq_dirs),
        "num_interventions": int(len(df)),
    }
    if len(df[df["freeze_length"] == 1]) >= 25:
        grid = build_quintile_grid(df)
        grid.to_csv(args.output_dir / "quintile_impact_grid.csv", index=False)
        summary["quintile_grid"] = grid.to_dict(orient="records")

    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Motivating Analysis 1: Temporal Regularity of Recurrent Representations (Fig. 2(a), Eq. 1).

Evaluates a pretrained full RVT-B detector without any lightweight block or allocator.
At each window t, extracts the hidden-state descriptor:
    z_t = Concat_{l=1}^4 [ GAP(|h_t^(l)|) ]
predicts the expected representation from the recent trajectory:
    z_hat_t = z_{t-1} + (z_{t-1} - z_{t-2})
and computes the normalized L2 trajectory residual:
    r_t = ||z_t - z_hat_t||_2 / (||z_t||_2 + eps).

Example:
    python scripts/analysis/trajectory_predictability.py \
        --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
        --dataset-cfg config/dataset/gen4.yaml \
        --data-root /path/to/gen4 \
        --split val \
        --output-dir outputs/analysis/trajectory_predictability
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import torch
from tqdm import tqdm

from redy.allocator import compute_dynamics_residual, extract_representation
from redy.data_utils import (
    build_rvt_detector,
    get_sequence_meta,
    list_sequence_dirs,
    load_dataset_config,
    write_json,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Motivating analysis 1: full-backbone trajectory predictability (Fig. 2a)"
    )
    p.add_argument("--full-checkpoint", type=Path, required=True)
    p.add_argument("--dataset-cfg", type=Path, default=Path("config/dataset/gen4.yaml"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--partition-split-32", type=int, default=None, choices=(1, 2, 4))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--max-sequences", type=int, default=None)
    p.add_argument("--max-windows", type=int, default=None)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


@torch.inference_mode()
def analyze_sequence(
    seq_dir: Path,
    dataset_cfg,
    detector,
    padder,
    device: torch.device,
    max_windows: int | None,
    eps: float,
) -> List[Dict[str, object]]:
    meta = get_sequence_meta(seq_dir, dataset_cfg)
    rows: List[Dict[str, object]] = []
    states = None
    trajectory: List[torch.Tensor] = []

    with h5py.File(meta.event_repr_path, "r") as h5f:
        data = h5f["data"]
        n_win = int(data.shape[0])
        if max_windows is not None:
            n_win = min(n_win, max_windows)

        for idx in range(n_win):
            event = (
                torch.from_numpy(data[idx])
                .unsqueeze(0)
                .to(device=device, dtype=torch.float32)
            )
            event = padder.pad_tensor_ev_repr(event)
            _, states = detector.forward_backbone(x=event, previous_states=states)
            hidden_states = [s[0].detach() for s in states]
            z_t = extract_representation(hidden_states, channels_last=False)

            if len(trajectory) == 2:
                r_t = compute_dynamics_residual(
                    z_curr=z_t,
                    z_prev=trajectory[-1],
                    z_prev2=trajectory[-2],
                    eps=eps,
                )
                rows.append(
                    {
                        "sequence": seq_dir.name,
                        "window_idx": idx,
                        "trajectory_residual": r_t,
                    }
                )

            trajectory.append(z_t)
            if len(trajectory) > 2:
                trajectory.pop(0)
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset_cfg = load_dataset_config(args.dataset_cfg, data_root=args.data_root)
    detector, _, padder = build_rvt_detector(
        dataset_cfg=dataset_cfg,
        checkpoint=args.full_checkpoint,
        device=device,
        partition_split_32=args.partition_split_32,
        eval_mode=True,
    )

    seq_dirs = list_sequence_dirs(
        dataset_cfg, split=args.split, max_sequences=args.max_sequences
    )
    rows: List[Dict[str, object]] = []
    for seq_dir in tqdm(seq_dirs, desc="Measuring trajectory residuals"):
        rows.extend(
            analyze_sequence(
                seq_dir, dataset_cfg, detector, padder, device, args.max_windows, args.eps
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "trajectory_residuals.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sequence", "window_idx", "trajectory_residual"]
        )
        writer.writeheader()
        writer.writerows(rows)

    residuals = np.asarray([float(r["trajectory_residual"]) for r in rows], dtype=np.float64)
    pct = residuals * 100.0
    summary = {
        "split": args.split,
        "num_sequences": len(seq_dirs),
        "num_scored_windows": int(len(residuals)),
        "mean_residual": float(residuals.mean()),
        "median_residual": float(np.median(residuals)),
        "fraction_below_3pct": float(np.mean(pct < 3.0)),
        "histogram_bins_pct": {
            "0_to_1": float(np.mean((pct >= 0.0) & (pct < 1.0)) * 100.0),
            "1_to_2": float(np.mean((pct >= 1.0) & (pct < 2.0)) * 100.0),
            "2_to_3": float(np.mean((pct >= 2.0) & (pct < 3.0)) * 100.0),
            "3_to_5": float(np.mean((pct >= 3.0) & (pct < 5.0)) * 100.0),
            "above_5": float(np.mean(pct >= 5.0) * 100.0),
        },
    }
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

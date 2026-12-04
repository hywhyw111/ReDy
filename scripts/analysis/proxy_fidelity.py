"""Proxy Fidelity Analysis of the Lightweight Residual (Appendix C.2, Table 4).

At every window t, both the full backbone F_F and lightweight backbone F_L start
from the same previous recurrent state h_{t-1}. We construct:
  - z_t^F:      Concat_l[GAP(|h_t^{F,(l)}|)]   -> full hidden-state residual r_t^F
  - z_t^{F,feat}: Concat_l[GAP(|q_t^{F,(l)}|)] -> full feature residual r_t^{F,feat}
  - z_t^{L,feat}: Concat_l[GAP(|q_t^{L,(l)}|)] -> lightweight feature residual r_t^{L,feat}
  - v_t:        ||x_t - x_{t-1}||_2 / (||x_{t-1}||_2 + eps) -> raw input variation

Computes sequence-level Spearman rank correlations rho_s(., r_t^F) and
rho_s(r_t^{L,feat}, r_t^{F,feat}) averaged across validation sequences.

Example:
    python scripts/analysis/proxy_fidelity.py \
        --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
        --lightweight-checkpoint outputs/redy_rvt_1mpx/phase_b/lightweight_best.pt \
        --dataset-cfg config/dataset/gen4.yaml \
        --data-root /path/to/gen4 \
        --split val \
        --output-dir outputs/analysis/proxy_fidelity
"""

from __future__ import annotations

import argparse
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
from scipy.stats import spearmanr
from tqdm import tqdm

from redy.allocator import (
    compute_dynamics_residual,
    compute_input_variation,
    extract_representation,
)
from redy.data_utils import (
    build_rvt_detector,
    get_sequence_meta,
    list_sequence_dirs,
    load_dataset_config,
    write_json,
)
from redy.models.redy_rvt import ReDyRVTDetector, detach_recurrent_states


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Proxy fidelity: Spearman correlation of r_t^{L,feat} with r_t^F (Table 4)"
    )
    p.add_argument("--full-checkpoint", type=Path, required=True)
    p.add_argument("--lightweight-checkpoint", type=Path, required=True)
    p.add_argument("--dataset-cfg", type=Path, default=Path("config/dataset/gen4.yaml"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split", choices=("train", "val", "test"), default="val")
    p.add_argument("--partition-split-32", type=int, default=None, choices=(1, 2, 4))
    p.add_argument("--max-sequences", type=int, default=None)
    p.add_argument("--max-windows", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


@torch.inference_mode()
def evaluate_sequence(
    seq_dir: Path,
    dataset_cfg,
    redy_model: ReDyRVTDetector,
    padder,
    device: torch.device,
    max_windows: int | None,
    eps: float,
) -> Dict[str, float]:
    meta = get_sequence_meta(seq_dir, dataset_cfg)
    prev_states = None
    prev_event = None

    traj_full_hidden: List[torch.Tensor] = []
    traj_full_feat: List[torch.Tensor] = []
    traj_light_feat: List[torch.Tensor] = []

    r_full_hidden: List[float] = []
    r_full_feat: List[float] = []
    r_light_feat: List[float] = []
    v_input: List[float] = []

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

            # Paired step starting from identical previous recurrent state h_{t-1}.
            _, full_states, _, full_q = redy_model.forward_full_with_stage_features(
                event, prev_states
            )
            _, _, z_light_feat = redy_model.forward_lightweight_backbone(
                event, prev_states, return_representation=True
            )

            z_full_hidden = extract_representation(
                [s[0].detach() for s in full_states], channels_last=False
            )
            z_full_feat = extract_representation(full_q, channels_last=True)

            if len(traj_full_hidden) == 2 and prev_event is not None:
                r_full_hidden.append(
                    compute_dynamics_residual(
                        z_full_hidden, traj_full_hidden[-1], traj_full_hidden[-2], eps
                    )
                )
                r_full_feat.append(
                    compute_dynamics_residual(
                        z_full_feat, traj_full_feat[-1], traj_full_feat[-2], eps
                    )
                )
                r_light_feat.append(
                    compute_dynamics_residual(
                        z_light_feat, traj_light_feat[-1], traj_light_feat[-2], eps
                    )
                )
                v_input.append(compute_input_variation(event, prev_event, eps))

            for buf, vec in (
                (traj_full_hidden, z_full_hidden),
                (traj_full_feat, z_full_feat),
                (traj_light_feat, z_light_feat.detach()),
            ):
                buf.append(vec)
                if len(buf) > 2:
                    buf.pop(0)

            prev_states = detach_recurrent_states(full_states)
            prev_event = event.detach()

    return {
        "sequence": seq_dir.name,
        "num_windows": len(r_full_hidden),
        "spearman_input_vs_full_hidden": float(spearmanr(v_input, r_full_hidden).statistic),
        "spearman_full_feat_vs_full_hidden": float(
            spearmanr(r_full_feat, r_full_hidden).statistic
        ),
        "spearman_light_feat_vs_full_hidden": float(
            spearmanr(r_light_feat, r_full_hidden).statistic
        ),
        "spearman_light_feat_vs_full_feat": float(
            spearmanr(r_light_feat, r_full_feat).statistic
        ),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset_cfg = load_dataset_config(args.dataset_cfg, data_root=args.data_root)
    full_detector, _, padder = build_rvt_detector(
        dataset_cfg=dataset_cfg,
        checkpoint=args.full_checkpoint,
        device=device,
        partition_split_32=args.partition_split_32,
        eval_mode=True,
    )
    redy_model = ReDyRVTDetector(
        full_detector=full_detector, freeze_full_detector=True
    ).to(device).eval()
    redy_model.load_lightweight_checkpoint(
        args.lightweight_checkpoint, map_location=device
    )

    seq_dirs = list_sequence_dirs(
        dataset_cfg, split=args.split, max_sequences=args.max_sequences
    )
    per_seq = [
        evaluate_sequence(
            seq_dir, dataset_cfg, redy_model, padder, device, args.max_windows, args.eps
        )
        for seq_dir in tqdm(seq_dirs, desc="Proxy fidelity analysis")
    ]

    def _mean(key: str) -> float:
        vals = [row[key] for row in per_seq if np.isfinite(row[key])]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "split": args.split,
        "num_sequences": len(per_seq),
        "mean_spearman_input_vs_full_hidden": _mean("spearman_input_vs_full_hidden"),
        "mean_spearman_full_feat_vs_full_hidden": _mean("spearman_full_feat_vs_full_hidden"),
        "mean_spearman_light_feat_vs_full_hidden": _mean("spearman_light_feat_vs_full_hidden"),
        "mean_spearman_light_feat_vs_full_feat": _mean("spearman_light_feat_vs_full_feat"),
        "per_sequence": per_seq,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "proxy_fidelity_summary.json", summary)
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "per_sequence"}, indent=2
        )
    )


if __name__ == "__main__":
    main()

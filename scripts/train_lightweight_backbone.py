"""Two-Stage Lightweight Backbone Distillation for ReDy^RVT (Algorithm 1, Eq. 8-13).

Trains only the four LightweightBlock modules (0.362M parameters for RVT-B) while
keeping the pretrained full backbone, downsampling layers, ConvLSTM units, PAFPN,
and YOLOX detection head frozen.

Example (full two-stage training on 1Mpx / Gen4):
    python scripts/train_lightweight_backbone.py \
        --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
        --dataset-cfg config/dataset/gen4.yaml \
        --data-root /path/to/gen4 \
        --output-dir outputs/redy_rvt_1mpx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from redy.data_utils import (
    build_rvt_detector,
    load_dataset_config,
    set_seed,
    write_json,
)
from redy.distillation import (
    PhaseAConfig,
    PhaseBConfig,
    train_phase_a,
    train_phase_b,
)
from redy.models.redy_rvt import ReDyRVTDetector


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ReDy two-stage lightweight backbone distillation (Algorithm 1)"
    )
    p.add_argument(
        "--full-checkpoint",
        type=Path,
        required=True,
        help="Path to the pretrained full RVT-B checkpoint.",
    )
    p.add_argument(
        "--dataset-cfg",
        type=Path,
        default=Path("config/dataset/gen4.yaml"),
        help="Dataset YAML config (e.g., config/dataset/gen1.yaml or gen4.yaml).",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory of the preprocessed event dataset.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to save checkpoints and training logs.",
    )
    p.add_argument(
        "--stage",
        choices=("all", "phase_a", "phase_b"),
        default="all",
        help="Which distillation stage(s) to run.",
    )
    p.add_argument(
        "--init-lightweight-checkpoint",
        type=Path,
        default=None,
        help="Optional Phase A checkpoint to initialize Phase B directly.",
    )
    p.add_argument(
        "--partition-split-32",
        type=int,
        default=None,
        choices=(1, 2, 4),
        help="Optional attention partition split override (1 for Gen1, 2 for 1Mpx).",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Optional cap on training sequences (useful for quick debugging).",
    )

    # Phase A: Teacher-Forced State Distillation (Appendix C.1 defaults)
    p.add_argument("--phase-a-epochs", type=int, default=5)
    p.add_argument("--phase-a-lr", type=float, default=1e-3)
    p.add_argument("--phase-a-weight-decay", type=float, default=1e-4)
    p.add_argument("--phase-a-grad-accum", type=int, default=8)
    p.add_argument("--phase-a-max-windows", type=int, default=300)
    p.add_argument("--phase-a-amp", action="store_true")

    # Phase B: Detection-Aware Rollout Distillation (Appendix C.1 defaults)
    p.add_argument("--phase-b-epochs", type=int, default=20)
    p.add_argument("--phase-b-lr", type=float, default=2e-4)
    p.add_argument("--rollout-min-k", type=int, default=3)
    p.add_argument("--rollout-max-k", type=int, default=5)
    p.add_argument("--lambda-state", type=float, default=0.1)
    p.add_argument("--lambda-det", type=float, default=1.0)
    p.add_argument("--phase-b-max-windows", type=int, default=300)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-sequences", type=int, default=10)
    p.add_argument("--eval-period", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset_cfg = load_dataset_config(args.dataset_cfg, data_root=args.data_root)
    full_detector, model_cfg, padder = build_rvt_detector(
        dataset_cfg=dataset_cfg,
        checkpoint=args.full_checkpoint,
        device=device,
        partition_split_32=args.partition_split_32,
        eval_mode=True,
    )
    redy_model = ReDyRVTDetector(
        full_detector=full_detector,
        freeze_full_detector=True,
    ).to(device)

    print(
        f"Loaded RVT-B full detector ({redy_model.full_parameter_count() / 1e6:.2f}M params) | "
        f"Lightweight blocks: {redy_model.lightweight_parameter_count() / 1e6:.3f}M params"
    )

    if args.init_lightweight_checkpoint is not None:
        redy_model.load_lightweight_checkpoint(
            args.init_lightweight_checkpoint, map_location=device
        )
        print(f"Initialized lightweight blocks from {args.init_lightweight_checkpoint}")

    write_json(args.output_dir / "train_args.json", vars(args))
    summary = {"args": vars(args)}

    if args.stage in ("all", "phase_a"):
        phase_a_cfg = PhaseAConfig(
            epochs=args.phase_a_epochs,
            lr=args.phase_a_lr,
            weight_decay=args.phase_a_weight_decay,
            grad_accum_windows=args.phase_a_grad_accum,
            max_windows=args.phase_a_max_windows,
            max_sequences=args.max_sequences,
            grad_clip=args.grad_clip,
            use_amp=args.phase_a_amp,
        )
        summary["phase_a"] = train_phase_a(
            redy_model=redy_model,
            dataset_cfg=dataset_cfg,
            padder=padder,
            cfg=phase_a_cfg,
            output_dir=args.output_dir / "phase_a",
            device=device,
        )

    if args.stage in ("all", "phase_b"):
        phase_b_cfg = PhaseBConfig(
            epochs=args.phase_b_epochs,
            lr=args.phase_b_lr,
            rollout_min_k=args.rollout_min_k,
            rollout_max_k=args.rollout_max_k,
            lambda_state=args.lambda_state,
            lambda_det=args.lambda_det,
            max_windows=args.phase_b_max_windows,
            max_sequences=args.max_sequences,
            grad_clip=args.grad_clip,
            eval_every=args.eval_every,
            eval_sequences=args.eval_sequences,
            eval_period=args.eval_period,
        )
        summary["phase_b"] = train_phase_b(
            redy_model=redy_model,
            dataset_cfg=dataset_cfg,
            model_cfg=model_cfg,
            padder=padder,
            cfg=phase_b_cfg,
            output_dir=args.output_dir / "phase_b",
            device=device,
        )

    write_json(args.output_dir / "training_summary.json", summary)
    print(f"Distillation complete. Summary saved to {args.output_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()

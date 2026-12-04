"""Causal Online Calibration and Evaluation for ReDy^RVT (Algorithm 2, Tables 1-3, Fig. 5).

Supports two modes:
  1. calibrate: Estimates initial threshold tau_1 and step size eta on a held-out
     calibration subset for a target full-backbone budget rho (without using labels).
  2. evaluate: Runs strict single-pass causal inference on the evaluation split,
     reporting mAP, AP_50, realized full-backbone ratio rho_hat, and forced-only
     ratio gamma_force.

Also supports all comparison allocators (periodic, random, event_count, voxel_diff,
repr_diff, full, lightweight) and the state-update ablation (lightweight vs frozen).

Examples:
    # 1. Calibrate ReDy allocator on held-out calibration sequences for rho=0.20, M=5
    python scripts/eval_redy.py \
        --mode calibrate \
        --allocator redy \
        --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
        --lightweight-checkpoint outputs/redy_rvt_1mpx/phase_b/lightweight_best.pt \
        --dataset-cfg config/dataset/gen4.yaml \
        --data-root /path/to/gen4 \
        --budget 0.20 \
        --max-lightweight-steps 5 \
        --output outputs/calibration/redy_1mpx_rho020_M5.json

    # 2. Evaluate ReDy causally on the validation set
    python scripts/eval_redy.py \
        --mode evaluate \
        --allocator redy \
        --full-checkpoint /path/to/rvt_b_1mpx.ckpt \
        --lightweight-checkpoint outputs/redy_rvt_1mpx/phase_b/lightweight_best.pt \
        --dataset-cfg config/dataset/gen4.yaml \
        --data-root /path/to/gen4 \
        --budget 0.20 \
        --max-lightweight-steps 5 \
        --calibration outputs/calibration/redy_1mpx_rho020_M5.json \
        --output outputs/eval/redy_1mpx_rho020_M5.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import h5py
import numpy as np
import torch
from tqdm import tqdm

from models.detection.yolox.utils.boxes import postprocess
from redy.allocator import (
    AllocationStats,
    CausalBaselineAllocator,
    ReDyAllocator,
    compute_dynamics_residual,
    compute_event_count_change,
    compute_input_variation,
    compute_repr_difference,
)
from redy.data_utils import (
    build_rvt_detector,
    get_sequence_meta,
    list_sequence_dirs,
    load_dataset_config,
    make_label_source,
    set_seed,
    write_json,
)
from redy.models.redy_rvt import (
    ReDyRVTDetector,
    RecurrentStates,
    detach_recurrent_states,
)

SCORE_BASED_ALLOCATORS = ("redy", "repr_diff", "voxel_diff", "event_count")
ALL_ALLOCATORS = (
    "redy",
    "repr_diff",
    "voxel_diff",
    "event_count",
    "periodic",
    "random",
    "full",
    "lightweight",
)


def parse_max_lightweight_steps(value: str) -> Optional[int]:
    if value.lower() in ("inf", "infinity", "none"):
        return None
    parsed = int(value)
    if parsed < 0:
        raise ValueError("--max-lightweight-steps must be >= 0 or 'inf'")
    return parsed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ReDy causal calibration and evaluation")
    p.add_argument("--mode", choices=("calibrate", "evaluate"), required=True)
    p.add_argument("--allocator", choices=ALL_ALLOCATORS, default="redy")
    p.add_argument(
        "--state-update",
        choices=("lightweight", "frozen"),
        default="lightweight",
        help="State update strategy when a_t=0 (Table 3 ablation).",
    )
    p.add_argument("--full-checkpoint", type=Path, required=True)
    p.add_argument("--lightweight-checkpoint", type=Path, default=None)
    p.add_argument("--dataset-cfg", type=Path, default=Path("config/dataset/gen4.yaml"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--partition-split-32", type=int, default=None, choices=(1, 2, 4))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)

    # Budget & allocator parameters (Eq. 17-18)
    p.add_argument(
        "--budget",
        type=float,
        default=0.20,
        help="Target full-backbone ratio rho in [0, 1].",
    )
    p.add_argument(
        "--max-lightweight-steps",
        type=str,
        default="5",
        help="Maximum consecutive lightweight updates M (default: 5; use 'inf' for unconstrained).",
    )
    p.add_argument(
        "--period",
        type=int,
        default=None,
        help="Explicit full-backbone interval for periodic allocator (default: round(1/rho)).",
    )

    # Calibration options
    p.add_argument("--calibration", type=Path, default=None)
    p.add_argument("--calib-split", type=str, default="train")
    p.add_argument("--calib-sequences", type=int, default=6)
    p.add_argument(
        "--tau-multipliers",
        type=float,
        nargs="+",
        default=[0.8, 1.0, 1.2],
    )
    p.add_argument(
        "--eta-ratios",
        type=float,
        nargs="+",
        default=[0.001, 0.005, 0.01, 0.025],
    )

    # Evaluation options
    p.add_argument("--eval-split", type=str, default="val")
    p.add_argument("--eval-sequences", type=int, default=None)
    p.add_argument("--max-windows", type=int, default=None)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def build_allocator(
    allocator_name: str,
    target_budget: float,
    tau_init: float = 0.0,
    eta: float = 0.0,
    max_lightweight_steps: Optional[int] = 5,
    period: Optional[int] = None,
    seed: int = 42,
):
    if allocator_name == "redy":
        return ReDyAllocator(
            target_budget=target_budget,
            init_threshold=tau_init,
            step_size=eta,
            max_lightweight_steps=max_lightweight_steps,
        )
    if allocator_name == "full":
        return CausalBaselineAllocator(method="periodic", target_budget=1.0, period=1)
    if allocator_name == "lightweight":
        return CausalBaselineAllocator(
            method="periodic", target_budget=0.0, period=10**9
        )
    return CausalBaselineAllocator(
        method=allocator_name,
        target_budget=target_budget,
        init_threshold=tau_init,
        step_size=eta,
        max_lightweight_steps=max_lightweight_steps,
        period=period,
        seed=seed,
    )


@torch.inference_mode()
def collect_open_loop_scores(
    seq_dir: Path,
    dataset_cfg,
    redy_model: ReDyRVTDetector,
    padder,
    device: torch.device,
    allocator_name: str,
    max_windows: Optional[int] = None,
) -> np.ndarray:
    """Collect open-loop score scale on a held-out calibration sequence (no labels used)."""
    meta = get_sequence_meta(seq_dir, dataset_cfg)
    committed_states: Optional[RecurrentStates] = None
    trajectory: List[torch.Tensor] = []
    prev_event: Optional[torch.Tensor] = None
    prev_count: Optional[float] = None
    scores: List[float] = []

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

            if allocator_name in ("redy", "repr_diff"):
                _, light_states, z_light = redy_model.forward_lightweight_backbone(
                    event, committed_states, return_representation=True
                )
                if allocator_name == "redy" and idx >= 2:
                    scores.append(
                        compute_dynamics_residual(z_light, trajectory[-1], trajectory[-2])
                    )
                elif allocator_name == "repr_diff" and idx >= 2:
                    scores.append(compute_repr_difference(z_light, trajectory[-1]))

                trajectory.append(z_light.detach())
                if len(trajectory) > 2:
                    trajectory.pop(0)

                if idx < 2:
                    _, full_states = redy_model.forward_full_backbone(
                        event, committed_states
                    )
                    committed_states = detach_recurrent_states(full_states)
                else:
                    committed_states = detach_recurrent_states(light_states)

            elif allocator_name == "voxel_diff":
                if prev_event is not None and idx >= 2:
                    scores.append(compute_input_variation(event, prev_event))
                prev_event = event.detach()

            elif allocator_name == "event_count":
                score, prev_count = compute_event_count_change(event, prev_count)
                if idx >= 2:
                    scores.append(score)

    return np.asarray(scores, dtype=np.float64)


@torch.inference_mode()
def run_causal_sequence(
    seq_dir: Path,
    dataset_cfg,
    model_cfg,
    redy_model: ReDyRVTDetector,
    padder,
    device: torch.device,
    allocator,
    state_update: str = "lightweight",
    max_windows: Optional[int] = None,
    evaluator: Optional[Any] = None,
    seq_seed_offset: int = 0,
) -> Tuple[AllocationStats, Optional[List[np.ndarray]], Optional[List[np.ndarray]]]:
    """Run strict single-pass causal inference on one sequence (Algorithm 2)."""
    if evaluator is not None:
        from utils.evaluation.prophesee.io.box_loading import to_prophesee

    if isinstance(allocator, CausalBaselineAllocator):
        allocator.reset(sequence_seed_offset=seq_seed_offset)
    else:
        allocator.reset()

    meta = get_sequence_meta(seq_dir, dataset_cfg)
    label_source = (
        make_label_source(seq_dir, dataset_cfg) if evaluator is not None else None
    )
    labels_out: Optional[List[np.ndarray]] = [] if evaluator is not None else None
    preds_out: Optional[List[np.ndarray]] = [] if evaluator is not None else None

    committed_states: Optional[RecurrentStates] = None
    stats = AllocationStats(num_sequences=1)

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

            predictions, committed_states, decision = redy_model.forward_step(
                x=event,
                prev_states=committed_states,
                allocator=allocator,
                state_update=state_update,
                run_detection=(evaluator is not None),
            )
            stats.record(decision)

            if evaluator is not None and predictions is not None:
                processed = postprocess(
                    prediction=predictions,
                    num_classes=model_cfg.head.num_classes,
                    conf_thre=model_cfg.postprocess.confidence_threshold,
                    nms_thre=model_cfg.postprocess.nms_threshold,
                )
                label = label_source._get_labels_from_repr_idx(idx)
                if label is not None:
                    labels_p, preds_p = to_prophesee([label], [processed[0]])
                    evaluator.add_labels(labels_p)
                    evaluator.add_predictions(preds_p)
                    labels_out.extend(labels_p)
                    preds_out.extend(preds_p)

    stats.final_threshold_sum = float(getattr(allocator, "threshold", 0.0))
    return stats, labels_out, preds_out


def calibrate_allocator(
    args: argparse.Namespace,
    dataset_cfg,
    model_cfg,
    redy_model: ReDyRVTDetector,
    padder,
    device: torch.device,
) -> Dict[str, Any]:
    if args.allocator not in SCORE_BASED_ALLOCATORS:
        raise ValueError(
            f"Calibration only applies to score-based allocators {SCORE_BASED_ALLOCATORS}"
        )
    if not 0.0 < args.budget < 1.0:
        raise ValueError("--budget must lie strictly in (0, 1) for calibration")

    all_dirs = list_sequence_dirs(dataset_cfg, split=args.calib_split)
    calib_dirs = all_dirs[-min(args.calib_sequences, len(all_dirs)) :]
    max_lw = parse_max_lightweight_steps(args.max_lightweight_steps)

    print(
        f"Calibrating {args.allocator} on {len(calib_dirs)} held-out '{args.calib_split}' "
        f"sequences (target rho={args.budget:.2f}, M={args.max_lightweight_steps})"
    )

    score_arrays = [
        collect_open_loop_scores(
            seq_dir=seq_dir,
            dataset_cfg=dataset_cfg,
            redy_model=redy_model,
            padder=padder,
            device=device,
            allocator_name=args.allocator,
            max_windows=args.max_windows,
        )
        for seq_dir in tqdm(calib_dirs, desc="Collecting calibration scores")
    ]
    merged = np.concatenate(score_arrays)
    base_tau = float(np.quantile(merged, 1.0 - args.budget))
    print(
        f"Open-loop scores: n={len(merged)}, mean={merged.mean():.6g}, "
        f"quantile({1.0 - args.budget:.2f})={base_tau:.6g}"
    )

    candidates = []
    for tau_mult in args.tau_multipliers:
        tau_init = base_tau * tau_mult
        for eta_ratio in args.eta_ratios:
            eta = base_tau * eta_ratio
            allocator = build_allocator(
                allocator_name=args.allocator,
                target_budget=args.budget,
                tau_init=tau_init,
                eta=eta,
                max_lightweight_steps=max_lw,
                seed=args.seed,
            )
            agg = AllocationStats()
            for seq_idx, seq_dir in enumerate(calib_dirs):
                stats, _, _ = run_causal_sequence(
                    seq_dir=seq_dir,
                    dataset_cfg=dataset_cfg,
                    model_cfg=model_cfg,
                    redy_model=redy_model,
                    padder=padder,
                    device=device,
                    allocator=allocator,
                    state_update=args.state_update,
                    max_windows=args.max_windows,
                    evaluator=None,
                    seq_seed_offset=seq_idx,
                )
                agg.merge(stats)

            summary = agg.summary()
            budget_err = abs(summary["realized_budget"] - args.budget)
            candidates.append(
                {
                    "tau_multiplier": tau_mult,
                    "eta_ratio": eta_ratio,
                    "tau_init": tau_init,
                    "eta": eta,
                    "budget_error": budget_err,
                    "calibration_stats": summary,
                }
            )
            print(
                f"  tau_mult={tau_mult:g}, eta_ratio={eta_ratio:g} -> "
                f"rho_hat={summary['realized_budget']:.5f}, "
                f"gamma_force={summary['forced_only_ratio']:.4f}"
            )

    selected = min(
        candidates,
        key=lambda c: (c["budget_error"], abs(c["tau_multiplier"] - 1.0), c["eta_ratio"]),
    )
    return {
        "protocol": "causal-single-pass",
        "allocator": args.allocator,
        "target_budget": args.budget,
        "max_lightweight_steps": "inf" if max_lw is None else max_lw,
        "calibration_split": args.calib_split,
        "calibration_sequences": [d.name for d in calib_dirs],
        "open_loop_score_stats": {
            "count": int(len(merged)),
            "mean": float(merged.mean()),
            "std": float(merged.std()),
            "quantile_1_minus_rho": base_tau,
        },
        "candidates": candidates,
        "selected": selected,
    }


def save_sequence_cache(
    path: Path,
    labels: Sequence[np.ndarray],
    predictions: Sequence[np.ndarray],
    stats: AllocationStats,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        labels=np.asarray(labels, dtype=object),
        predictions=np.asarray(predictions, dtype=object),
        stats=np.asarray(json.dumps(asdict(stats))),
    )


def load_sequence_cache(path: Path):
    with np.load(path, allow_pickle=True) as payload:
        labels = list(payload["labels"])
        predictions = list(payload["predictions"])
        stats = AllocationStats(**json.loads(str(payload["stats"].item())))
    return labels, predictions, stats


def evaluate_allocator(
    args: argparse.Namespace,
    dataset_cfg,
    model_cfg,
    redy_model: ReDyRVTDetector,
    padder,
    device: torch.device,
) -> Dict[str, Any]:
    eval_dirs = list_sequence_dirs(
        dataset_cfg, split=args.eval_split, max_sequences=args.eval_sequences
    )
    max_lw = parse_max_lightweight_steps(args.max_lightweight_steps)
    tau_init = 0.0
    eta = 0.0

    if args.allocator in SCORE_BASED_ALLOCATORS:
        if args.calibration is None:
            raise ValueError(
                f"--calibration JSON is required to evaluate '{args.allocator}'"
            )
        calib_data = json.loads(args.calibration.read_text(encoding="utf-8"))
        calib = calib_data.get("result", calib_data)
        if not math.isclose(float(calib["target_budget"]), args.budget, abs_tol=1e-9):
            raise ValueError(
                f"Calibration target_budget ({calib['target_budget']}) != --budget ({args.budget})"
            )
        tau_init = float(calib["selected"]["tau_init"])
        eta = float(calib["selected"]["eta"])

    allocator = build_allocator(
        allocator_name=args.allocator,
        target_budget=args.budget,
        tau_init=tau_init,
        eta=eta,
        max_lightweight_steps=max_lw,
        period=args.period,
        seed=args.seed,
    )

    from utils.evaluation.prophesee.evaluator import PropheseeEvaluator

    evaluator = PropheseeEvaluator(
        dataset=str(dataset_cfg.name),
        downsample_by_2=bool(dataset_cfg.downsample_by_factor_2),
    )
    agg = AllocationStats()
    cache_dir = args.cache_dir or (args.output.parent / f"{args.output.stem}_cache")
    t0 = time.time()

    for seq_idx, seq_dir in enumerate(eval_dirs, start=1):
        cache_path = cache_dir / f"{seq_dir.name}.npz"
        if cache_path.exists() and not args.no_cache:
            labels_p, preds_p, stats = load_sequence_cache(cache_path)
            evaluator.add_labels(labels_p)
            evaluator.add_predictions(preds_p)
            from_cache = True
        else:
            stats, labels_p, preds_p = run_causal_sequence(
                seq_dir=seq_dir,
                dataset_cfg=dataset_cfg,
                model_cfg=model_cfg,
                redy_model=redy_model,
                padder=padder,
                device=device,
                allocator=allocator,
                state_update=args.state_update,
                max_windows=args.max_windows,
                evaluator=evaluator,
                seq_seed_offset=seq_idx,
            )
            if not args.no_cache:
                save_sequence_cache(cache_path, labels_p, preds_p, stats)
            from_cache = False

        agg.merge(stats)
        summary = agg.summary()
        print(
            f"[{seq_idx:03d}/{len(eval_dirs):03d}] {seq_dir.name} "
            f"(cache={from_cache}) | rho_hat={summary['realized_budget']:.5f} | "
            f"gamma_force={summary['forced_only_ratio']:.4f} | "
            f"elapsed={(time.time() - t0) / 60:.1f}m",
            flush=True,
        )

    metrics = evaluator.evaluate_buffer(
        img_height=int(model_cfg.backbone.in_res_hw[0]),
        img_width=int(model_cfg.backbone.in_res_hw[1]),
    )
    return {
        "protocol": "causal-single-pass",
        "allocator": args.allocator,
        "state_update": args.state_update,
        "eval_split": args.eval_split,
        "num_sequences": len(eval_dirs),
        "target_budget": args.budget,
        "max_lightweight_steps": "inf" if max_lw is None else max_lw,
        "tau_init": tau_init if args.allocator in SCORE_BASED_ALLOCATORS else None,
        "eta": eta if args.allocator in SCORE_BASED_ALLOCATORS else None,
        "allocation": agg.summary(),
        "metrics": {k: float(v) for k, v in metrics.items()},
        "elapsed_seconds": time.time() - t0,
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)

    dataset_cfg = load_dataset_config(args.dataset_cfg, data_root=args.data_root)
    full_detector, model_cfg, padder = build_rvt_detector(
        dataset_cfg=dataset_cfg,
        checkpoint=args.full_checkpoint,
        device=device,
        partition_split_32=args.partition_split_32,
        eval_mode=True,
    )
    redy_model = ReDyRVTDetector(
        full_detector=full_detector, freeze_full_detector=True
    ).to(device).eval()

    if args.allocator != "full":
        if args.lightweight_checkpoint is None:
            raise ValueError(
                "--lightweight-checkpoint is required unless --allocator full"
            )
        redy_model.load_lightweight_checkpoint(
            args.lightweight_checkpoint, map_location=device
        )

    if args.mode == "calibrate":
        result = calibrate_allocator(
            args, dataset_cfg, model_cfg, redy_model, padder, device
        )
    else:
        result = evaluate_allocator(
            args, dataset_cfg, model_cfg, redy_model, padder, device
        )

    payload = {
        "args": vars(args),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "result": result,
    }
    write_json(args.output, payload)
    print(json.dumps(result, indent=2, default=str))
    print(f"Saved result to {args.output}")


if __name__ == "__main__":
    main()

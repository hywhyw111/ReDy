"""Efficiency Evaluation for ReDy^RVT: Streaming Latency and Executed FLOPs (Table 1, Fig. 6).

Follows the paper's exact measurement protocol (Section "Implementation Details"):
  - Batch-one streaming inference.
  - Discard the first 50 windows as warm-up and measure the average latency over
    the following 500 windows with CUDA synchronization before and after timing.
  - End-to-end streaming latency includes backbone computation, allocation
    decision, recurrent state update, and detection head.
  - Average executed backbone FLOPs per window are computed via PyTorch's
    FlopCounterMode across full-backbone budgets rho in {0.0, 0.20, 0.33, 0.50, 1.0}.

Checkpoints are optional because latency and FLOPs depend only on architecture
and input resolution.

Example:
    python scripts/benchmark_efficiency.py \
        --dataset-cfg config/dataset/gen4.yaml \
        --budgets 0.0 0.20 0.33 0.50 1.0 \
        --warmup 50 --measured-windows 500 \
        --output outputs/efficiency/redy_rvt_1mpx.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from models.detection.yolox.utils.boxes import postprocess
from redy.allocator import ReDyAllocator
from redy.data_utils import (
    build_rvt_detector,
    load_dataset_config,
    write_json,
)
from redy.models.redy_rvt import (
    ReDyRVTDetector,
    detach_recurrent_states,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ReDy^RVT batch-1 streaming latency and executed FLOPs benchmark"
    )
    p.add_argument("--dataset-cfg", type=Path, default=Path("config/dataset/gen4.yaml"))
    p.add_argument("--full-checkpoint", type=Path, default=None)
    p.add_argument("--lightweight-checkpoint", type=Path, default=None)
    p.add_argument("--partition-split-32", type=int, default=None, choices=(1, 2, 4))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--fp16", action="store_true", help="Benchmark under FP16 autocast.")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--measured-windows", type=int, default=500)
    p.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=[0.0, 0.20, 0.33, 0.50, 1.0],
        help="Full-backbone budgets rho to benchmark.",
    )
    p.add_argument("--max-lightweight-steps", type=int, default=5)
    p.add_argument("--skip-flops", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def count_flops(fn) -> int:
    counter = FlopCounterMode(display=False)
    with counter:
        fn()
    return int(counter.get_total_flops())


@torch.inference_mode()
def measure_backbone_flops(
    redy_model: ReDyRVTDetector,
    sample_event: torch.Tensor,
    budgets: List[float],
) -> Dict[str, object]:
    """Measure full-backbone, lightweight-backbone, and budget-weighted executed FLOPs."""
    full_backbone_flops = count_flops(
        lambda: redy_model.forward_full_backbone(sample_event, None)
    )
    lightweight_backbone_flops = count_flops(
        lambda: redy_model.forward_lightweight_backbone(
            sample_event, None, return_representation=False
        )
    )
    feats, _ = redy_model.forward_full_backbone(sample_event, None)
    head_flops = count_flops(lambda: redy_model.forward_detect(feats))

    giga = 1e9
    per_budget = {}
    for rho in budgets:
        # On causal ReDy windows:
        #   - Lightweight path always runs (every window).
        #   - Full backbone additionally runs with probability rho.
        # Standalone endpoints: rho=0 (lightweight only), rho=1 (full backbone only).
        if rho <= 0.0:
            avg_backbone = float(lightweight_backbone_flops)
        elif rho >= 1.0:
            avg_backbone = float(full_backbone_flops)
        else:
            avg_backbone = float(lightweight_backbone_flops) + rho * float(
                full_backbone_flops
            )
        per_budget[f"rho_{rho:.2f}"] = {
            "budget": rho,
            "avg_backbone_gflops": avg_backbone / giga,
            "avg_total_gflops": (avg_backbone + head_flops) / giga,
            "backbone_reduction_pct": (1.0 - avg_backbone / full_backbone_flops) * 100.0,
        }

    return {
        "full_backbone_gflops": full_backbone_flops / giga,
        "lightweight_backbone_gflops": lightweight_backbone_flops / giga,
        "fpn_head_gflops": head_flops / giga,
        "per_budget": per_budget,
    }


@torch.inference_mode()
def measure_streaming_latency(
    redy_model: ReDyRVTDetector,
    model_cfg,
    sample_event: torch.Tensor,
    device: torch.device,
    rho: float,
    warmup: int,
    measured_windows: int,
    max_lightweight_steps: int,
    use_fp16: bool,
) -> Dict[str, float]:
    """Measure batch-1 end-to-end streaming latency (ms/window) at budget rho."""
    amp_ctx = (
        (lambda: torch.autocast(device_type=device.type, dtype=torch.float16))
        if (use_fp16 and device.type == "cuda")
        else nullcontext
    )

    total_windows = warmup + measured_windows
    times_ms: List[float] = []
    committed_states = None

    # Initialize threshold at 0 so the online controller tracks exact budget rho on synthetic inputs.
    allocator = ReDyAllocator(
        target_budget=rho,
        init_threshold=0.0,
        step_size=0.01,
        max_lightweight_steps=max_lightweight_steps if 0.0 < rho < 1.0 else None,
    )
    allocator.reset()
    n_full = 0

    for idx in range(total_windows):
        # Slight perturbation keeps dynamics residuals realistic across synthetic windows.
        event = sample_event * (1.0 + 0.01 * np.sin(idx * 0.3))
        _sync(device)
        t_start = time.perf_counter()

        with amp_ctx():
            if rho >= 1.0:
                features, full_states = redy_model.forward_full_backbone(
                    event, committed_states
                )
                committed_states = detach_recurrent_states(full_states)
                use_full = True
            elif rho <= 0.0:
                features, light_states, _ = redy_model.forward_lightweight_backbone(
                    event, committed_states, return_representation=False
                )
                committed_states = detach_recurrent_states(light_states)
                use_full = False
            else:
                light_features, light_states, z_light = (
                    redy_model.forward_lightweight_backbone(
                        event, committed_states, return_representation=True
                    )
                )
                decision = allocator.step(z_light)
                use_full = decision.use_full_backbone or committed_states is None
                if use_full:
                    features, full_states = redy_model.forward_full_backbone(
                        event, committed_states
                    )
                    committed_states = detach_recurrent_states(full_states)
                else:
                    features = light_features
                    committed_states = detach_recurrent_states(light_states)

            predictions, _ = redy_model.forward_detect(features)

        _ = postprocess(
            prediction=predictions.float(),
            num_classes=model_cfg.head.num_classes,
            conf_thre=model_cfg.postprocess.confidence_threshold,
            nms_thre=model_cfg.postprocess.nms_threshold,
        )
        _sync(device)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        if idx >= warmup:
            times_ms.append(elapsed_ms)
            if use_full:
                n_full += 1

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "budget": rho,
        "realized_budget": n_full / float(measured_windows),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p99_ms": float(np.percentile(arr, 99)),
        "fps": float(1000.0 / arr.mean()),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset_cfg = load_dataset_config(args.dataset_cfg)
    full_detector, model_cfg, padder = build_rvt_detector(
        dataset_cfg=dataset_cfg,
        checkpoint=args.full_checkpoint,
        device=device,
        partition_split_32=args.partition_split_32,
        lenient=True,
        eval_mode=True,
    )
    redy_model = ReDyRVTDetector(
        full_detector=full_detector, freeze_full_detector=True
    ).to(device).eval()

    if args.lightweight_checkpoint is not None:
        redy_model.load_lightweight_checkpoint(
            args.lightweight_checkpoint, map_location=device
        )

    in_res_hw = tuple(model_cfg.backbone.in_res_hw)
    in_channels = int(getattr(model_cfg.backbone, "input_channels", 20))
    sample_event = torch.randn(1, in_channels, in_res_hw[0], in_res_hw[1], device=device)
    sample_event = padder.pad_tensor_ev_repr(sample_event)

    print(
        f"Benchmarking ReDy^RVT | dataset={dataset_cfg.name} | "
        f"input={tuple(sample_event.shape)} | device={device} | "
        f"fp16={args.fp16}"
    )

    flops_report: Optional[Dict[str, object]] = None
    if not args.skip_flops:
        flops_report = measure_backbone_flops(redy_model, sample_event, args.budgets)

    latency_report: Dict[str, Dict[str, float]] = {}
    for rho in args.budgets:
        res = measure_streaming_latency(
            redy_model=redy_model,
            model_cfg=model_cfg,
            sample_event=sample_event,
            device=device,
            rho=rho,
            warmup=args.warmup,
            measured_windows=args.measured_windows,
            max_lightweight_steps=args.max_lightweight_steps,
            use_fp16=args.fp16,
        )
        latency_report[f"rho_{rho:.2f}"] = res
        print(
            f"  rho={rho:4.2f} (realized={res['realized_budget']:.3f}) | "
            f"latency={res['mean_ms']:.2f} +/- {res['std_ms']:.2f} ms | "
            f"FPS={res['fps']:.1f}"
        )

    full_ms = latency_report.get("rho_1.00", {}).get("mean_ms")
    if full_ms:
        for key, entry in latency_report.items():
            entry["speedup_vs_full"] = full_ms / entry["mean_ms"]
            entry["latency_reduction_pct"] = (1.0 - entry["mean_ms"] / full_ms) * 100.0

    payload = {
        "config": {
            "dataset": str(dataset_cfg.name),
            "input_shape": list(sample_event.shape),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "fp16": args.fp16,
            "warmup": args.warmup,
            "measured_windows": args.measured_windows,
            "full_params_m": redy_model.full_parameter_count() / 1e6,
            "lightweight_params_m": redy_model.lightweight_parameter_count() / 1e6,
        },
        "flops": flops_report,
        "latency": latency_report,
    }
    if args.output is not None:
        write_json(args.output, payload)
        print(f"Saved benchmark report to {args.output}")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

"""Two-Stage Lightweight Backbone Distillation (Algorithm 1, Eq. 8-13).

Phase A: Teacher-Forced State Distillation (Eq. 8-9).
Phase B: Detection-Aware Rollout Distillation (Eq. 10-13).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from redy.models.redy_rvt import (
    ReDyRVTDetector,
    RecurrentStates,
    detach_recurrent_states,
)


@dataclass
class PhaseAConfig:
    """Hyperparameters for Phase A: Teacher-Forced State Distillation (Appendix C.1)."""

    epochs: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_accum_windows: int = 8
    max_windows: int = 300
    max_sequences: Optional[int] = None
    grad_clip: float = 1.0
    use_amp: bool = False


@dataclass
class PhaseBConfig:
    """Hyperparameters for Phase B: Detection-Aware Rollout Distillation (Appendix C.1)."""

    epochs: int = 20
    lr: float = 2e-4
    rollout_min_k: int = 3
    rollout_max_k: int = 5
    lambda_state: float = 0.1
    lambda_det: float = 1.0
    max_windows: int = 300
    max_sequences: Optional[int] = None
    grad_clip: float = 1.0
    eval_every: int = 5
    eval_sequences: Optional[int] = 10
    eval_period: int = 5  # 20% periodic full backbone budget during intermediate eval


def phase_a_state_loss(
    light_states: RecurrentStates,
    teacher_states: RecurrentStates,
) -> torch.Tensor:
    """Compute Phase A teacher-forced state distillation loss L_A (Eq. 9).

        L_A = (1 / L) * sum_{l=1}^L (
            ||h_t^{L,(l)} - sg[h_t^{F,(l)}]||_1
            + 0.5 * ||c_t^{L,(l)} - sg[c_t^{F,(l)}]||_1
        )
    """
    num_stages = len(light_states)
    loss = torch.zeros((), device=light_states[0][0].device, dtype=light_states[0][0].dtype)
    for (h_light, c_light), (h_teacher, c_teacher) in zip(light_states, teacher_states):
        loss = loss + F.l1_loss(h_light, h_teacher.detach())
        loss = loss + 0.5 * F.l1_loss(c_light, c_teacher.detach())
    return loss / float(num_stages)


def phase_b_state_loss(
    light_states: RecurrentStates,
    teacher_states: RecurrentStates,
) -> torch.Tensor:
    """Compute Phase B hidden-state alignment loss l_t^state (Eq. 11).

        l_t^state = (1 / L) * sum_{l=1}^L ||h_t^{L,(l)} - sg[h_t^{F,(l)}]||_1
    """
    num_stages = len(light_states)
    loss = torch.zeros((), device=light_states[0][0].device, dtype=light_states[0][0].dtype)
    for (h_light, _), (h_teacher, _) in zip(light_states, teacher_states):
        loss = loss + F.l1_loss(h_light, h_teacher.detach())
    return loss / float(num_stages)


def train_phase_a(
    redy_model: ReDyRVTDetector,
    dataset_cfg,
    padder,
    cfg: PhaseAConfig,
    output_dir: Path,
    device: torch.device,
) -> List[Dict[str, float]]:
    """Run Phase A: Teacher-Forced State Distillation (Algorithm 1 lines 2-11)."""
    import h5py
    from tqdm import tqdm

    from redy.data_utils import get_sequence_meta, list_sequence_dirs

    output_dir.mkdir(parents=True, exist_ok=True)
    redy_model.freeze_full_detector()
    redy_model.full_detector.eval()
    redy_model.lightweight_blocks.train()

    optimizer = torch.optim.AdamW(
        redy_model.lightweight_blocks.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda") if (cfg.use_amp and device.type == "cuda") else None
    seq_dirs = list_sequence_dirs(dataset_cfg, "train", cfg.max_sequences)
    history: List[Dict[str, float]] = []

    print(
        f"[Phase A] {len(seq_dirs)} sequences | epochs={cfg.epochs} | "
        f"lr={cfg.lr} | accum={cfg.grad_accum_windows} windows"
    )

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        total_loss = 0.0
        n_windows_seen = 0
        optimizer.zero_grad(set_to_none=True)

        for seq_dir in tqdm(seq_dirs, desc=f"PhaseA ep{epoch}/{cfg.epochs}", leave=False):
            meta = get_sequence_meta(seq_dir, dataset_cfg)
            with h5py.File(meta.event_repr_path, "r") as h5f:
                data = h5f["data"]
                n_win = min(int(data.shape[0]), cfg.max_windows)
                teacher_prev: Optional[RecurrentStates] = None

                for idx in range(n_win):
                    event = (
                        torch.from_numpy(data[idx])
                        .unsqueeze(0)
                        .to(device=device, dtype=torch.float32)
                    )
                    event = padder.pad_tensor_ev_repr(event)

                    with torch.no_grad():
                        _, teacher_states, downsampled_inputs, _ = (
                            redy_model.forward_full_with_stage_features(
                                event, teacher_prev
                            )
                        )
                        teacher_states = detach_recurrent_states(teacher_states)

                    with torch.amp.autocast(
                        device_type=device.type, enabled=(scaler is not None)
                    ):
                        light_states = redy_model.forward_lightweight_from_downsampled(
                            downsampled_inputs=downsampled_inputs,
                            prev_states=teacher_prev,
                        )
                        loss = (
                            phase_a_state_loss(light_states, teacher_states)
                            / float(cfg.grad_accum_windows)
                        )

                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    total_loss += float(loss.item()) * cfg.grad_accum_windows
                    n_windows_seen += 1
                    teacher_prev = teacher_states

                    if n_windows_seen % cfg.grad_accum_windows == 0:
                        if scaler is not None:
                            scaler.unscale_(optimizer)
                            nn.utils.clip_grad_norm_(
                                redy_model.lightweight_blocks.parameters(),
                                cfg.grad_clip,
                            )
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            nn.utils.clip_grad_norm_(
                                redy_model.lightweight_blocks.parameters(),
                                cfg.grad_clip,
                            )
                            optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

        if n_windows_seen % cfg.grad_accum_windows != 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(
                    redy_model.lightweight_blocks.parameters(), cfg.grad_clip
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(
                    redy_model.lightweight_blocks.parameters(), cfg.grad_clip
                )
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        avg_loss = total_loss / max(n_windows_seen, 1)
        elapsed = time.time() - t0
        record = {
            "epoch": epoch,
            "loss": avg_loss,
            "windows": n_windows_seen,
            "elapsed_s": elapsed,
        }
        history.append(record)
        print(
            f"  [Phase A] Epoch {epoch}/{cfg.epochs}: "
            f"L_A={avg_loss:.6f} ({n_windows_seen} windows, {elapsed:.1f}s)"
        )
        redy_model.save_lightweight_checkpoint(
            output_dir / f"lightweight_phase_a_ep{epoch:02d}.pt"
        )

    redy_model.save_lightweight_checkpoint(output_dir / "lightweight_phase_a.pt")
    return history


@torch.inference_mode()
def evaluate_periodic_map(
    redy_model: ReDyRVTDetector,
    dataset_cfg,
    model_cfg,
    padder,
    device: torch.device,
    period: int = 5,
    max_sequences: Optional[int] = 10,
) -> Dict[str, float]:
    """Intermediate validation at fixed periodic full-backbone budget (Appendix C.1)."""
    import h5py

    from models.detection.yolox.utils.boxes import postprocess
    from redy.allocator import CausalBaselineAllocator
    from redy.data_utils import get_sequence_meta, list_sequence_dirs, make_label_source
    from utils.evaluation.prophesee.evaluator import PropheseeEvaluator
    from utils.evaluation.prophesee.io.box_loading import to_prophesee

    redy_model.eval()
    evaluator = PropheseeEvaluator(
        dataset=str(dataset_cfg.name),
        downsample_by_2=bool(dataset_cfg.downsample_by_factor_2),
    )
    seq_dirs = list_sequence_dirs(dataset_cfg, "val", max_sequences)
    allocator = CausalBaselineAllocator(method="periodic", period=period)

    for seq_dir in seq_dirs:
        meta = get_sequence_meta(seq_dir, dataset_cfg)
        label_source = make_label_source(seq_dir, dataset_cfg)
        allocator.reset()
        committed_states: Optional[RecurrentStates] = None

        with h5py.File(meta.event_repr_path, "r") as h5f:
            data = h5f["data"]
            for idx in range(int(data.shape[0])):
                event = (
                    torch.from_numpy(data[idx])
                    .unsqueeze(0)
                    .to(device=device, dtype=torch.float32)
                )
                event = padder.pad_tensor_ev_repr(event)
                predictions, committed_states, _ = redy_model.forward_step(
                    x=event,
                    prev_states=committed_states,
                    allocator=allocator,
                    state_update="lightweight",
                    run_detection=True,
                )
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

    metrics = evaluator.evaluate_buffer(
        img_height=int(model_cfg.backbone.in_res_hw[0]),
        img_width=int(model_cfg.backbone.in_res_hw[1]),
    )
    return {
        "mAP": float(metrics.get("AP", 0.0)),
        "AP_50": float(metrics.get("AP_50", 0.0)),
    }


def train_phase_b(
    redy_model: ReDyRVTDetector,
    dataset_cfg,
    model_cfg,
    padder,
    cfg: PhaseBConfig,
    output_dir: Path,
    device: torch.device,
) -> List[Dict[str, float]]:
    """Run Phase B: Detection-Aware Rollout Distillation (Algorithm 1 lines 12-26)."""
    import h5py
    from tqdm import tqdm

    from redy.data_utils import (
        compute_yolox_detection_loss,
        get_sequence_meta,
        list_sequence_dirs,
        make_label_source,
        set_detector_loss_mode,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    set_detector_loss_mode(redy_model.full_detector)
    redy_model.lightweight_blocks.train()

    optimizer = torch.optim.Adam(
        redy_model.lightweight_blocks.parameters(),
        lr=cfg.lr,
    )
    seq_dirs = list_sequence_dirs(dataset_cfg, "train", cfg.max_sequences)
    best_map = -1.0
    history: List[Dict[str, float]] = []

    print(
        f"[Phase B] {len(seq_dirs)} sequences | epochs={cfg.epochs} | lr={cfg.lr} | "
        f"K in [{cfg.rollout_min_k}, {cfg.rollout_max_k}] | "
        f"lambda_state={cfg.lambda_state}, lambda_det={cfg.lambda_det}"
    )

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        np.random.shuffle(seq_dirs)
        total_state_loss = 0.0
        total_det_loss = 0.0
        n_rollouts = 0
        n_state_steps = 0
        n_det_steps = 0

        for seq_dir in tqdm(seq_dirs, desc=f"PhaseB ep{epoch}/{cfg.epochs}", leave=False):
            meta = get_sequence_meta(seq_dir, dataset_cfg)
            label_source = make_label_source(seq_dir, dataset_cfg)

            with h5py.File(meta.event_repr_path, "r") as h5f:
                data = h5f["data"]
                n_win = min(int(data.shape[0]), cfg.max_windows)
                if n_win < 2:
                    continue

                # Step 1: Collect frozen full-backbone state trajectory for this sequence.
                teacher_trajectory: List[RecurrentStates] = []
                teacher_prev: Optional[RecurrentStates] = None
                with torch.no_grad():
                    for idx in range(n_win):
                        event = (
                            torch.from_numpy(data[idx])
                            .unsqueeze(0)
                            .to(device=device, dtype=torch.float32)
                        )
                        event = padder.pad_tensor_ev_repr(event)
                        _, states = redy_model.forward_full_backbone(event, teacher_prev)
                        teacher_prev = detach_recurrent_states(states)
                        teacher_trajectory.append(teacher_prev)

                # Step 2: Sample rollout segments J = {t+1, ..., t+K} with K in [k_min, k_max].
                anchor_idx = 0
                while anchor_idx < n_win - 1:
                    k_len = int(
                        np.random.randint(cfg.rollout_min_k, cfg.rollout_max_k + 1)
                    )
                    k_len = min(k_len, n_win - anchor_idx - 1)
                    if k_len < 1:
                        break

                    optimizer.zero_grad(set_to_none=True)
                    light_states = teacher_trajectory[anchor_idx]
                    segment_loss = torch.zeros((), device=device)

                    for step in range(1, k_len + 1):
                        j = anchor_idx + step
                        event = (
                            torch.from_numpy(data[j])
                            .unsqueeze(0)
                            .to(device=device, dtype=torch.float32)
                        )
                        event = padder.pad_tensor_ev_repr(event)

                        # Propagate lightweight backbone using its OWN previous state (Eq. 10).
                        light_features, light_states, _ = (
                            redy_model.forward_lightweight_backbone(
                                event, light_states, return_representation=False
                            )
                        )

                        if cfg.lambda_state > 0.0:
                            l_state = phase_b_state_loss(
                                light_states, teacher_trajectory[j]
                            )
                            segment_loss = segment_loss + cfg.lambda_state * l_state
                            total_state_loss += float(l_state.item())
                            n_state_steps += 1

                        if cfg.lambda_det > 0.0:
                            label = label_source._get_labels_from_repr_idx(j)
                            if label is not None:
                                l_det = compute_yolox_detection_loss(
                                    redy_model.full_detector,
                                    light_features,
                                    label,
                                )
                                segment_loss = segment_loss + cfg.lambda_det * l_det
                                total_det_loss += float(l_det.item())
                                n_det_steps += 1

                    # Average objective over rollout length |J| = K (Eq. 13).
                    segment_loss = segment_loss / float(k_len)
                    if segment_loss.requires_grad:
                        segment_loss.backward()
                        if cfg.grad_clip > 0.0:
                            nn.utils.clip_grad_norm_(
                                redy_model.lightweight_blocks.parameters(),
                                cfg.grad_clip,
                            )
                        optimizer.step()
                        n_rollouts += 1

                    anchor_idx += k_len + 1

            del teacher_trajectory
            if device.type == "cuda":
                torch.cuda.empty_cache()

        elapsed = time.time() - t0
        record: Dict[str, float] = {
            "epoch": epoch,
            "state_loss": total_state_loss / max(n_state_steps, 1),
            "det_loss": total_det_loss / max(n_det_steps, 1),
            "rollouts": n_rollouts,
            "elapsed_s": elapsed,
        }
        print(
            f"  [Phase B] Epoch {epoch}/{cfg.epochs}: "
            f"l_state={record['state_loss']:.4f}, l_det={record['det_loss']:.4f} "
            f"({n_rollouts} rollouts, {elapsed:.1f}s)"
        )

        redy_model.save_lightweight_checkpoint(
            output_dir / f"lightweight_phase_b_ep{epoch:02d}.pt"
        )

        if cfg.eval_every > 0 and (epoch % cfg.eval_every == 0 or epoch == cfg.epochs):
            val_metrics = evaluate_periodic_map(
                redy_model=redy_model,
                dataset_cfg=dataset_cfg,
                model_cfg=model_cfg,
                padder=padder,
                device=device,
                period=cfg.eval_period,
                max_sequences=cfg.eval_sequences,
            )
            record["val_mAP"] = val_metrics["mAP"]
            record["val_AP_50"] = val_metrics["AP_50"]
            print(
                f"  >>> [Val @ {100.0 / cfg.eval_period:.0f}% periodic] "
                f"mAP={val_metrics['mAP']:.4f}, AP50={val_metrics['AP_50']:.4f}"
            )
            if val_metrics["mAP"] > best_map:
                best_map = val_metrics["mAP"]
                redy_model.save_lightweight_checkpoint(
                    output_dir / "lightweight_best.pt"
                )
            set_detector_loss_mode(redy_model.full_detector)
            redy_model.lightweight_blocks.train()

        history.append(record)

    redy_model.save_lightweight_checkpoint(output_dir / "lightweight_final.pt")
    return history

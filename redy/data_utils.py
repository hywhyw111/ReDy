"""Dataset, config, and RVT detector loading utilities for ReDy."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

try:
    import hdf5plugin  # noqa: F401
except ImportError:
    hdf5plugin = None

from config.modifier import dynamically_modify_train_config
from data.genx_utils.labels import ObjectLabels
from data.utils.types import DatasetType
from models.detection.yolox_extension.models.detector import YoloXDetector
from utils.padding import InputPadderFromShape


@dataclass(frozen=True)
class SequenceMeta:
    name: str
    sequence_dir: Path
    event_repr_path: Path
    timestamps_path: Path
    objframe_map_path: Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_json(path: Union[str, Path], payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def dataset_type_from_name(name: str) -> DatasetType:
    normalized = name.lower()
    if normalized == "gen1":
        return DatasetType.GEN1
    if normalized in ("gen4", "1mpx"):
        return DatasetType.GEN4
    if normalized == "dsec":
        return DatasetType.DSEC
    raise ValueError(f"Unsupported dataset name: {name}")


def load_dataset_config(
    dataset_cfg_path: Union[str, Path],
    data_root: Optional[Union[str, Path]] = None,
):
    root = repo_root()
    cfg_path = Path(dataset_cfg_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    base_cfg = OmegaConf.load(root / "config" / "dataset" / "base.yaml")
    dataset_cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.merge(base_cfg, dataset_cfg)
    if data_root is not None:
        cfg.path = str(data_root)
    return cfg


def load_rvt_model_config(
    dataset_cfg,
    embed_dim: int = 64,
    fpn_depth: float = 0.67,
    num_classes: Optional[int] = None,
    in_res_hw: Optional[List[int]] = None,
    partition_size: Optional[List[int]] = None,
    partition_split_32: Optional[int] = None,
):
    """Build the official RVT-B model configuration matching the target dataset."""
    root = repo_root()
    model_cfg = OmegaConf.load(
        root / "config" / "model" / "maxvit_yolox" / "default.yaml"
    ).model
    if "name" not in model_cfg:
        model_cfg.name = "rnndet"
    model_cfg.backbone.embed_dim = embed_dim
    model_cfg.fpn.depth = fpn_depth

    if partition_split_32 is not None:
        model_cfg.backbone.partition_split_32 = int(partition_split_32)
    elif str(dataset_cfg.name).lower() == "gen1":
        model_cfg.backbone.partition_split_32 = 1

    full_cfg = OmegaConf.create({"dataset": dataset_cfg, "model": model_cfg})
    dynamically_modify_train_config(full_cfg)

    if num_classes is not None:
        full_cfg.model.head.num_classes = int(num_classes)
    if in_res_hw is not None:
        full_cfg.model.backbone.in_res_hw = list(in_res_hw)
    if partition_size is not None:
        full_cfg.model.backbone.stage.attention.partition_size = list(partition_size)
    return full_cfg.model


def load_detector_checkpoint(
    model: YoloXDetector,
    checkpoint: Union[str, Path],
    lenient: bool = False,
) -> None:
    """Load an official RVT Lightning or raw PyTorch detector checkpoint."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = (
        ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    )
    if any(key.startswith("mdl.") for key in state_dict):
        state_dict = {
            key.removeprefix("mdl."): value
            for key, value in state_dict.items()
            if key.startswith("mdl.")
        }
    if not state_dict:
        raise RuntimeError(f"No detector weights found in checkpoint: {checkpoint}")

    if lenient:
        model_sd = model.state_dict()
        matched = {
            k: v
            for k, v in state_dict.items()
            if k in model_sd and model_sd[k].shape == v.shape
        }
        model.load_state_dict(matched, strict=False)
        return

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    if missing:
        print(f"Warning: checkpoint loaded with {len(missing)} missing keys")


def build_rvt_detector(
    dataset_cfg,
    checkpoint: Optional[Union[str, Path]] = None,
    device: Union[str, torch.device] = "cuda",
    partition_split_32: Optional[int] = None,
    lenient: bool = False,
    eval_mode: bool = True,
) -> Tuple[YoloXDetector, Any, InputPadderFromShape]:
    """Instantiate RVT-B detector, optionally load checkpoint, and return padder."""
    device = torch.device(device)
    model_cfg = load_rvt_model_config(
        dataset_cfg, partition_split_32=partition_split_32
    )
    detector = YoloXDetector(model_cfg).to(device)
    if checkpoint is not None:
        load_detector_checkpoint(detector, checkpoint, lenient=lenient)
    if eval_mode:
        detector.eval()
    padder = InputPadderFromShape(tuple(model_cfg.backbone.in_res_hw))
    return detector, model_cfg, padder


def event_repr_filename(downsample_by_factor_2: bool) -> str:
    suffix = "_ds2_nearest" if downsample_by_factor_2 else ""
    return f"event_representations{suffix}.h5"


def list_sequence_dirs(
    dataset_cfg,
    split: str,
    max_sequences: Optional[int] = None,
) -> List[Path]:
    split_dir = Path(dataset_cfg.path).expanduser() / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")
    seq_dirs = sorted(path for path in split_dir.iterdir() if path.is_dir())
    if max_sequences is not None:
        seq_dirs = seq_dirs[:max_sequences]
    if not seq_dirs:
        raise FileNotFoundError(f"No sequence directories found under {split_dir}")
    return seq_dirs


def get_sequence_meta(seq_dir: Path, dataset_cfg) -> SequenceMeta:
    ev_repr_dir = seq_dir / "event_representations_v2" / dataset_cfg.ev_repr_name
    ev_repr_path = ev_repr_dir / event_repr_filename(
        bool(dataset_cfg.downsample_by_factor_2)
    )
    timestamps_path = ev_repr_dir / "timestamps_us.npy"
    objframe_map_path = ev_repr_dir / "objframe_idx_2_repr_idx.npy"

    missing = [
        p for p in (ev_repr_path, timestamps_path, objframe_map_path) if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing sequence files for {seq_dir.name}: "
            + ", ".join(str(p) for p in missing)
        )
    return SequenceMeta(
        name=seq_dir.name,
        sequence_dir=seq_dir,
        event_repr_path=ev_repr_path,
        timestamps_path=timestamps_path,
        objframe_map_path=objframe_map_path,
    )


def make_label_source(seq_dir: Path, dataset_cfg):
    from data.genx_utils.sequence_for_streaming import SequenceForIter

    return SequenceForIter(
        path=seq_dir,
        ev_representation_name=str(dataset_cfg.ev_repr_name),
        sequence_length=1,
        dataset_type=dataset_type_from_name(str(dataset_cfg.name)),
        downsample_by_factor_2=bool(dataset_cfg.downsample_by_factor_2),
    )


def set_detector_loss_mode(detector: nn.Module) -> None:
    """Enable YOLOX training loss computation while keeping all weights & BN stats frozen."""
    detector.train()
    for param in detector.parameters():
        param.requires_grad_(False)
    for module in detector.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            module.eval()


def compute_yolox_detection_loss(
    detector: YoloXDetector,
    backbone_features: Dict[int, torch.Tensor],
    label,
) -> torch.Tensor:
    """Compute YOLOX detection loss L_det(D(f_t), y_t^*) (Eq. 12)."""
    device = next(iter(backbone_features.values())).device
    gt = ObjectLabels.get_labels_as_batched_tensor(
        obj_label_list=[label], format_="yolox"
    ).to(device=device, dtype=torch.float32)
    _, losses = detector.forward_detect(backbone_features=backbone_features, targets=gt)
    return losses["loss"]

"""Checkpoint files, made of tensors and plain Python containers only."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from libretensor.data.coco import ClassMap
from libretensor.models.registry import Family, build

FORMAT_VERSION = 1


def save_checkpoint(
    path: str | Path,
    *,
    family: str,
    model_cfg: dict[str, Any],
    class_map: ClassMap,
    model: nn.Module,
    ema_model: nn.Module | None,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    epoch: int,
    meta: dict[str, Any],
    train_state: dict[str, Any] | None = None,
) -> None:
    """Write a checkpoint atomically (temporary file + rename).

    ``epoch`` is the number of completed epochs, ``step`` the number of
    training iterations, including those whose update the gradient scaler
    skipped. ``meta`` must contain only plain Python values. ``train_state`` is
    what a run needs, beyond the weights and the optimizer, to continue from this
    checkpoint; tensors and plain Python values only.
    """
    checkpoint = {
        "format_version": FORMAT_VERSION,
        "family": family,
        "model_cfg": dict(model_cfg),
        "class_map": class_map.to_dict(),
        "model_state": model.state_dict(),
        "ema_state": ema_model.state_dict() if ema_model is not None else None,
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "step": int(step),
        "epoch": int(epoch),
        "meta": meta,
        "train_state": train_state,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)


def read_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load the checkpoint dict with ``weights_only=True`` and check its format version."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    version = checkpoint.get("format_version") if isinstance(checkpoint, dict) else None
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format version {version!r} in {path} (expected {FORMAT_VERSION})")
    return checkpoint


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu", use_ema: bool = True
) -> tuple[Family, ClassMap, dict[str, Any]]:
    """Rebuild the family through the registry and load its weights.

    Returns ``(family, class_map, checkpoint_dict)``. The model holds the EMA
    weights if present and ``use_ema`` is true, otherwise the raw training
    weights. It is in training mode.
    """
    checkpoint = read_checkpoint(path)
    class_map = ClassMap.from_dict(checkpoint["class_map"])
    family = build(checkpoint["family"], checkpoint["model_cfg"], class_map.num_classes)
    state = checkpoint["ema_state"] if use_ema and checkpoint["ema_state"] is not None else checkpoint["model_state"]
    family.model.load_state_dict(state)
    family.model.to(device)
    family.criterion.to(device)
    return family, class_map, checkpoint

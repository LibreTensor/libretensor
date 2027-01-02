"""D-FINE training augmentation: the two-phase pipeline of RT-DETRv2, built with this family's own options."""

from __future__ import annotations

from typing import Any

from libretensor.models.rtdetrv2.augment import Rtdetrv2TrainTransform
from libretensor.models.rtdetrv2.augment import validate_options as _validate

AUG_DEFAULTS: dict[str, Any] = {
    "final_epochs": 4,
    "photometric": True,
    "zoom_out": True,
    "zoom_out_max": 4.0,
    "iou_crop": True,
    "iou_crop_prob": 0.8,
    "flip_prob": 0.5,
}


def validate_options(cfg: dict[str, Any]) -> None:
    """Raise ``ValueError`` for an invalid augmentation option; missing ones take their default."""
    _validate({**AUG_DEFAULTS, **cfg})


def train_transform(data_cfg: Any, cfg: dict[str, Any]) -> Rtdetrv2TrainTransform:
    """The training pipeline; only the :data:`AUG_DEFAULTS` keys of ``cfg`` are read.

    - strong phase: photometric distortion -> zoom-out -> IoU crop -> flip -> letterbox;
    - final phase, the last ``final_epochs`` epochs: flip -> letterbox.
    """
    return Rtdetrv2TrainTransform(data_cfg, {key: cfg.get(key, default) for key, default in AUG_DEFAULTS.items()})

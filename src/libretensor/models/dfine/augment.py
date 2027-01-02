"""D-FINE training augmentation: the pipeline of RT-DETRv2 with a longer final phase by default."""

from __future__ import annotations

from typing import Any

from libretensor.models.rtdetrv2 import augment as rtdetr

AUG_DEFAULTS: dict[str, Any] = {**rtdetr.AUG_DEFAULTS, "final_epochs": 4}


def validate_options(cfg: dict[str, Any]) -> None:
    """Raise ``ValueError`` for an invalid augmentation option; missing ones take their default."""
    rtdetr.validate_options({**AUG_DEFAULTS, **cfg})


class DfineTrainTransform(rtdetr.Rtdetrv2TrainTransform):
    """Two-phase training pipeline; only the :data:`AUG_DEFAULTS` keys of ``cfg`` are read.

    - strong phase: photometric distortion -> zoom-out -> IoU crop -> flip -> letterbox;
    - final phase, the last ``final_epochs`` epochs: flip -> letterbox.
    """

    def __init__(self, data_cfg: Any, cfg: dict[str, Any]) -> None:
        super().__init__(data_cfg, {**AUG_DEFAULTS, **cfg})

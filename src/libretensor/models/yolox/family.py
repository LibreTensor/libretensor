"""Registry entry of the YOLOX family."""

from __future__ import annotations

from functools import partial
from typing import Any

from libretensor.models import validate
from libretensor.models.registry import Family, register
from libretensor.models.yolox.augment import AUG_DEFAULTS, YoloxTrainTransform, validate_options
from libretensor.models.yolox.loss import CRITERION_DEFAULTS, YoloxCriterion
from libretensor.models.yolox.network import NETWORK_DEFAULTS, YoloxNet
from libretensor.models.yolox.postprocess import yolox_postprocess


@register("yolox")
def build(model_cfg: dict[str, Any], num_classes: int) -> Family:
    """Build YOLOX from ``[model.params]``; the defaults give YOLOX-S."""
    defaults = {**NETWORK_DEFAULTS, **CRITERION_DEFAULTS, **AUG_DEFAULTS}
    validate.known_keys("yolox", model_cfg, defaults)
    cfg = {**defaults, **model_cfg}
    validate_options(cfg)  # fail now: the trainer builds the transform later
    return Family(
        model=YoloxNet(num_classes, cfg["depth_factor"], cfg["width_factor"]),
        criterion=YoloxCriterion(num_classes, cfg),
        postprocess=yolox_postprocess,
        train_transform=partial(YoloxTrainTransform, cfg=cfg),
    )

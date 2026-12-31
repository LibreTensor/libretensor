"""Registry entry of the RTMDet family."""

from __future__ import annotations

from functools import partial
from typing import Any

from libretensor.models import validate
from libretensor.models.registry import Family, register
from libretensor.models.rtmdet.augment import AUG_DEFAULTS, RtmdetTrainTransform, validate_options
from libretensor.models.rtmdet.loss import CRITERION_DEFAULTS, RtmdetCriterion
from libretensor.models.rtmdet.network import NETWORK_DEFAULTS, RtmdetNet
from libretensor.models.rtmdet.postprocess import rtmdet_postprocess


@register("rtmdet")
def build(model_cfg: dict[str, Any], num_classes: int) -> Family:
    """Build RTMDet from ``[model.params]``; the defaults give RTMDet-Tiny."""
    defaults = {**NETWORK_DEFAULTS, **CRITERION_DEFAULTS, **AUG_DEFAULTS}
    validate.known_keys("rtmdet", model_cfg, defaults)
    cfg = {**defaults, **model_cfg}
    validate_options(cfg)  # fail now: the trainer builds the transform later
    return Family(
        model=RtmdetNet(num_classes, cfg["depth_factor"], cfg["width_factor"]),
        criterion=RtmdetCriterion(num_classes, cfg),
        postprocess=rtmdet_postprocess,
        train_transform=partial(RtmdetTrainTransform, cfg=cfg),
    )

"""Registry entry of the RT-DETRv2 family."""

from __future__ import annotations

from functools import partial
from typing import Any

from libretensor.models import validate
from libretensor.models.registry import Family, register
from libretensor.models.rtdetrv2.augment import AUG_DEFAULTS, Rtdetrv2TrainTransform, validate_options
from libretensor.models.rtdetrv2.loss import CRITERION_DEFAULTS, Rtdetrv2Criterion
from libretensor.models.rtdetrv2.network import NETWORK_DEFAULTS, Rtdetrv2Net
from libretensor.models.rtdetrv2.postprocess import align_queries, rtdetrv2_postprocess

# The trainer has one learning rate for the whole model, so 1.0 is the only value accepted.
OPTIMISER_DEFAULTS: dict[str, Any] = {"backbone_lr_mult": 1.0}


@register("rtdetrv2")
def build(model_cfg: dict[str, Any], num_classes: int) -> Family:
    """Build RT-DETRv2 from ``[model.params]``; the defaults give RT-DETRv2-S."""
    defaults = {**NETWORK_DEFAULTS, **CRITERION_DEFAULTS, **OPTIMISER_DEFAULTS, **AUG_DEFAULTS}
    validate.known_keys("rtdetrv2", model_cfg, defaults)
    cfg = {**defaults, **model_cfg}
    if validate.positive("backbone_lr_mult", cfg["backbone_lr_mult"]) != 1:
        raise ValueError(
            f"backbone_lr_mult must be 1.0 (a separate backbone rate is not supported), got {cfg['backbone_lr_mult']!r}"
        )
    validate_options(cfg)  # fail now: the trainer builds the transform later
    aug_cfg = {key: cfg[key] for key in AUG_DEFAULTS}
    return Family(
        model=Rtdetrv2Net(num_classes, cfg),
        criterion=Rtdetrv2Criterion(num_classes, cfg),
        postprocess=rtdetrv2_postprocess,
        train_transform=partial(Rtdetrv2TrainTransform, cfg=aug_cfg),
        model_takes_targets=True,
        align_raw=align_queries,
    )

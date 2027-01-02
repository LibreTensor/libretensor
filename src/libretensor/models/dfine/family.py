"""Registry entry of the D-FINE family."""

from __future__ import annotations

from functools import partial
from typing import Any

from libretensor.models import validate
from libretensor.models.dfine.augment import AUG_DEFAULTS, DfineTrainTransform, validate_options
from libretensor.models.dfine.loss import CRITERION_DEFAULTS, DfineCriterion
from libretensor.models.dfine.network import NETWORK_DEFAULTS, DfineNet
from libretensor.models.dfine.postprocess import align_queries, dfine_postprocess
from libretensor.models.registry import Family, register

# The trainer has one learning rate for the whole model, so 1.0 is the only value accepted.
OPTIMISER_DEFAULTS: dict[str, Any] = {"backbone_lr_mult": 1.0}


@register("dfine")
def build(model_cfg: dict[str, Any], num_classes: int) -> Family:
    """Build D-FINE from ``[model.params]``; the defaults give D-FINE-S."""
    defaults = {**NETWORK_DEFAULTS, **CRITERION_DEFAULTS, **OPTIMISER_DEFAULTS, **AUG_DEFAULTS}
    validate.known_keys("dfine", model_cfg, defaults)
    cfg = {**defaults, **model_cfg}
    if validate.positive("backbone_lr_mult", cfg["backbone_lr_mult"]) != 1:
        raise ValueError(
            f"backbone_lr_mult must be 1.0 (a separate backbone rate is not supported), got {cfg['backbone_lr_mult']!r}"
        )
    validate_options(cfg)  # fail now: the trainer builds the transform later
    return Family(
        model=DfineNet(num_classes, cfg),
        criterion=DfineCriterion(num_classes, cfg),
        postprocess=dfine_postprocess,
        train_transform=partial(DfineTrainTransform, cfg=cfg),
        model_takes_targets=True,
        align_raw=align_queries,
    )

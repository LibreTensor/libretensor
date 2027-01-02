"""Registry entry of the DEIM family: D-FINE trained with denser targets and the matchability-aware loss."""

from __future__ import annotations

from functools import partial
from typing import Any

from libretensor.models import validate
from libretensor.models.deim.augment import AUG_DEFAULTS, DeimBatchMixup, DeimTrainTransform
from libretensor.models.dfine.family import resolve_params
from libretensor.models.dfine.loss import CLASS_LOSSES, MAL_GAMMA, DfineCriterion
from libretensor.models.dfine.network import DECODER_ACTIVATIONS, DfineNet
from libretensor.models.dfine.postprocess import align_queries, dfine_postprocess
from libretensor.models.registry import Family, register

BASES = ("dfine",)  # the detectors this training scheme is defined for here

# DEIM on D-FINE-S; every other key and its default is D-FINE's
DEIM_DEFAULTS: dict[str, Any] = {
    "base": "dfine",
    "decoder_activation": "silu",
    "class_loss": "mal",
    "mal_gamma": MAL_GAMMA,
    **AUG_DEFAULTS,
}


def _check_params(model_cfg: dict[str, Any], cfg: dict[str, Any]) -> None:
    """The keys of this family; ``cfg`` is ``model_cfg`` over all defaults."""
    validate.choice("base", cfg["base"], BASES)
    validate.choice("decoder_activation", cfg["decoder_activation"], tuple(DECODER_ACTIVATIONS))
    validate.choice("class_loss", cfg["class_loss"], CLASS_LOSSES)
    validate.positive("mal_gamma", cfg["mal_gamma"])
    if "mal_gamma" in model_cfg and cfg["class_loss"] != "mal":
        raise ValueError(f"mal_gamma must not be set with class_loss = {cfg['class_loss']!r}, which does not read it")
    validate.probability("mosaic_prob", cfg["mosaic_prob"])
    validate.probability("mixup_prob", cfg["mixup_prob"])
    first = validate.integer("aug_warmup_epochs", cfg["aug_warmup_epochs"], minimum=0)
    validate.integer("dense_stop_epoch", cfg["dense_stop_epoch"], minimum=first)


@register("deim")
def build(model_cfg: dict[str, Any], num_classes: int) -> Family:
    """Build DEIM from ``[model.params]``: the keys of D-FINE and those of :data:`DEIM_DEFAULTS`.

    The network, the criterion and the postprocessing are D-FINE's; SiLU on the decoder side and
    the matchability-aware loss are the defaults. The weights are not those of a D-FINE model:
    with SiLU the same state computes another function.

    Two pairs of keys must stay equal, which is not checked here: ``optim.flat_epochs`` and
    ``dense_stop_epoch``, ``optim.final_constant_epochs`` and ``final_epochs``.
    """
    cfg = resolve_params(model_cfg, "deim", DEIM_DEFAULTS)
    _check_params(model_cfg, cfg)
    return Family(
        model=DfineNet(num_classes, cfg, decoder_activation=cfg["decoder_activation"]),
        criterion=DfineCriterion(num_classes, cfg, class_loss=cfg["class_loss"], mal_gamma=cfg["mal_gamma"]),
        postprocess=dfine_postprocess,
        train_transform=partial(DeimTrainTransform, cfg=cfg),
        model_takes_targets=True,
        align_raw=align_queries,
        train_batch_transform=DeimBatchMixup(cfg),
    )

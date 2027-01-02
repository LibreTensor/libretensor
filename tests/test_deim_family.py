"""DEIM family builder, its relation to D-FINE, its use by the trainer and the shipped DEIM configs."""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from helpers import Interrupted, interrupt, make_target
from libretensor.config import Config, DataConfig, OptimConfig, config_from_dict, load_config
from libretensor.inference import Predictor
from libretensor.models.deim import augment as deim_augment
from libretensor.models.deim.augment import DENSE, DeimBatchMixup, DeimTrainTransform
from libretensor.models.deim.family import DEIM_DEFAULTS
from libretensor.models.dfine.augment import AUG_DEFAULTS as DFINE_AUG_DEFAULTS
from libretensor.models.dfine.loss import CRITERION_DEFAULTS, DfineCriterion
from libretensor.models.dfine.network import NETWORK_DEFAULTS, DfineNet
from libretensor.models.dfine.postprocess import align_queries, dfine_postprocess
from libretensor.models.registry import build
from libretensor.training import trainer
from libretensor.training.checkpoint import load_checkpoint, read_checkpoint
from libretensor.training.trainer import lr_at_step, train

pytestmark = pytest.mark.usefixtures("one_thread")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
SMOKE = "deim_smoke_overfit.toml"
OWN_DEFAULTS = {
    "base": "dfine", "decoder_activation": "silu", "class_loss": "mal", "mal_gamma": 1.5, "mosaic_prob": 0.5,
    "mixup_prob": 0.5, "aug_warmup_epochs": 4, "dense_stop_epoch": 64,
}
DFINE_DEFAULTS = {**NETWORK_DEFAULTS, **CRITERION_DEFAULTS, "backbone_lr_mult": 1.0, **DFINE_AUG_DEFAULTS}
DEFAULTS = {**DFINE_DEFAULTS, **OWN_DEFAULTS}
TINY = {
    "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4, "gelan_dim": 16,
    "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8, "num_queries": 10, "dn_queries": 12,
}
AS_DFINE = {"decoder_activation": "relu", "class_loss": "vfl", "mosaic_prob": 0.0, "mixup_prob": 0.0,
            "aug_warmup_epochs": 0, "dense_stop_epoch": 0}
# Per shipped config: batch size, learning rate, weight decay, epochs, dense_stop_epoch, final_epochs, evaluation
# interval; then the parameters with one class and with 80 classes, those of the D-FINE model of the size.
SHIPPED = {
    "n": (64, 4e-4, 1e-4, 152, 78, 4, 4, 3_731_817, 3_782_693),
    "s": (32, 4e-4, 1e-4, 124, 64, 4, 4, 10_220_441, 10_321_877),
    "m": (16, 2e-4, 1e-4, 94, 49, 4, 2, 19_468_325, 19_590_064),
    "l": (16, 2.5e-4, 1.25e-4, 52, 29, 2, 2, 31_127_503, 31_289_848),
    "x": (8, 1.25e-4, 1.25e-4, 52, 29, 2, 2, 62_553_135, 62_715_480),
}


def _dfine_params(size: str) -> dict:
    """``[model.params]`` of the shipped D-FINE config of the size."""
    return load_config(CONFIG_DIR / f"dfine_{size}_coco.toml").model.params


# The places of the decoder-side activation, with the number of activations of the default model.
ACTIVATION_PLACES = {
    "decoder.layers.#.ffn.#": 3, "decoder.quality_heads.#.#": 3, "decoder.pos_mlp.#": 1, "selection.box_head.#": 2,
    "decoder.box_head.#": 2, "decoder.dist_heads.#.#": 6,
}


def _build(params, num_classes=3):
    return build("deim", params, num_classes)


def _state_shapes(params, activation=None, num_classes=80):
    with torch.device("meta"):
        net = DfineNet(num_classes, params) if activation is None else DfineNet(num_classes, params, activation)
    return {name: tuple(value.shape) for name, value in net.state_dict().items()}, sum(
        p.numel() for p in net.parameters())


def _activations(model, kind) -> collections.Counter:
    names = [name for name, module in model.named_modules() if type(module) is kind]
    return collections.Counter(re.sub(r"\.\d+", ".#", name) for name in names)


# --- builder ------------------------------------------------------------------------------------


def test_default_of_every_key():
    assert DEIM_DEFAULTS == OWN_DEFAULTS and len(DEFAULTS) == 37 + 8
    assert not set(OWN_DEFAULTS) & set(DFINE_DEFAULTS)
    assert deim_augment.AUG_DEFAULTS == {k: OWN_DEFAULTS[k] for k in (
        "mosaic_prob", "mixup_prob", "aug_warmup_epochs", "dense_stop_epoch")}
    assert (deim_augment.TILE_SIDE, deim_augment.MOSAIC_FILL, deim_augment.MAX_ANGLE, deim_augment.MAX_SHIFT) == (
        320, 0, 10.0, 0.1)
    assert (deim_augment.SCALE_RANGE, deim_augment.MIXUP_RATIO, deim_augment.MIXUP_DECIMALS) == (
        (0.5, 1.5), (0.45, 0.55), 6)


def test_builder_accepts_all_keys_and_rejects_unknown_ones():
    family = _build(DEFAULTS, 80)
    assert type(family.model) is DfineNet and type(family.criterion) is DfineCriterion
    assert family.postprocess is dfine_postprocess and family.align_raw is align_queries
    assert family.model_takes_targets is True
    assert (family.criterion.class_loss, family.criterion.mal_gamma) == ("mal", 1.5)
    assert type(family.train_batch_transform) is DeimBatchMixup and family.train_batch_transform.mixup_prob == 0.5
    train_transform = family.train_transform(DataConfig())
    assert type(train_transform) is DeimTrainTransform and train_transform.mosaic_prob == 0.5
    assert sum(p.numel() for p in family.model.parameters()) == 10_321_877
    assert sum(p.numel() for p in _build({}, 1).model.parameters()) == 10_220_441
    with pytest.raises(ValueError, match=r"deim.*mosiac_prob.*known: .*aug_warmup_epochs.*hidden_dim.*mosaic_prob"):
        _build({"mosiac_prob": 0.5})
    for key in ("mosaic_scale", "mixup_ratio", "aug_warmup_mode", "loss_vfl", "loss_mal"):
        with pytest.raises(ValueError, match=key):
            _build({key: 1})
    # The keys of this family are not keys of D-FINE.
    for key, value in OWN_DEFAULTS.items():
        with pytest.raises(ValueError, match=f"dfine.*{key}"):
            build("dfine", {key: value}, 3)


def test_builder_passes_on_its_own_keys():
    params = {**TINY, "decoder_activation": "relu", "class_loss": "mal", "mal_gamma": 2.0, "mosaic_prob": 0.25,
              "mixup_prob": 0.75, "aug_warmup_epochs": 1, "dense_stop_epoch": 3, "final_epochs": 2,
              "photometric": False, "flip_prob": 0.125, "loss_class": 3.0, "fdr_bins": 6}
    family = _build(params)
    assert (family.criterion.class_loss, family.criterion.mal_gamma, family.criterion.loss_class) == ("mal", 2.0, 3.0)
    assert family.criterion.bins == 6 and family.model.num_queries == 10
    assert not _activations(family.model, nn.SiLU).keys() & ACTIVATION_PLACES.keys()
    train_transform = family.train_transform(DataConfig(input_size=(64, 96)))
    assert train_transform.mosaic_prob == 0.25 and train_transform.ordinary.input_size == (64, 96)
    assert (train_transform.ordinary.final_epochs, train_transform.ordinary.photometric) == (2, False)
    assert train_transform.tail._flip.p == train_transform.plain._flip.p == 0.125
    batch_transform = family.train_batch_transform
    assert batch_transform.mixup_prob == 0.75
    for schedule in (train_transform.schedule, batch_transform.schedule):
        assert (schedule.warmup_epochs, schedule.dense_stop_epoch, schedule.final_epochs) == (1, 3, 2)
    assert _build({**TINY, "class_loss": "vfl"}).criterion.class_loss == "vfl"


@pytest.mark.parametrize("params", [
    {"base": "rtdetrv2"}, {"base": "DFINE"}, {"base": 1}, {"decoder_activation": "gelu"},
    {"decoder_activation": "SiLU"},
    {"decoder_activation": True}, {"class_loss": "focal"}, {"class_loss": "MAL"}, {"class_loss": 0},
    {"mal_gamma": 0}, {"mal_gamma": -1.5}, {"mal_gamma": "1.5"}, {"mal_gamma": True},
    {"mosaic_prob": 1.5}, {"mosaic_prob": -0.1}, {"mosaic_prob": "0.5"}, {"mosaic_prob": True},
    {"mixup_prob": 2}, {"mixup_prob": -0.5}, {"mixup_prob": None}, {"mixup_prob": False},
    {"aug_warmup_epochs": -1}, {"aug_warmup_epochs": 1.5}, {"aug_warmup_epochs": "4"}, {"aug_warmup_epochs": True},
    {"dense_stop_epoch": 3}, {"dense_stop_epoch": 64.0}, {"dense_stop_epoch": -1}, {"dense_stop_epoch": True},
    {"final_epochs": -1}, {"num_queries": 0}, {"backbone_lr_mult": 0.1}, {"flip_prob": 2}, {"fdr_bins": 33},
    {"loss_class": 0},
], ids=str)
def test_builder_rejects_invalid_values(params):
    """Its own keys and those of D-FINE, also the options of the transform, which is constructed only later."""
    with pytest.raises(ValueError, match=f"^{next(iter(params))} must be"):
        _build(params)


def test_keys_that_depend_on_each_other():
    with pytest.raises(ValueError, match="^dense_stop_epoch must be"):
        _build({**TINY, "aug_warmup_epochs": 70})  # the default end of the dense phase is epoch 64
    _build({**TINY, "aug_warmup_epochs": 70, "dense_stop_epoch": 70})  # no dense phase
    _build({**TINY, "aug_warmup_epochs": 0, "dense_stop_epoch": 0})
    with pytest.raises(ValueError, match="^mal_gamma must not be set with class_loss = 'vfl'"):
        _build({**TINY, "class_loss": "vfl", "mal_gamma": 1.5})
    _build({**TINY, "class_loss": "mal", "mal_gamma": 1.5})


# --- relation to D-FINE ---------------------------------------------------------------------------


def test_activation_sits_in_six_kinds_of_module_and_nowhere_else():
    ours, theirs = _build({}).model, build("dfine", {}, 3).model
    plain = _build({"decoder_activation": "relu"}).model
    changed = collections.Counter(ACTIVATION_PLACES)
    assert sum(changed.values()) == 17
    assert _activations(ours, nn.SiLU) - _activations(theirs, nn.SiLU) == changed
    assert _activations(theirs, nn.ReLU) - _activations(ours, nn.ReLU) == changed
    assert not _activations(ours, nn.SiLU).keys() & {name for name in _activations(theirs, nn.ReLU)} - changed.keys()
    for kind in (nn.ReLU, nn.SiLU, nn.GELU):
        assert _activations(plain, kind) == _activations(theirs, kind)
    # Every other module is of the same class at the same place.
    kinds = [{name: type(module) for name, module in model.named_modules()} for model in (ours, theirs, plain)]
    assert kinds[2] == kinds[1] and kinds[0].keys() == kinds[1].keys()
    different = {re.sub(r"\.\d+", ".#", name) for name in kinds[0] if kinds[0][name] is not kinds[1][name]}
    assert different == set(ACTIVATION_PLACES)


@pytest.mark.parametrize("size", list(SHIPPED))
def test_state_is_that_of_dfine_at_every_size(size):
    """Names, shapes and order; the totals are those of the D-FINE models."""
    params = _dfine_params(size)
    theirs, total = _state_shapes(params)
    assert total == SHIPPED[size][-1]
    for activation in ("silu", "relu"):
        ours, ours_total = _state_shapes(params, activation)
        assert list(ours.items()) == list(theirs.items()) and ours_total == total
    cfg = load_config(CONFIG_DIR / f"deim_{size}_coco.toml")
    with torch.device("meta"):
        model = _build(cfg.model.params, 80).model
    assert {name: tuple(value.shape) for name, value in model.state_dict().items()} == theirs
    assert sum(p.numel() for p in model.parameters()) == total
    assert _state_shapes(params, "silu", 1)[1] == SHIPPED[size][-2]


def test_same_seed_gives_the_initial_weights_of_dfine():
    """Building draws the same random numbers, with either activation and for both transform objects."""
    torch.manual_seed(3)
    theirs = build("dfine", TINY, 3)
    after = torch.get_rng_state()
    for activation in ("silu", "relu"):
        torch.manual_seed(3)
        ours = _build({**TINY, "decoder_activation": activation})
        assert torch.equal(torch.get_rng_state(), after)
        ours.train_transform(DataConfig(input_size=(64, 64)))
        assert torch.equal(torch.get_rng_state(), after)
        state, expected = ours.model.state_dict(), theirs.model.state_dict()
        assert list(state) == list(expected) and all(torch.equal(value, expected[key]) for key, value in state.items())


def _noisy(family):
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in family.model.named_parameters():
            if parameter.requires_grad and name != "label_table.weight":
                parameter.add_(0.05 * torch.randn(parameter.shape, generator=gen))
    return family


def _targets():
    return [make_target([[4, 6, 40, 50], [30, 10, 60, 40]], [0, 2]), make_target([[10, 10, 50, 30]], [1])]


def test_state_loads_both_ways_and_silu_computes_another_function():
    torch.manual_seed(0)
    theirs = _noisy(build("dfine", TINY, 3))
    silu, relu = _build(TINY), _build({**TINY, "decoder_activation": "relu", "class_loss": "vfl"})
    for family in (silu, relu):
        family.model.load_state_dict(theirs.model.state_dict(), strict=True)
    theirs.model.load_state_dict(silu.model.state_dict(), strict=True)
    images = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        expected = theirs.model.eval()(images)
        same, other = relu.model.eval()(images), silu.model.eval()(images)
    assert all(torch.equal(same[key], expected[key]) for key in ("logits", "boxes"))  # bit for bit
    assert (other["logits"] - expected["logits"]).abs().max() > 1e-3
    assert (other["boxes"] - expected["boxes"]).abs().max() > 1e-4


def test_with_relu_and_the_varifocal_loss_the_family_is_dfine():
    """Training output, every loss component and every gradient, bit for bit from the same seed."""
    results = []
    for name, params in (("dfine", TINY), ("deim", {**TINY, **AS_DFINE})):
        torch.manual_seed(0)
        family = _noisy(build(name, params, 3))
        images = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(2))
        torch.manual_seed(5)  # the denoising draws
        raw = family.model.train()(images, _targets())
        losses = family.criterion(raw, _targets())
        losses["loss"].backward()
        gradients = {name: p.grad for name, p in family.model.named_parameters() if p.grad is not None}
        results.append((raw["train"], losses, gradients))
    (raw_a, loss_a, grad_a), (raw_b, loss_b, grad_b) = results
    assert raw_a.keys() == raw_b.keys() and all(torch.equal(raw_a[key], raw_b[key]) for key in raw_a)
    assert list(loss_a) == list(loss_b) and all(torch.equal(loss_a[key], loss_b[key]) for key in loss_a)
    assert grad_a.keys() == grad_b.keys() and all(torch.equal(grad_a[key], grad_b[key]) for key in grad_a)


def test_forward_backward_and_an_optimiser_step():
    torch.manual_seed(0)
    family = _build(TINY)
    model, criterion = family.model.train(), family.criterion
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images = torch.randn(2, 3, 64, 64)
    mixed, targets = deim_augment.mixup(images, _targets(), 0.5)
    assert [len(t["labels"]) for t in targets] == [3, 3]
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    raw = model(mixed, targets)
    losses = criterion(raw, targets)
    assert "loss_mal" in losses and "loss_vfl" not in losses and losses["loss"].isfinite() and losses["num_nan"] == 0
    parts = ("loss_mal", "loss_l1", "loss_giou", "loss_fgl", "loss_aux", "loss_pre", "loss_enc", "loss_ddf", "loss_dn")
    assert losses["loss"].item() == pytest.approx(sum(losses[k].item() for k in parts), rel=1e-5)
    assert losses["num_gt"] == 6 and raw["train"]["dec_logits"].shape[2] > 10  # denoising slots of the mixed targets
    losses["loss"].backward()
    without = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert without == []
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    moved = [name for name, p in model.named_parameters() if not torch.equal(p, before[name])]
    assert len(moved) > 0.9 * len(before)
    # Without objects every entry is a negative.
    empty = [make_target(), make_target()]
    losses = criterion(model(images, empty), empty)
    assert losses["loss"].isfinite() and losses["num_gt"] == 0 and losses["loss_mal"] > 0
    model.eval()
    with torch.no_grad():
        out = family.postprocess(model(images), 0.0, 0.5, 5)
    assert len(out) == 2 and all(len(o["scores"]) <= 5 for o in out)


# --- shipped configs ----------------------------------------------------------------------------


def _header(path: Path) -> str:
    return " ".join(line.lstrip("# ") for line in path.read_text().split("[data]")[0].splitlines())


@pytest.mark.parametrize("size", list(SHIPPED))
def test_reference_configs(size):
    path = CONFIG_DIR / f"deim_{size}_coco.toml"
    batch_size, lr, weight_decay, epochs, dense_stop, final_epochs, eval_interval, _, _ = SHIPPED[size]
    cfg = load_config(path)
    header = _header(path)
    title = f"DEIM (arXiv 2412.04234) on D-FINE (arXiv 2410.13842), size {size.upper()}, on full COCO."
    assert header.startswith(title)
    assert "Not trained yet: no accuracy is claimed" in header
    assert "Deviations from the DEIM paper:" in header and "no pretrained backbone" in header
    assert f"{batch_size} used about" in header and "GB" in header  # the measured memory
    assert ("Batch size 16 did not fit" in header) == (size == "x")
    assert ("gives a result for this size but no settings" in header) == (size == "n")
    assert ("half the" in header) == (size in "ml") and ("a quarter of" in header) == (size == "x")
    for word in ("multi-scale", "quadratic", "per-image", "2000"):
        assert word not in header
    # The model is the D-FINE model of the size, with the keys of this family at their defaults.
    dfine = load_config(CONFIG_DIR / f"dfine_{size}_coco.toml")
    assert cfg.model.family == "deim"
    assert cfg.model.params == {**dfine.model.params, **OWN_DEFAULTS, "dense_stop_epoch": dense_stop}
    assert cfg.model.params.keys() == DEFAULTS.keys()  # every key is written
    assert cfg.model.params["final_epochs"] == final_epochs and cfg.model.params["aug_warmup_epochs"] == 4
    assert dataclasses.replace(cfg.data) == dfine.data and cfg.eval == dfine.eval
    assert (cfg.eval.score_thr, cfg.eval.max_det) == (0.001, 300) and cfg.data.input_size == (640, 640)
    assert batch_size == dfine.optim.batch_size // (2 if size == "x" else 1)
    base_rate = 2e-4 if size == "n" else 4e-4 if size in "sm" else 5e-4
    assert lr == pytest.approx(base_rate * batch_size / 32, rel=1e-12)
    schedule = {"schedule": "constant"} if size == "n" else {
        "schedule": "cosine", "flat_epochs": dense_stop, "min_lr_ratio": 0.5, "final_constant_epochs": final_epochs}
    assert cfg.optim == OptimConfig(
        optimizer="adamw", lr=lr, batch_size=batch_size, momentum=0.9, weight_decay=weight_decay, warmup_steps=2000,
        warmup_shape="quadratic", epochs=epochs, grad_clip=0.1, ema=True, ema_decay=0.9999, amp=False, **schedule,
    )
    written = path.read_text().split("[optim]")[1]
    assert ("flat_epochs" in written) == (size != "n") == ("final_constant_epochs" in written)
    assert cfg.runtime.eval_interval == eval_interval and cfg.runtime.output_dir == f"runs/deim_{size}_coco"
    assert epochs % eval_interval == 0 and (epochs - final_epochs) % eval_interval == 0


@pytest.mark.parametrize("name", [*(f"deim_{size}_coco.toml" for size in SHIPPED), SMOKE])
def test_paired_keys_of_the_shipped_configs(name):
    """The cosine starts where the dense phase ends, and the rate is at its minimum in the final epochs."""
    cfg = load_config(CONFIG_DIR / name)
    text = (CONFIG_DIR / name).read_text()
    assert "optim.flat_epochs = dense_stop_epoch" in _header(CONFIG_DIR / name)
    assert "optim.final_constant_epochs = final_epochs" in _header(CONFIG_DIR / name)
    if cfg.optim.schedule == "cosine":
        assert cfg.optim.flat_epochs == cfg.model.params["dense_stop_epoch"]
        assert cfg.optim.final_constant_epochs == cfg.model.params["final_epochs"]
        assert "# must equal dense_stop_epoch" in text and "# must equal final_epochs" in text
    else:
        assert (cfg.optim.flat_epochs, cfg.optim.final_constant_epochs) == (0, 0)
    assert cfg.model.params["dense_stop_epoch"] <= cfg.optim.epochs - cfg.model.params["final_epochs"]


def test_only_these_configs_are_shipped():
    names = sorted(p.name for p in CONFIG_DIR.glob("deim*.toml"))
    assert names == sorted([*(f"deim_{size}_coco.toml" for size in SHIPPED), SMOKE])
    for name in names:
        text = (CONFIG_DIR / name).read_text()
        assert all(len(line) <= 120 for line in text.splitlines()) and text.endswith("\n")


def test_smoke_config():
    cfg = load_config(CONFIG_DIR / SMOKE)
    dfine = load_config(CONFIG_DIR / "dfine_smoke_overfit.toml")
    header = _header(CONFIG_DIR / SMOKE)
    assert "says nothing about generalisation" in header and "AP 0.510" in header
    assert cfg.model.family == "deim"
    with torch.device("meta"):
        counts = [sum(p.numel() for p in _build(cfg.model.params, classes).model.parameters()) for classes in (80, 1)]
    assert counts == [4_204_885, 4_154_009]
    assert {**DEFAULTS, **cfg.model.params} == {
        **DFINE_DEFAULTS, **dfine.model.params, **OWN_DEFAULTS, "dense_stop_epoch": 154, "final_epochs": 2}
    assert (cfg.model.params["photometric"], cfg.model.params["zoom_out"], cfg.model.params["iou_crop"]) == (
        False, False, False)
    assert cfg.optim == OptimConfig(
        optimizer="adamw", lr=2e-4, batch_size=16, momentum=0.9, weight_decay=1e-4, warmup_steps=80,
        warmup_shape="quadratic", schedule="cosine", flat_epochs=154, min_lr_ratio=0.5, final_constant_epochs=2,
        epochs=300, grad_clip=0.1, ema=True, ema_decay=0.9999, amp=False,
    )
    assert cfg.data == dfine.data and cfg.eval == dfine.eval and (cfg.eval.score_thr, cfg.eval.max_det) == (0.001, 100)
    assert cfg.data.input_size == (320, 320) and (CONFIG_DIR.parent / cfg.data.train_subset).is_file()


# --- learning rate of the shipped configs ---------------------------------------------------------


def _rate(cfg: Config, step: int, images: int = 118_287) -> float:
    """The rate of a step as the trainer computes it, on COCO train2017."""
    optim = cfg.optim
    steps_per_epoch = images // optim.batch_size
    return lr_at_step(
        step, optim.lr, steps_per_epoch * optim.epochs, optim.warmup_steps, optim.min_lr_ratio, optim.schedule,
        optim.final_constant_epochs * steps_per_epoch, optim.flat_epochs * steps_per_epoch, optim.warmup_shape,
    )


@pytest.mark.parametrize("size, steps_per_epoch, cosine_start, cosine_end, total", [
    ("n", 1848, None, None, 280_896), ("s", 3696, 236_544, 443_520, 458_304), ("m", 7392, 362_208, 665_280, 694_848),
    ("l", 7392, 214_368, 369_600, 384_384), ("x", 14785, 428_765, 739_250, 768_820),
])
def test_steps_of_the_reference_configs_golden(size, steps_per_epoch, cosine_start, cosine_end, total):
    cfg = load_config(CONFIG_DIR / f"deim_{size}_coco.toml")
    optim = cfg.optim
    assert 118_287 // optim.batch_size == steps_per_epoch and steps_per_epoch * optim.epochs == total
    assert optim.warmup_steps == 2000
    peak = optim.lr
    assert _rate(cfg, 1999) == peak and _rate(cfg, 999) == pytest.approx(peak / 4, rel=1e-9)
    if size == "n":
        assert all(_rate(cfg, step) == peak for step in (2000, 100_000, total - 1))
        return
    assert optim.flat_epochs * steps_per_epoch == cosine_start
    assert (optim.epochs - optim.final_constant_epochs) * steps_per_epoch == cosine_end
    assert all(_rate(cfg, step) == peak for step in (2000, cosine_start - 1, cosine_start))
    assert _rate(cfg, cosine_start + 1) < peak
    half = (cosine_end - cosine_start) // 2  # the middle lies between two steps when their number is odd
    middle = (_rate(cfg, cosine_start + half) + _rate(cfg, cosine_end - half)) / 2
    assert middle == pytest.approx(0.75 * peak, rel=1e-9)
    assert _rate(cfg, cosine_end - 1) == pytest.approx(peak / 2, rel=1e-9) and _rate(cfg, cosine_end - 1) > peak / 2
    assert all(_rate(cfg, step) == peak / 2 for step in (cosine_end, cosine_end + 1, total - 1))


def test_learning_rate_of_size_s_golden():
    cfg = load_config(CONFIG_DIR / "deim_s_coco.toml")
    expected = {
        0: 1.0e-10, 1: 4.0e-10, 499: 2.5e-5, 999: 1.0e-4, 1999: 4.0e-4, 2000: 4.0e-4, 236_543: 4.0e-4, 236_544: 4.0e-4,
        340_032: 3.0e-4, 443_519: 2.0e-4, 443_520: 2.0e-4, 450_000: 2.0e-4, 458_303: 2.0e-4,
    }
    for step, value in expected.items():
        assert _rate(cfg, step) == pytest.approx(value, rel=1e-9), step
    rounded = {288_288: 3.707107e-4, 391_776: 2.292893e-4}  # at a quarter and three quarters of the cosine
    for step, value in rounded.items():
        assert _rate(cfg, step) == pytest.approx(value, rel=5e-7), step
    assert _rate(cfg, 288_288) == pytest.approx(3e-4 + 1e-4 * math.cos(math.pi / 4), rel=1e-9)
    assert _rate(cfg, 391_776) == pytest.approx(3e-4 - 1e-4 * math.cos(math.pi / 4), rel=1e-9)
    # A linear warm-up would be at a quarter and a half of the peak where this one is at a sixteenth and a quarter.
    linear = dataclasses.replace(cfg, optim=dataclasses.replace(cfg.optim, warmup_shape="linear"))
    assert (_rate(linear, 499), _rate(linear, 999)) == pytest.approx((1.0e-4, 2.0e-4), rel=1e-9)
    assert all(_rate(linear, step) == _rate(cfg, step) for step in range(1999, 458_304, 997))
    assert 2000 / 3696 == pytest.approx(0.541, abs=1e-3)


def test_learning_rate_of_size_m_golden():
    cfg = load_config(CONFIG_DIR / "deim_m_coco.toml")
    expected = {999: 5.0e-5, 1999: 2.0e-4, 200_000: 2.0e-4, 362_208: 2.0e-4, 513_744: 1.5e-4, 665_280: 1.0e-4,
                694_847: 1.0e-4}
    for step, value in expected.items():
        assert _rate(cfg, step) == pytest.approx(value, rel=1e-9), step
    assert _rate(cfg, 437_976) == pytest.approx(1.853553e-4, rel=5e-7)
    assert _rate(cfg, 437_976) == pytest.approx(1.5e-4 + 0.5e-4 * math.cos(math.pi / 4), rel=1e-9)


# --- trainer, evaluation, prediction ------------------------------------------------------------


def _run_config(coco_dirs, size=(64, 64), params=(), optim=(), workers=0, **runtime) -> Config:
    phases = {"aug_warmup_epochs": 1, "dense_stop_epoch": 3, "final_epochs": 1}
    return config_from_dict({
        "data": {"input_size": list(size), "workers": workers,
                 **{k: str(coco_dirs[k]) for k in ("train_ann", "train_images", "val_ann", "val_images")}},
        "model": {"family": "deim", "params": {**TINY, **phases, **dict(params)}},
        "optim": {"optimizer": "adamw", "lr": 1e-3, "epochs": 5, "batch_size": 2, "warmup_steps": 4,
                  "warmup_shape": "quadratic", "schedule": "cosine", "flat_epochs": 3, "min_lr_ratio": 0.5,
                  "final_constant_epochs": 1, "grad_clip": 0.1, "ema": True, **dict(optim)},
        "eval": {"score_thr": 0.001, "max_det": 300},
        "runtime": {"device": "cpu", "log_interval": 1, "eval_interval": 5,
                    "output_dir": str(coco_dirs["root"] / "run"), **runtime},
    })


def test_training_through_all_phases_evaluation_prediction_and_checkpoint(coco_dirs, monkeypatch):
    """All augmentations on, a non-square input; the model gets the targets that the batch transform returns."""
    model_calls, batches, phases, mosaics = [], [], [], []
    forward, mix, on_epoch_start = DfineNet.forward, DeimBatchMixup.__call__, DeimTrainTransform.on_epoch_start
    make_mosaic = DeimTrainTransform.mosaic

    def record_forward(self, images, targets=None):
        if self.training and targets is not None:
            model_calls.append([len(t["labels"]) for t in targets])
        return forward(self, images, targets)

    def record_mix(self, images, targets):
        out = mix(self, images, targets)
        batches.append((self.phase, out[0] is not images, [len(t["labels"]) for t in out[1]]))
        return out

    def record_phase(self, epoch, total_epochs):
        on_epoch_start(self, epoch, total_epochs)
        phases.append((self.phase, self.ordinary.strong, self.dataset is not None))

    def record_mosaic(self, image, target, *args):
        mosaics.append(self.phase)
        return make_mosaic(self, image, target, *args)

    monkeypatch.setattr(DfineNet, "forward", record_forward)
    monkeypatch.setattr(DeimBatchMixup, "__call__", record_mix)
    monkeypatch.setattr(DeimTrainTransform, "on_epoch_start", record_phase)
    monkeypatch.setattr(DeimTrainTransform, "mosaic", record_mosaic)
    cfg = _run_config(coco_dirs, size=(64, 96))
    summary = train(cfg)
    monkeypatch.undo()
    assert summary["steps"] == 15 and math.isfinite(summary["final_loss"]) and summary["metrics"] is not None
    assert phases == [("warmup", True, True), ("dense", True, True), ("dense", True, True), ("ordinary", True, True),
                      ("closed", False, True)]
    # The batch transform runs once per training step, after the loader and before the model.
    assert [phase for phase, _, _ in batches] == ["warmup"] * 3 + ["dense"] * 6 + ["ordinary"] * 3 + ["closed"] * 3
    assert model_calls[0] == [1] and model_calls[1:] == [counts for _, _, counts in batches]
    mixed = [changed for _, changed, _ in batches]
    assert not any(mixed[:3]) and not any(mixed[9:]) and 0 < sum(mixed[3:9]) < 6
    assert mosaics and set(mosaics) == {DENSE} and 0 < len(mosaics) < 12

    run = coco_dirs["root"] / "run"
    records = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    steps = [r for r in records if "loss" in r]
    parts = ("loss_mal", "loss_l1", "loss_giou", "loss_fgl", "loss_aux", "loss_pre", "loss_enc", "loss_ddf", "loss_dn")
    assert len(steps) == 15 and all("loss_vfl" not in r for r in steps)
    for r in steps:
        assert r["loss"] == pytest.approx(sum(r[k] for k in parts), rel=1e-5) and r["num_nan"] == 0
    assert [r["num_gt"] for r in steps] == [sum(counts) for _, _, counts in batches]
    rates = [r["lr"] for r in steps]
    assert rates[:4] == pytest.approx([1e-3 / 16, 1e-3 / 4, 9e-3 / 16, 1e-3], rel=1e-6)  # quadratic warm-up
    assert rates[4:10] == [1e-3] * 6 and rates[10] < rates[9] and rates[12:] == pytest.approx([5e-4] * 3, rel=1e-9)

    checkpoint = read_checkpoint(run / "last.pt")
    assert checkpoint["family"] == "deim" and checkpoint["model_cfg"] == cfg.model.params
    assert checkpoint["meta"]["config"]["optim"]["warmup_shape"] == "quadratic"
    family, class_map, _ = load_checkpoint(run / "last.pt")
    assert type(family.model) is DfineNet and type(family.train_batch_transform) is DeimBatchMixup
    assert type(family.model.decoder.pos_mlp[1]) is nn.SiLU and class_map.num_classes == 3
    state = family.model.state_dict()
    assert all(torch.equal(value, checkpoint["ema_state"][key]) for key, value in state.items())
    images = sorted(coco_dirs["val_images"].glob("*.png"))
    results = Predictor(run / "last.pt").predict(images, score_thr=0.0, max_det=7)
    assert len(results) == 6 and any(result["detections"] for result in results)
    for result in results:
        assert len(result["detections"]) <= 7
        for d in result["detections"]:
            x1, y1, x2, y2 = d["box"]
            assert 0 <= x1 < x2 <= result["width"] and 0 <= y1 < y2 <= result["height"]


def _states(root, *names):
    return [read_checkpoint(root / name / "last.pt") for name in names]


def _assert_same_weights(a, b):
    for part in ("model_state", "ema_state"):
        assert a[part].keys() == b[part].keys()
        assert all(torch.equal(value, b[part][key]) for key, value in a[part].items()), part


def test_reduction_to_dfine_through_the_trainer(coco_dirs):
    """With ReLU, the varifocal loss and no mosaic, mixup or warm-up phase, a run equals that of D-FINE bit for bit."""
    root = coco_dirs["root"]
    optim = {"epochs": 3, "warmup_steps": 2, "warmup_shape": "linear", "schedule": "constant", "flat_epochs": 0,
             "final_constant_epochs": 0}
    ours = _run_config(coco_dirs, params=AS_DFINE, optim=optim, eval_interval=3, output_dir=str(root / "deim"))
    params = {key: value for key, value in ours.model.params.items() if key not in OWN_DEFAULTS}
    theirs = dataclasses.replace(ours, model=dataclasses.replace(ours.model, family="dfine", params=params),
                                 runtime=dataclasses.replace(ours.runtime, output_dir=str(root / "dfine")))
    summaries = [train(cfg) for cfg in (ours, theirs)]
    assert all(summaries[0][key] == summaries[1][key] for key in ("steps", "final_loss", "metrics"))
    a, b = _states(root, "deim", "dfine")
    _assert_same_weights(a, b)
    logs = [
        [json.loads(line) for line in (root / name / "log.jsonl").read_text().splitlines()]
        for name in ("deim", "dfine")
    ]
    assert [r.get("loss") for r in logs[0]] == [r.get("loss") for r in logs[1]]
    assert [r.get("loss_vfl") for r in logs[0]] == [r.get("loss_vfl") for r in logs[1]]
    assert (a["family"], b["family"]) == ("deim", "dfine")


def test_run_interrupted_in_the_dense_phase_resumes_to_the_same_weights(coco_dirs, monkeypatch, at_step=5):
    """Loader workers draw the mosaics, the main process draws the mixup; both continue as if never stopped."""
    root = coco_dirs["root"]
    kwargs = {"workers": 2, "eval_interval": 1, "params": {"mosaic_prob": 0.7, "mixup_prob": 0.7}}
    reference = train(_run_config(coco_dirs, output_dir=str(root / "reference"), **kwargs))
    cfg = _run_config(coco_dirs, output_dir=str(root / "resumed"), **kwargs)
    with monkeypatch.context() as patch:
        interrupt(patch, at_step=at_step)
        with pytest.raises(Interrupted):
            train(cfg)
    summary = train(cfg, resume=True)
    assert summary["start_epoch"] == at_step // 3 and at_step // 3 in (1, 2)  # it continues with a dense epoch
    for key in ("steps", "final_loss", "metrics", "best_ap"):
        assert summary[key] == reference[key], key
    a, b = _states(root, "resumed", "reference")
    assert a["step"] == b["step"] == 15
    _assert_same_weights(a, b)


def test_training_is_reproducible_and_depends_on_the_dense_phase(coco_dirs):
    root = coco_dirs["root"]
    runs = {"a": {}, "b": {}, "no_mixup": {"mixup_prob": 0.0}, "no_mosaic": {"mosaic_prob": 0.0}}
    for name, params in runs.items():
        train(_run_config(coco_dirs, params=params, eval_interval=0, output_dir=str(root / name)))
    a, b, no_mixup, no_mosaic = (state["model_state"] for state in _states(root, *runs))
    assert all(torch.equal(value, b[key]) for key, value in a.items())
    assert any(not torch.equal(value, no_mixup[key]) for key, value in a.items())
    assert any(not torch.equal(value, no_mosaic[key]) for key, value in a.items())


@pytest.mark.parametrize("params, optim", [
    ({"dn_queries": 0}, {}), ({"feature_levels": 2, "sampling_points": [6, 6]}, {}),
    ({"mixup_prob": 1.0}, {"batch_size": 1}),
    ({"mosaic_prob": 1.0, "mixup_prob": 1.0, "aug_warmup_epochs": 0}, {"batch_size": 3}),
    ({"class_loss": "vfl"}, {}), ({"decoder_activation": "relu", "mal_gamma": 2.0}, {}),
], ids=str)
def test_training_of_other_variants(coco_dirs, params, optim):
    """Also a batch of one, which is never mixed, and batches in which every image is a mixed mosaic."""
    cfg = _run_config(coco_dirs, params=params, optim={"epochs": 4, **optim}, eval_interval=4)
    summary = train(cfg)
    assert math.isfinite(summary["final_loss"])
    log = [json.loads(line) for line in (coco_dirs["root"] / "run" / "log.jsonl").read_text().splitlines()]
    steps = [r for r in log if "loss" in r]
    assert len(steps) == summary["steps"] == 4 * (6 // cfg.optim.batch_size)
    assert all(r["num_nan"] == 0 for r in steps)
    assert all(("loss_vfl" if params.get("class_loss") == "vfl" else "loss_mal") in r for r in steps)
    if cfg.optim.batch_size == 3:  # six images of at most three objects, eight source images per training image
        assert max(r["num_gt"] for r in steps[:4]) > 12


def test_checkpoint_is_not_one_of_dfine(coco_dirs):
    """The stored family rebuilds the model with its activation; a D-FINE model scores differently with that state."""
    phases = {"aug_warmup_epochs": 0, "dense_stop_epoch": 1, "final_epochs": 0}
    optim = {"epochs": 1, "flat_epochs": 1, "final_constant_epochs": 0}
    train(_run_config(coco_dirs, params=phases, optim=optim, eval_interval=0))
    path = coco_dirs["root"] / "run" / "last.pt"
    checkpoint = read_checkpoint(path)
    assert checkpoint["family"] == "deim"
    ours, _, _ = load_checkpoint(path, use_ema=False)
    theirs = build("dfine", {k: v for k, v in checkpoint["model_cfg"].items() if k not in OWN_DEFAULTS}, 3)
    theirs.model.load_state_dict(checkpoint["model_state"], strict=True)
    images = torch.randn(1, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a, b = ours.model.eval()(images), theirs.model.eval()(images)
    assert not torch.equal(a["logits"], b["logits"])
    checkpoint["family"] = "dfine"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="unknown dfine key.*dense_stop_epoch"):
        load_checkpoint(path)

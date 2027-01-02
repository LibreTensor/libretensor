"""D-FINE family builder, its use by the trainer and the shipped D-FINE configs."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from libretensor.cli import main
from libretensor.config import Config, DataConfig, OptimConfig, config_from_dict, load_config
from libretensor.inference import Predictor
from libretensor.models.dfine.augment import AUG_DEFAULTS
from libretensor.models.dfine.loss import CRITERION_DEFAULTS
from libretensor.models.dfine.network import NETWORK_DEFAULTS, DfineNet, weighting_function
from libretensor.models.dfine.postprocess import align_queries, dfine_postprocess
from libretensor.models.registry import build
from libretensor.models.rtdetrv2 import augment as rtdetr_augment
from libretensor.training import trainer
from libretensor.training.checkpoint import load_checkpoint, read_checkpoint
from libretensor.training.trainer import train

pytestmark = pytest.mark.usefixtures("one_thread")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
SMOKE = "dfine_smoke_overfit.toml"

DEFAULTS = {
    "backbone": "b0", "scalar_affine": True, "feature_levels": 3, "encoder_dim": 256, "encoder_ffn_dim": 1024,
    "hidden_dim": 256, "ffn_dim": 1024, "num_heads": 8, "gelan_dim": 64, "gelan_depth": 1, "num_decoder_layers": 3,
    "num_queries": 300, "sampling_points": [3, 6, 3], "sampling": "bilinear",
    "fdr_bins": 32, "fdr_a": 0.5, "fdr_c": 0.25,
    "dn_queries": 200, "dn_label_noise": 0.5, "dn_box_noise": 1.0,
    "cost_class": 2.0, "cost_l1": 5.0, "cost_giou": 2.0, "loss_class": 1.0, "loss_l1": 5.0, "loss_giou": 2.0,
    "loss_fgl": 0.15, "loss_ddf": 1.5, "distill_temperature": 5.0,
    "backbone_lr_mult": 1.0,
    "final_epochs": 4, "photometric": True, "zoom_out": True, "zoom_out_max": 4.0, "iou_crop": True,
    "iou_crop_prob": 0.8, "flip_prob": 0.5,
}
TINY = {
    "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4, "gelan_dim": 16,
    "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8, "num_queries": 10, "dn_queries": 12,
}
# Per shipped config: the keys that differ from the defaults, parameters with 80 classes and with one class,
# then learning rate, weight decay, batch size, epochs and evaluation interval.
SHIPPED = {
    "n": ({"feature_levels": 2, "encoder_dim": 128, "encoder_ffn_dim": 512, "hidden_dim": 128, "ffn_dim": 512,
           "gelan_dim": 21, "gelan_depth": 2, "sampling_points": [6, 6]},
          3_782_693, 3_731_817, 4e-4, 1e-4, 64, 152, 4),
    "s": ({}, 10_321_877, 10_220_441, 2e-4, 1e-4, 32, 124, 4),
    "m": ({"backbone": "b2", "gelan_dim": 128, "gelan_depth": 2, "num_decoder_layers": 4},
          19_590_064, 19_468_325, 1e-4, 1e-4, 16, 124, 4),
    "l": ({"backbone": "b4", "scalar_affine": False, "gelan_dim": 128, "gelan_depth": 3, "num_decoder_layers": 6,
           "final_epochs": 2},
          31_289_848, 31_127_503, 1.25e-4, 1.25e-4, 16, 74, 2),
    "x": ({"backbone": "b5", "scalar_affine": False, "encoder_dim": 384, "encoder_ffn_dim": 2048, "gelan_dim": 192,
           "gelan_depth": 3, "num_decoder_layers": 6, "fdr_c": 0.125, "final_epochs": 2},
          62_715_480, 62_553_135, 1.25e-4, 1.25e-4, 16, 74, 2),
}


def _build(params, num_classes=3):
    return build("dfine", params, num_classes)


def _parameter_count(params, num_classes=80):
    with torch.device("meta"):
        return sum(p.numel() for p in DfineNet(num_classes, params).parameters())


# --- builder ------------------------------------------------------------------------------------


def test_default_of_every_key():
    parts = (NETWORK_DEFAULTS, CRITERION_DEFAULTS, {"backbone_lr_mult": 1.0}, AUG_DEFAULTS)
    assert {k: v for part in parts for k, v in part.items()} == DEFAULTS
    assert sum(len(part) for part in parts) == len(DEFAULTS) == 37  # no key belongs to two parts
    # The table is this family's own: it is not derived from that of the family whose pipeline it is.
    assert AUG_DEFAULTS is not rtdetr_augment.AUG_DEFAULTS
    assert AUG_DEFAULTS == {
        "final_epochs": 4, "photometric": True, "zoom_out": True, "zoom_out_max": 4.0, "iou_crop": True,
        "iou_crop_prob": 0.8, "flip_prob": 0.5,
    }
    assert rtdetr_augment.AUG_DEFAULTS["final_epochs"] == 3


def test_constants_of_the_shared_augmentation():
    """The steps are shared with the other transformer family; their fixed numbers as this family trains with them."""
    assert rtdetr_augment.STEP_PROB == 0.5
    assert rtdetr_augment.MIN_IOUS == (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
    assert (rtdetr_augment.CROP_SCALE, rtdetr_augment.CROP_ATTEMPTS, rtdetr_augment.MAX_CROP_ASPECT) == (
        (0.3, 1.0), 40, 2.0)
    assert (rtdetr_augment.BRIGHTNESS, rtdetr_augment.CONTRAST, rtdetr_augment.SATURATION, rtdetr_augment.HUE) == (
        (0.875, 1.125), (0.5, 1.5), (0.5, 1.5), (-0.05, 0.05))


@pytest.mark.parametrize(("draw", "zoomed"), [(0.0, True), (0.49, True), (0.5, False), (0.99, False)])
def test_zoom_out_runs_for_a_draw_below_one_half(monkeypatch, draw, zoomed):
    # Whether to zoom out, the ratio as a fraction of [1, zoom_out_max], the position of the image on the canvas.
    draws = iter([draw, 1.0, 1.0, 1.0])
    monkeypatch.setattr(rtdetr_augment, "uniform", lambda low, high: low + (high - low) * next(draws))
    params = {"photometric": False, "zoom_out": True, "zoom_out_max": 2.0, "iou_crop": False, "flip_prob": 0.0}
    transform = _build({**TINY, **params}).train_transform(DataConfig(input_size=(64, 64)))
    assert type(transform) is rtdetr_augment.Rtdetrv2TrainTransform and transform.strong
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    target = {"boxes": torch.tensor([[8.0, 16.0, 40.0, 64.0]]), "labels": torch.tensor([1]), "orig_size": (64, 64)}
    out, new = transform(image, target)
    # Zoomed out twice, at the bottom right of the canvas: the image is the last quarter of the input.
    expected = [36.0, 40.0, 52.0, 64.0] if zoomed else [8.0, 16.0, 40.0, 64.0]
    assert new["boxes"].tolist() == [expected]
    white = (out == out.amax(dim=(1, 2), keepdim=True)).all(dim=0)
    assert white[34:, 34:].all() and bool(white[:30, :30].any()) is not zoomed


@pytest.mark.parametrize(("choice", "cropped"), [(0, True), (1, True), (3, True), (4, False), (5, False), (6, False)])
def test_crop_thresholds(monkeypatch, choice, cropped):
    """A crop of the left 40 columns has IoU 2560 / 3840 = 0.67 with the box: enough for 0.5, not for 0.7.

    After 40 attempts without success a new threshold is drawn; the last one, 1, ends the step without a crop.
    """
    attempt = [(40 / 80 - 0.3) / 0.7, 1.0, 0.0, 0.0]  # relative width and height, then left and top
    draws = iter([0.79, *attempt * 40])  # first whether the step runs at all: below 0.8
    picks = iter([choice, 6])  # the thresholds
    monkeypatch.setattr(rtdetr_augment, "uniform", lambda low, high: low + (high - low) * next(draws))
    monkeypatch.setattr(rtdetr_augment, "randint", lambda count: next(picks))
    params = {"photometric": False, "zoom_out": False, "iou_crop": True, "flip_prob": 0.0}
    transform = _build({**TINY, **params}).train_transform(DataConfig(input_size=(80, 80)))
    image = np.full((80, 80, 3), 255, dtype=np.uint8)
    target = {"boxes": torch.tensor([[0.0, 0.0, 50.0, 64.0]]), "labels": torch.tensor([1]), "orig_size": (80, 80)}
    _, new = transform(image, target)
    assert new["boxes"].tolist() == [[0.0, 0.0, 40.0, 64.0] if cropped else [0.0, 0.0, 50.0, 64.0]]


@pytest.mark.parametrize(("draw", "runs"), [(0.0, True), (0.79, True), (0.8, False), (0.99, False)])
def test_crop_step_runs_with_probability_four_fifths(monkeypatch, draw, runs):
    draws = iter([draw, (40 / 80 - 0.3) / 0.7, 1.0, 0.0, 0.0])
    monkeypatch.setattr(rtdetr_augment, "uniform", lambda low, high: low + (high - low) * next(draws))
    monkeypatch.setattr(rtdetr_augment, "randint", lambda count: 0)  # the threshold 0 accepts the first crop
    params = {"photometric": False, "zoom_out": False, "iou_crop": True, "flip_prob": 0.0}
    transform = _build({**TINY, **params}).train_transform(DataConfig(input_size=(80, 80)))
    assert transform.iou_crop_prob == 0.8
    target = {"boxes": torch.tensor([[0.0, 0.0, 50.0, 64.0]]), "labels": torch.tensor([1]), "orig_size": (80, 80)}
    _, new = transform(np.full((80, 80, 3), 255, dtype=np.uint8), target)
    assert new["boxes"].tolist() == [[0.0, 0.0, 40.0, 64.0] if runs else [0.0, 0.0, 50.0, 64.0]]


def test_builder_accepts_all_keys_and_rejects_unknown_ones():
    family = _build(DEFAULTS, 80)
    assert family.model_takes_targets is True and isinstance(family.model, DfineNet)
    assert family.postprocess is dfine_postprocess and family.align_raw is align_queries
    assert sum(p.numel() for p in family.model.parameters()) == 10_321_877
    assert sum(p.numel() for p in _build({}, 1).model.parameters()) == 10_220_441
    with pytest.raises(ValueError, match=r"hiden_dim.*known: .*backbone_lr_mult.*hidden_dim.*zoom_out_max"):
        _build({"hiden_dim": 64})
    for key in ("backbone_depth", "fusion_blocks", "loss_vfl", "dn_slots"):
        with pytest.raises(ValueError, match=key):
            _build({key: 1})


def test_builder_passes_on_every_network_key():
    params = {
        "backbone": "b2", "scalar_affine": False, "feature_levels": 2, "encoder_dim": 40, "encoder_ffn_dim": 36,
        "hidden_dim": 24, "ffn_dim": 20, "num_heads": 2, "gelan_dim": 10, "gelan_depth": 2, "num_decoder_layers": 1,
        "num_queries": 7, "sampling_points": [1, 2], "sampling": "discrete", "fdr_bins": 6, "fdr_a": 0.75, "fdr_c": 0.5,
        "dn_queries": 8, "dn_label_noise": 0.25, "dn_box_noise": 0.75,
    }
    assert set(params) == set(NETWORK_DEFAULTS)
    family = _build(params)
    model = family.model
    with torch.device("meta"):
        expected = DfineNet(3, params)
    assert {k: v.shape for k, v in model.state_dict().items()} == {k: v.shape for k, v in expected.state_dict().items()}
    assert (model.num_queries, model.dn_queries, model.dn_label_noise, model.dn_box_noise) == (7, 8, 0.25, 0.75)
    attention = model.decoder.layers[0].cross_attention
    assert (attention.num_heads, attention.points, attention.mode) == (2, (1, 2), "discrete")
    assert torch.equal(model.table, weighting_function(6, 0.75, 0.5))
    assert torch.equal(family.criterion.table, model.table)
    assert (model.fdr_a.item(), model.fdr_scale.item()) == (0.75, 2.0)
    assert len(model.dec_proj) == 2 and model.backbone.channels == (384, 768, 1536)
    assert not any(".affine." in n for n, _ in model.named_parameters())
    assert model.encoder.aifi.ffn[0].out_features == 36 and model.decoder.layers[0].ffn[0].out_features == 20
    assert len(model.encoder.top_down[0].stage1[0].main) == 3


def test_builder_passes_on_every_criterion_key():
    params = {"cost_class": 1.5, "cost_l1": 2.5, "cost_giou": 3.5, "loss_class": 4.5, "loss_l1": 5.5, "loss_giou": 6.5,
              "loss_fgl": 7.5, "loss_ddf": 8.5, "distill_temperature": 9.5}
    assert set(params) == set(CRITERION_DEFAULTS)
    criterion = _build({**TINY, **params}).criterion
    assert tuple(criterion.cost_weights) == (1.5, 2.5, 3.5)
    assert (criterion.loss_class, criterion.loss_l1, criterion.loss_giou) == (4.5, 5.5, 6.5)
    assert (criterion.loss_fgl, criterion.loss_ddf, criterion.temperature) == (7.5, 8.5, 9.5)
    assert criterion.num_classes == 3 and criterion.bins == 8


def test_builder_passes_on_every_augmentation_key():
    params = {
        "final_epochs": 3, "photometric": False, "zoom_out": False, "zoom_out_max": 1.5, "iou_crop": False,
        "iou_crop_prob": 0.25, "flip_prob": 0.125,
    }
    assert set(params) == set(AUG_DEFAULTS)
    transform = _build({**TINY, **params}).train_transform(DataConfig(input_size=(64, 96)))
    assert type(transform) is rtdetr_augment.Rtdetrv2TrainTransform
    assert transform.input_size == (64, 96) and transform._flip.p == 0.125
    assert {k: getattr(transform, k) for k in params if k != "flip_prob"} == {
        k: v for k, v in params.items() if k != "flip_prob"}
    default = _build(TINY).train_transform(DataConfig(input_size=(64, 96)))
    assert (default.final_epochs, default.iou_crop_prob, default.zoom_out_max, default._flip.p) == (4, 0.8, 4.0, 0.5)
    assert default.photometric and default.zoom_out and default.iou_crop


def test_final_phase_of_the_training_transform():
    transform = _build(TINY).train_transform(DataConfig(input_size=(64, 64)))
    phases = []
    for epoch in range(10):
        transform.on_epoch_start(epoch, 10)
        phases.append(transform.strong)
    assert phases == [True] * 6 + [False] * 4


@pytest.mark.parametrize("strong", [True, False])
def test_boxes_below_one_pixel_are_removed_before_the_letterbox_in_both_phases(strong):
    """The second box is 0.5 px wide in the image; enlarged four times by the letterbox it would pass the later test."""
    params = {"photometric": False, "zoom_out": False, "iou_crop": False, "flip_prob": 0.0, "final_epochs": 1}
    transform = _build({**TINY, **params}).train_transform(DataConfig(input_size=(64, 64)))
    transform.on_epoch_start(0 if strong else 1, 2)
    assert transform.strong is strong
    target = {
        "boxes": torch.tensor([[2.0, 2.0, 10.0, 10.0], [4.0, 4.0, 4.5, 12.0], [1.0, 1.0, 2.0, 2.0]]),
        "labels": torch.tensor([0, 1, 2]), "orig_size": (16, 16),
    }
    _, new = transform(np.zeros((16, 16, 3), dtype=np.uint8), target)
    assert new["labels"].tolist() == [0, 2]
    assert new["boxes"].tolist() == [[8.0, 8.0, 40.0, 40.0], [4.0, 4.0, 8.0, 8.0]]


@pytest.mark.parametrize("params", [
    {"backbone": "b3"}, {"scalar_affine": 1}, {"feature_levels": 4}, {"encoder_dim": 250}, {"hidden_dim": 64.0},
    {"encoder_ffn_dim": 0}, {"ffn_dim": 0}, {"num_heads": 0}, {"gelan_dim": 0}, {"gelan_depth": 0},
    {"num_decoder_layers": 0}, {"num_queries": "300"}, {"sampling_points": [4, 4]}, {"sampling_points": [4, 0, 4]},
    {"sampling": "nearest"}, {"fdr_bins": 33}, {"fdr_bins": 2}, {"fdr_a": 0}, {"fdr_c": "0.25"},
    {"dn_queries": -1}, {"dn_label_noise": 1.5}, {"dn_box_noise": 0}, {"dn_box_noise": 1.5},
    {"cost_class": -1.0}, {"cost_l1": "5"}, {"cost_giou": True}, {"loss_class": 0}, {"loss_l1": 0.0}, {"loss_giou": -2},
    {"loss_fgl": -0.15}, {"loss_ddf": True}, {"distill_temperature": 0},
    {"backbone_lr_mult": 0.1}, {"backbone_lr_mult": True}, {"backbone_lr_mult": "1.0"},
    {"final_epochs": -1}, {"photometric": 1}, {"zoom_out": "true"}, {"zoom_out_max": 0.5}, {"iou_crop": 0},
    {"iou_crop_prob": 1.5}, {"iou_crop_prob": -0.1}, {"iou_crop_prob": True}, {"iou_crop_prob": "0.8"},
    {"flip_prob": 2},
], ids=str)
def test_builder_rejects_invalid_values(params):
    """Also the options of the transform, which is constructed only later."""
    with pytest.raises(ValueError, match=f"^{next(iter(params))} must be"):
        _build(params)


def test_matching_cost_must_not_be_all_zero():
    with pytest.raises(ValueError, match="must not all be 0"):
        _build({**TINY, "cost_class": 0, "cost_l1": 0, "cost_giou": 0})


@pytest.mark.parametrize("sampling", ["bilinear", "discrete"])
def test_weight_decay_covers_exactly_the_weights(sampling):
    model = _build({**TINY, "sampling": sampling}).model
    optimizer = trainer.build_optimizer(model, OptimConfig(optimizer="adamw", lr=1e-4, weight_decay=1e-4))
    names = {id(p): name for name, p in model.named_parameters()}
    groups = {group["weight_decay"]: [names[id(p)] for p in group["params"]] for group in optimizer.param_groups}
    weighted = (nn.Conv2d, nn.Linear, nn.Embedding)
    frozen = {n for n, _ in model.named_parameters() if sampling == "discrete" and ".offsets." in n}
    frozen |= {"fdr_a", "fdr_scale"}
    decayed = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, weighted)} - frozen
    decayed |= {n for n in names.values() if n.endswith(".affine.weight")}  # a scale, but not of a normalisation
    assert len(groups[1e-4]) == len(set(groups[1e-4])) and set(groups[1e-4]) == decayed
    assert len(groups[0.0]) == len(set(groups[0.0]))
    assert set(groups[0.0]) == set(names.values()) - decayed - frozen


# --- shipped configs ----------------------------------------------------------------------------


@pytest.mark.parametrize("size", list(SHIPPED))
def test_reference_configs(size):
    path = CONFIG_DIR / f"dfine_{size}_coco.toml"
    params, parameters, one_class, lr, weight_decay, batch_size, epochs, eval_interval = SHIPPED[size]
    cfg = load_config(path)
    header = " ".join(line.lstrip("# ") for line in path.read_text().split("[data]")[0].splitlines())
    assert "Not trained yet: no accuracy is claimed" in header
    assert header.startswith(f"D-FINE (arXiv 2410.13842), size {size.upper()}, on full COCO.")
    assert "Deviations from the paper:" in header and "no pretrained backbone" in header
    assert "nothing is frozen" in header and "the network and the loss of the paper" not in header
    assert ("multi-scale" in header) == (size != "n") == ("Size N is not in the paper" not in header)
    # The batch size is the one that was tested on a 32 GB card; the rate follows it linearly.
    assert "32 GB" in header and "without mixed precision" in header and f"{batch_size} used about" in header
    assert ("batch size 16 instead of 32" in header) == (size in "mlx") == (batch_size == 16)
    assert ("at the limit of the card" in header) == (size == "x")
    base_rate = 2.5e-4 if size in "lx" else 2e-4
    assert lr == pytest.approx(base_rate * batch_size / 32, rel=1e-12)
    assert cfg.model.family == "dfine" and cfg.model.params == {**DEFAULTS, **params}
    assert _parameter_count(cfg.model.params) == parameters and _parameter_count(cfg.model.params, 1) == one_class
    assert cfg.data.input_size == (640, 640) and cfg.data.train_subset is None
    assert cfg.optim == OptimConfig(
        optimizer="adamw", lr=lr, batch_size=batch_size, momentum=0.9, weight_decay=weight_decay, warmup_steps=500,
        schedule="constant", epochs=epochs, grad_clip=0.1, ema=True, ema_decay=0.9999, amp=False,
    )
    assert (cfg.eval.score_thr, cfg.eval.max_det) == (0.001, 300)
    assert cfg.runtime.eval_interval == eval_interval and cfg.runtime.output_dir == f"runs/dfine_{size}_coco"
    assert epochs % eval_interval == 0 and (epochs - cfg.model.params["final_epochs"]) % eval_interval == 0


def test_only_these_configs_are_shipped():
    names = sorted(p.name for p in CONFIG_DIR.glob("dfine*.toml"))
    assert names == sorted([*(f"dfine_{size}_coco.toml" for size in SHIPPED), SMOKE])
    for name in names:
        text = (CONFIG_DIR / name).read_text()
        assert all(len(line) <= 120 for line in text.splitlines()) and text.endswith("\n")


def test_smoke_config():
    cfg = load_config(CONFIG_DIR / SMOKE)
    assert cfg.model.family == "dfine"
    assert "says nothing about generalisation" in " ".join(
        line.lstrip("# ") for line in (CONFIG_DIR / SMOKE).read_text().split("[data]")[0].splitlines())
    assert _parameter_count(cfg.model.params) == 4_204_885 and _parameter_count(cfg.model.params, 1) == 4_154_009
    assert {**DEFAULTS, **cfg.model.params} == {
        **DEFAULTS, "encoder_dim": 128, "encoder_ffn_dim": 512, "hidden_dim": 128, "ffn_dim": 512, "gelan_dim": 32,
        "num_queries": 100, "dn_queries": 100,
        "photometric": False, "zoom_out": False, "iou_crop": False, "flip_prob": 0.5, "final_epochs": 0,
    }
    assert cfg.optim == OptimConfig(
        optimizer="adamw", lr=2e-4, batch_size=16, momentum=0.9, weight_decay=1e-4, warmup_epochs=5,
        schedule="cosine", min_lr_ratio=0.05, epochs=300, grad_clip=0.1, ema=True, ema_decay=0.9999, amp=False,
    )
    assert (cfg.eval.score_thr, cfg.eval.max_det) == (0.001, 100)
    assert cfg.data.input_size == (320, 320)
    assert (cfg.data.val_ann, cfg.data.val_images, cfg.data.val_subset) == (
        cfg.data.train_ann, cfg.data.train_images, cfg.data.train_subset)
    assert (CONFIG_DIR.parent / cfg.data.train_subset).is_file()


# --- trainer, evaluation, prediction ------------------------------------------------------------


def _run_config(coco_dirs, size=(64, 64), params=(), optim=(), **runtime) -> Config:
    return config_from_dict({
        "data": {"input_size": list(size), "workers": 0,
                 **{k: str(coco_dirs[k]) for k in ("train_ann", "train_images", "val_ann", "val_images")}},
        "model": {"family": "dfine", "params": {**TINY, "final_epochs": 0, **dict(params)}},
        "optim": {"optimizer": "adamw", "lr": 1e-3, "epochs": 3, "batch_size": 2, "warmup_steps": 2, "grad_clip": 0.1,
                  "schedule": "constant", "ema": True, **dict(optim)},
        "eval": {"score_thr": 0.001, "max_det": 300},
        "runtime": {"device": "cpu", "log_interval": 1, "eval_interval": 3,
                    "output_dir": str(coco_dirs["root"] / "run"), **runtime},
    })


def test_training_evaluation_prediction_and_checkpoint(coco_dirs, monkeypatch, capsys):
    """All augmentations on, both phases, non-square input; one of the images has no objects."""
    strong, calls = [], []
    forward = DfineNet.forward

    def record(self, images, targets=None):
        raw = forward(self, images, targets)
        calls.append((self.training, None if targets is None else [len(t["labels"]) for t in targets], list(raw)))
        return raw

    on_epoch_start = rtdetr_augment.Rtdetrv2TrainTransform.on_epoch_start

    def record_phase(self, epoch, total_epochs):
        on_epoch_start(self, epoch, total_epochs)
        strong.append(self.strong)

    monkeypatch.setattr(DfineNet, "forward", record)
    monkeypatch.setattr(rtdetr_augment.Rtdetrv2TrainTransform, "on_epoch_start", record_phase)
    cfg = _run_config(coco_dirs, size=(64, 96), params={"final_epochs": 1})
    summary = train(cfg)
    assert summary["steps"] == 9 and math.isfinite(summary["final_loss"])
    assert summary["metrics"] is not None
    assert strong == [True, True, False]

    # The forward check, then the training steps with targets; evaluation without.
    training = [c for c in calls if c[0]]
    assert len(training) == 1 + 9 and training[0][1] == [1]
    assert all(counts is not None and raw == ["logits", "boxes", "train"] for _, counts, raw in training)
    evaluation = [c for c in calls if not c[0]]
    assert len(evaluation) > 1 and all(c[1:] == (None, ["logits", "boxes"]) for c in evaluation)

    run = coco_dirs["root"] / "run"
    records = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    steps = [r for r in records if "loss" in r]
    parts = ("loss_vfl", "loss_l1", "loss_giou", "loss_fgl", "loss_aux", "loss_pre", "loss_enc", "loss_ddf", "loss_dn")
    for r in steps:
        assert r["loss"] == pytest.approx(sum(r[k] for k in parts), rel=1e-5)
        assert r["num_nan"] == 0 and r["num_union"] >= r["num_gt"] >= 0
    assert any(r["loss_dn"] > 0 for r in steps) and steps[0]["loss_ddf"] == 0 and steps[-1]["loss_ddf"] > 0

    monkeypatch.undo()
    # Round trip: the rebuilt model holds the stored averaged weights and gives the same metrics.
    checkpoint = read_checkpoint(run / "last.pt")
    assert checkpoint["family"] == "dfine" and checkpoint["model_cfg"] == cfg.model.params
    for use_ema, key in ((True, "ema_state"), (False, "model_state")):
        family, class_map, _ = load_checkpoint(run / "last.pt", use_ema=use_ema)
        state = family.model.state_dict()
        assert state.keys() == checkpoint[key].keys()
        assert all(torch.equal(v, checkpoint[key][k]) for k, v in state.items())
        # The zero row of the label table and the two constants of the weighting function.
        assert state["label_table.weight"].shape == (4, 64) and not state["label_table.weight"][3].any()
        assert state["label_table.weight"][:3].any(dim=1).all()
        assert state["fdr_a"].item() == pytest.approx(0.5, rel=1e-6)
        assert state["fdr_scale"].item() == pytest.approx(4.0, rel=1e-6)
        assert "table" not in state
    assert class_map.num_classes == 3
    assert main(["eval", "--checkpoint", str(run / "last.pt"), "--config", str(run / "config.toml")]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"] == pytest.approx(summary["metrics"], abs=1e-6)

    images = sorted(coco_dirs["val_images"].glob("*.png"))
    results = Predictor(run / "last.pt").predict(images, score_thr=0.0, max_det=7)
    assert len(results) == 6
    for result in results:
        assert len(result["detections"]) <= 7
        scores = [d["score"] for d in result["detections"]]
        assert scores == sorted(scores, reverse=True)
        for d in result["detections"]:
            x1, y1, x2, y2 = d["box"]
            assert 0 <= x1 < x2 <= result["width"] and 0 <= y1 < y2 <= result["height"]
            assert d["category_id"] in (3, 7, 20)
    assert any(result["detections"] for result in results)


def test_checkpoint_of_another_weighting_function_does_not_load(coco_dirs):
    train(_run_config(coco_dirs, optim={"epochs": 1}, eval_interval=0))
    path = coco_dirs["root"] / "run" / "last.pt"
    checkpoint = read_checkpoint(path)
    checkpoint["model_cfg"] = {**checkpoint["model_cfg"], "fdr_c": 0.125}
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="fdr_scale = 4.*configuration gives 8"):
        load_checkpoint(path)


def test_training_is_reproducible(coco_dirs):
    states = []
    for name in ("a", "b"):
        train(_run_config(coco_dirs, optim={"epochs": 1}, eval_interval=0, output_dir=str(coco_dirs["root"] / name)))
        states.append(read_checkpoint(coco_dirs["root"] / name / "last.pt")["model_state"])
    assert all(torch.equal(v, states[1][k]) for k, v in states[0].items())


@pytest.mark.parametrize("params", [
    {"dn_queries": 0}, {"sampling": "discrete", "scalar_affine": False}, {"num_queries": 1},
    {"feature_levels": 2, "sampling_points": [6, 6]}, {"num_decoder_layers": 1}, {"encoder_dim": 32},
], ids=str)
def test_training_of_other_variants(coco_dirs, params):
    summary = train(_run_config(coco_dirs, params=params, optim={"epochs": 2}, eval_interval=2))
    assert summary["steps"] == 6 and math.isfinite(summary["final_loss"])
    log = [json.loads(line) for line in (coco_dirs["root"] / "run" / "log.jsonl").read_text().splitlines()]
    steps = [r for r in log if "loss" in r]
    assert any(r["loss_dn"] for r in steps) == ("dn_queries" not in params)
    assert all(r["num_nan"] == 0 for r in steps)
    if "num_decoder_layers" in params:
        assert all(r["loss_ddf"] == 0 and r["loss_aux"] == 0 for r in steps)


@pytest.mark.parametrize("batch_size", [1, 4])
def test_input_of_one_coarse_cell_is_rejected_before_the_run_directory_is_touched(coco_dirs, batch_size):
    run = coco_dirs["root"] / "run"
    run.mkdir()
    (run / "last.pt").write_text("old")
    cfg = _run_config(coco_dirs, size=(32, 32), optim={"batch_size": batch_size})
    with pytest.raises(ValueError, match="32x32.*more than one value per channel"):
        train(cfg, overwrite=True)
    assert [p.name for p in run.iterdir()] == ["last.pt"] and (run / "last.pt").read_text() == "old"
    fresh = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, output_dir=str(run.parent / "fresh")))
    with pytest.raises(ValueError, match="32x32"):
        train(fresh)
    assert not (run.parent / "fresh").exists()


@pytest.mark.parametrize("size", [(32, 64), (64, 32)])
def test_smallest_trainable_inputs(coco_dirs, size):
    summary = train(_run_config(coco_dirs, size=size, optim={"epochs": 1, "batch_size": 1}, eval_interval=0))
    assert summary["steps"] == 6 and math.isfinite(summary["final_loss"])

"""YOLOX family builder and the shipped YOLOX configs."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from libretensor.config import DataConfig, load_config
from libretensor.models.registry import build
from libretensor.training.trainer import train

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
SMOKE = "yolox_smoke_overfit.toml"


def test_build_passes_the_params_on():
    family = build("yolox", {"width_factor": 0.25, "final_epochs": 2, "mosaic": False}, 3)
    transform = family.train_transform(DataConfig(input_size=(64, 64)))
    assert transform.final_epochs == 2 and not transform.mosaic
    raw = family.model(torch.zeros(2, 3, 64, 96))
    assert [tuple(r.shape) for r in raw] == [(2, 8, 8, 12), (2, 8, 4, 6), (2, 8, 2, 3)]


def test_unknown_key_raises():
    with pytest.raises(ValueError, match="widht_factor"):
        build("yolox", {"widht_factor": 0.25}, 3)


@pytest.mark.parametrize("params", [
    {"depth_factor": 0}, {"depth_factor": "0.33"}, {"width_factor": -0.5}, {"width_factor": True},
    {"width_factor": float("nan")}, {"box_loss": "diou"}, {"center_radius": -1}, {"l1_from_start": "false"},
    {"final_epochs": -1}, {"mosaic": "false"}, {"mosaic_scale": [2.0, 0.1]}, {"flip_prob": 2},
], ids=lambda params: next(iter(params)))
def test_invalid_value_raises_at_build_time(params):
    with pytest.raises(ValueError, match=f"^{next(iter(params))} must be"):
        build("yolox", params, 3)


@pytest.mark.parametrize("params", [{}, {"final_epochs": 2}], ids=["default", "two-epochs"])
def test_criterion_and_augmentation_switch_in_the_same_epoch(params):
    family = build("yolox", {"width_factor": 0.25, **params}, 3)
    transform = family.train_transform(DataConfig(input_size=(64, 64)))
    for epoch in range(20):
        family.criterion.on_epoch_start(epoch, 20)
        transform.on_epoch_start(epoch, 20)
        assert family.criterion.l1_enabled is (not transform.strong)


@pytest.mark.parametrize("name, parameters, lr_factor", [
    ("yolox_s_coco.toml", 8_965_663, 1), (SMOKE, 2_255_759, 4),
])
def test_configs_are_consistent_and_build(name, parameters, lr_factor):
    cfg = load_config(CONFIG_DIR / name)
    assert cfg.model.family == "yolox"
    assert cfg.optim.lr == pytest.approx(lr_factor * 0.01 * cfg.optim.batch_size / 64)
    assert cfg.optim.final_constant_epochs == cfg.model.params["final_epochs"]
    assert (cfg.eval.score_thr, cfg.eval.nms_iou, cfg.eval.max_det) == (0.001, 0.65, 100)
    family = build("yolox", cfg.model.params, 80)
    family.criterion.on_epoch_start(0, cfg.optim.epochs)
    assert family.criterion.l1_enabled is (name == SMOKE)
    assert sum(p.numel() for p in family.model.parameters()) == parameters


def test_reference_config_schedule():
    cfg = load_config(CONFIG_DIR / "yolox_s_coco.toml")
    assert cfg.data.input_size == (640, 640) and cfg.data.train_subset is None
    assert (cfg.optim.epochs, cfg.optim.warmup_epochs, cfg.optim.final_constant_epochs) == (300, 5, 15)


def test_smoke_config_evaluates_on_its_training_images():
    overfit = load_config(CONFIG_DIR / SMOKE)
    assert overfit.data.input_size == (320, 320) and overfit.optim.epochs == 300
    assert (overfit.data.val_ann, overfit.data.val_images, overfit.data.val_subset) == (
        overfit.data.train_ann, overfit.data.train_images, overfit.data.train_subset)


def test_trains_from_a_config_through_both_phases(coco_dirs):
    cfg = load_config(CONFIG_DIR / SMOKE)
    data = dataclasses.replace(
        cfg.data, input_size=(64, 64), workers=0, train_subset=None, val_subset=None,
        **{k: str(coco_dirs[k]) for k in ("train_ann", "train_images", "val_ann", "val_images")},
    )
    params = {**cfg.model.params, "mosaic": True, "color_jitter": True, "final_epochs": 1}
    summary = train(dataclasses.replace(
        cfg, data=data, model=dataclasses.replace(cfg.model, params=params),
        optim=dataclasses.replace(cfg.optim, epochs=2, batch_size=2, warmup_epochs=1, final_constant_epochs=1),
        runtime=dataclasses.replace(
            cfg.runtime, device="cpu", output_dir=str(coco_dirs["root"] / "run"), eval_interval=2),
    ))
    assert summary["steps"] == 6 and math.isfinite(summary["final_loss"])
    assert summary["metrics"] is not None

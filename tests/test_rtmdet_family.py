"""RTMDet family builder and the shipped RTMDet configs."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from helpers import make_target
from libretensor.config import DataConfig, load_config
from libretensor.models.registry import build
from libretensor.models.rtmdet.augment import AUG_DEFAULTS, validate_options
from libretensor.training.trainer import train

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
REFERENCE = "rtmdet_tiny_coco.toml"
SMOKE = "rtmdet_smoke_overfit.toml"


def test_configs_parse():
    configs = {p.name: load_config(p) for p in CONFIG_DIR.glob("rtmdet*.toml")}
    assert set(configs) == {REFERENCE, SMOKE, *(f"rtmdet_{size}_coco.toml" for size in "smlx")}
    for name, cfg in configs.items():
        assert cfg.model.family == "rtmdet" and cfg.optim.optimizer == "adamw"
        factor = 4 if name == SMOKE else 1  # the smoke runs use four times the paper's rate
        assert cfg.optim.lr == pytest.approx(factor * 0.004 * cfg.optim.batch_size / 256)
        assert (cfg.optim.weight_decay, cfg.optim.momentum, cfg.optim.min_lr_ratio) == (0.05, 0.9, 0.05)
        assert cfg.optim.ema and cfg.optim.ema_decay == 0.9998
        assert cfg.optim.final_constant_epochs == 0 and cfg.optim.grad_clip == 0
        assert (cfg.eval.score_thr, cfg.eval.nms_iou, cfg.eval.max_det) == (0.001, 0.65, 300)
        validate_options(cfg.model.params)

    reference = configs[REFERENCE]
    assert reference.optim.amp is True and reference.optim.batch_size == 64
    assert reference.data.input_size == (640, 640) and reference.data.train_subset is None
    assert (reference.optim.epochs, reference.optim.warmup_steps, reference.optim.flat_epochs) == (300, 1000, 150)
    assert {k: reference.model.params[k] for k in AUG_DEFAULTS} == {
        k: list(v) if isinstance(v, tuple) else v for k, v in AUG_DEFAULTS.items()}

    for size in "smlx":
        cfg = configs[f"rtmdet_{size}_coco.toml"]
        small = size == "s"
        by_size = {"depth_factor", "width_factor"} | (
            set() if small else {"mosaic_scale", "mosaic_cache_len", "mixup_cache_len", "cache_pop"})
        assert {k: v for k, v in cfg.model.params.items() if k not in by_size} == {
            k: v for k, v in reference.model.params.items() if k not in by_size}
        if not small:
            assert [cfg.model.params[k] for k in ("mosaic_scale", "mosaic_cache_len", "mixup_cache_len", "cache_pop")] == [
                [0.1, 2.0], 40, 20, "random"]
        batch_size = {"l": 32, "x": 16}.get(size, 64)  # the largest of 64, 32, 16 that fit a 32 GB GPU
        assert cfg.optim == dataclasses.replace(reference.optim, batch_size=batch_size, lr=0.004 * batch_size / 256)
        assert (cfg.eval, cfg.data) == (reference.eval, reference.data)
        assert cfg.runtime == dataclasses.replace(reference.runtime, output_dir=f"runs/rtmdet_{size}_coco")

    overfit = configs[SMOKE]
    assert overfit.data.input_size == (320, 320)
    assert (overfit.optim.epochs, overfit.optim.warmup_epochs, overfit.optim.flat_epochs) == (300, 3, 0)
    assert (overfit.data.val_ann, overfit.data.val_images, overfit.data.val_subset) == (
        overfit.data.train_ann, overfit.data.train_images, overfit.data.train_subset)
    assert overfit.optim.amp is False
    assert (CONFIG_DIR.parent / overfit.data.train_subset).is_file()


def _build(params, num_classes=3):
    return build("rtmdet", params, num_classes)


def test_builder_output_shapes_and_unknown_keys():
    raw = _build({"width_factor": 0.25}).model(torch.zeros(2, 3, 64, 96))
    assert [tuple(r.shape) for r in raw] == [(2, 7, 8, 12), (2, 7, 4, 6), (2, 7, 2, 3)]
    with pytest.raises(ValueError, match=r"widht_factor.*known: .*width_factor"):
        _build({"widht_factor": 0.25})


def test_builder_passes_on_every_augmentation_key():
    params = {
        "final_epochs": 3, "mosaic": True, "mosaic_scale": [0.6, 0.9], "mosaic_cache_len": 7, "mixup": False,
        "mixup_prob": 0.25, "mixup_cache_len": 6, "cache_pop": "random", "color_jitter": False, "flip_prob": 0.125,
        "lsj_scale": [0.3, 0.4],
    }
    assert set(params) == set(AUG_DEFAULTS)
    transform = _build(params).train_transform(DataConfig(input_size=(64, 64)))
    caches = (transform.mosaic_cache, transform.mixup_cache)
    assert {
        "final_epochs": transform.final_epochs, "mosaic": transform.mosaic, "mosaic_scale": list(transform.mosaic_scale),
        "mosaic_cache_len": caches[0].max_len, "mixup": transform.mixup, "mixup_prob": transform.mixup_prob,
        "mixup_cache_len": caches[1].max_len, "cache_pop": caches[0].pop, "color_jitter": transform.color_jitter,
        "flip_prob": transform._flip.p, "lsj_scale": list(transform.lsj_scale),
    } == params
    assert caches[1].pop == "random"
    assert not _build({"mosaic": False, "mixup": False}).train_transform(DataConfig()).mosaic


def test_builder_passes_on_every_criterion_key():
    params = {"box_loss_weight": 1.5, "iou_cost_weight": 2.5, "center_cost_alpha": 7.0, "center_cost_beta": 4.0,
              "dynamic_k_topq": 1}
    criterion = _build(params).criterion
    assert {key: getattr(criterion, key) for key in params} == params

    # Every stride-8 anchor predicts a 32 x 32 box around itself, the object is 32 x 32: several high
    # IoUs. k = max(1, floor(sum of the Q largest IoUs)), so Q = 1 allows a single positive.
    raw = [torch.zeros(1, 7, side, side) for side in (8, 4, 2)]
    raw[0][:, 2:4] = math.log(4)
    target = make_target([(16, 16, 48, 48)], [0], (64, 64))
    assert float(criterion(raw, [target])["num_pos"]) == 1
    assert float(_build({}).criterion(raw, [target])["num_pos"]) > 1


def test_builder_postprocess_honours_max_det():
    # 84 anchors x 3 classes, all scores 0.5; at an NMS threshold of 1 nothing is suppressed
    raw = [torch.zeros(1, 7, side, side) for side in (8, 4, 2)]
    postprocess = _build({}).postprocess
    for max_det, kept in ((7, 7), (150, 150), (300, 252)):
        assert len(postprocess(raw, 0.001, 1.0, max_det)[0]["scores"]) == kept


@pytest.mark.parametrize("params", [
    {"depth_factor": 0}, {"width_factor": "0.25"}, {"box_loss_weight": "2"}, {"iou_cost_weight": True},
    {"center_cost_alpha": 1.0}, {"center_cost_beta": "3"}, {"dynamic_k_topq": 0}, {"final_epochs": -1}, {"cache_pop": "lifo"},
], ids=lambda params: next(iter(params)))
def test_builder_rejects_invalid_values(params):
    """Also the options of the transform, which is constructed only later."""
    with pytest.raises(ValueError, match=f"^{next(iter(params))} must be"):
        _build(params)


def _parameter_count(params):
    return sum(p.numel() for p in _build(params, 80).model.parameters())


def test_model_sizes_of_configs_and_defaults():
    assert _parameter_count({}) == 4_896_168
    assert _parameter_count(load_config(CONFIG_DIR / REFERENCE).model.params) == 4_896_168
    assert _parameter_count(load_config(CONFIG_DIR / SMOKE).model.params) == 2_190_180


@pytest.mark.parametrize("size, parameters", [
    ("s", 8_886_924), ("m", 24_709_188), ("l", 52_315_804), ("x", 94_855_572),
])
def test_model_sizes_of_the_larger_configs(size, parameters):
    assert _parameter_count(load_config(CONFIG_DIR / f"rtmdet_{size}_coco.toml").model.params) == parameters


def test_training_end_to_end(coco_dirs):
    cfg = load_config(CONFIG_DIR / SMOKE)
    data = dataclasses.replace(
        cfg.data, input_size=(64, 64), workers=0, train_subset=None, val_subset=None,
        **{k: str(coco_dirs[k]) for k in ("train_ann", "train_images", "val_ann", "val_images")},
    )
    params = {**cfg.model.params, "mosaic": True, "mixup": True, "color_jitter": True, "final_epochs": 1}
    summary = train(dataclasses.replace(
        cfg, data=data, model=dataclasses.replace(cfg.model, params=params),
        optim=dataclasses.replace(cfg.optim, epochs=3, batch_size=2, warmup_epochs=1, flat_epochs=2),
        runtime=dataclasses.replace(cfg.runtime, device="cpu", output_dir=str(coco_dirs["root"] / "run"), eval_interval=3),
    ))
    assert summary["steps"] == 9 and math.isfinite(summary["final_loss"])
    assert summary["metrics"] is not None

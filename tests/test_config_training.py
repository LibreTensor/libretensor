"""Config, registry, schedule, optimizer, EMA, checkpoints and an end-to-end run of the toy family."""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path

import pytest
import torch
from torch import nn

import toy_family
from libretensor.cli import main
from libretensor.config import Config, config_from_dict, dumps_config, load_config
from libretensor.data.coco import ClassMap
from libretensor.evaluation.coco_eval import METRIC_NAMES
from libretensor.inference import Predictor
from libretensor.models.registry import Family, build, register
from libretensor.training.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from libretensor.training.trainer import ModelEMA, build_optimizer, lr_at_step, train


def test_config_defaults_and_loading(toy_config_file):
    cfg = load_config(toy_config_file)
    assert cfg.data.input_size == (64, 64) and cfg.data.mean == (0.485, 0.456, 0.406)
    assert cfg.model.family == "toy" and cfg.model.params["num_boxes"] == 4
    assert cfg.optim.optimizer == "sgd" and cfg.optim.ema and cfg.optim.warmup_steps == 2
    assert cfg.runtime.seed == 7 and cfg.eval.score_thr == 0.0 and cfg.eval.max_det == 100
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.optim.lr = 1.0  # type: ignore[misc]
    assert config_from_dict({"data": {"input_size": 320}}).data.input_size == (320, 320)
    assert Config().data.val_ann is None


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"datas": {}}, "datas"),
        ({"optim": {"learning_rate": 0.1}}, "learning_rate"),
        ({"runtime": {"seed": 1, "gpu": 0}}, "gpu"),
        ({"optim": {"warmup_steps": 5, "warmup_epochs": 1.0}}, "warmup_steps and optim.warmup_epochs"),
        ({"optim": {"nesterov": True, "momentum": 0}}, "nesterov"),
        ({"optim": {"final_constant_epochs": 2, "schedule": "constant"}}, "final_constant_epochs needs"),
        ({"optim": {"flat_epochs": 2, "epochs": 4, "schedule": "constant"}}, "flat_epochs needs"),
        ({"optim": {"flat_epochs": 5, "epochs": 4}}, "must not exceed optim.epochs"),
        ({"optim": {"flat_epochs": 3, "final_constant_epochs": 2, "epochs": 4}}, "must not exceed optim.epochs"),
    ],
)
def test_config_rejects_unknown_keys_and_conflicting_values(raw, message):
    with pytest.raises(ValueError, match=message):
        config_from_dict(raw)


INVALID_VALUES = {
    "data.train_ann": [3, True], "data.train_images": [3], "data.val_ann": [3], "data.val_images": [["a"]],
    "data.train_subset": [1], "data.val_subset": [1],
    "data.input_size": [True, 0, -32, 64.0, "64", [64], [64, 64, 3], [64, 64.5], [64, True], [64, 0], "ab"],
    "data.mean": [0.5, [0.1, 0.2], [0.1, 0.2, "0.3"], [0.1, 0.2, float("nan")]],
    "data.std": [[0, 0, 0], [0.1, -0.2, 0.3], [True, 1, 1]],
    "data.workers": [-1, 1.5, True, "4"],
    "model.family": [3], "model.params": [3, []],
    "optim.optimizer": ["adam", 1], "optim.schedule": ["step", None],
    "optim.lr": ["0.01", 0, -0.1, float("inf"), float("nan"), True],
    "optim.momentum": [-0.1, 1.0, "0.9"], "optim.weight_decay": [-1e-4, "0"],
    "optim.nesterov": ["false", 0, 1], "optim.amp": ["false", 1], "optim.ema": ["true", 0],
    "optim.warmup_steps": [-1, 2.5, True], "optim.warmup_epochs": [-3, "1"],
    "optim.warmup_shape": ["cubic", "Linear", 2, True],
    "optim.min_lr_ratio": [-0.1, 1.1], "optim.flat_epochs": [-1, 1.5, True], "optim.final_constant_epochs": [-1, 1.5, True],
    "optim.epochs": [0, 2.5, -1, True, "3"], "optim.batch_size": [0, 2.0, True],
    "optim.grad_clip": [-1, float("nan")], "optim.ema_decay": [1.5, 1.0, -0.1],
    "eval.score_thr": [-0.1, 1.1, "0"], "eval.nms_iou": [-0.1, 1.5], "eval.max_det": [-1, 0, 10.0],
    "runtime.seed": [-1, 1.0], "runtime.device": ["", 0], "runtime.output_dir": ["", 1],
    "runtime.log_interval": [0, -1, 1.5], "runtime.eval_interval": [-1, 0.5, False],
}


def test_every_config_key_has_invalid_examples():
    keys = {f"{s.name}.{f.name}" for s in dataclasses.fields(Config) for f in dataclasses.fields(s.default_factory)}
    assert keys == set(INVALID_VALUES)


@pytest.mark.parametrize("key, value", [(k, v) for k, values in INVALID_VALUES.items() for v in values])
def test_config_errors_name_the_key(key, value):
    section, name = key.split(".")
    with pytest.raises(ValueError, match=re.escape(key)):
        config_from_dict({section: {name: value}})


def test_config_accepts_boundary_values_and_integers_for_numbers():
    cfg = config_from_dict({
        "optim": {"lr": 1, "warmup_epochs": 2, "min_lr_ratio": 0, "momentum": 0, "epochs": 1, "grad_clip": 0},
        "eval": {"score_thr": 0, "nms_iou": 1, "max_det": 1},
        "runtime": {"log_interval": 1, "eval_interval": 0},
        "data": {"workers": 0, "mean": [0, 0, 0], "std": [1, 1, 1], "train_ann": None},
    })
    assert cfg.optim.lr == 1.0 and isinstance(cfg.optim.lr, float) and cfg.data.std == (1.0, 1.0, 1.0)
    assert config_from_dict(cfg.to_dict()) == cfg  # the form stored in checkpoints
    assert config_from_dict(Config().to_dict()) == Config()


def test_config_dump_round_trip(toy_config_file, tmp_path):
    cfg = load_config(toy_config_file)
    cfg = dataclasses.replace(
        cfg, model=dataclasses.replace(cfg.model, params={**cfg.model.params, "nested": {"depth": [1, 2], "name": 'a"b'}})
    )
    path = tmp_path / "resolved.toml"
    path.write_text(dumps_config(cfg))
    assert load_config(path) == cfg
    json.dumps(cfg.to_dict())  # plain containers only


def test_registry_builds_families_and_rejects_unknown_or_duplicate_names():
    family = build("toy", {"num_boxes": 2}, num_classes=5)
    assert isinstance(family, Family) and family.train_transform is None
    assert family.model(torch.zeros(2, 3, 32, 32)).shape == (2, 2, 10)
    with pytest.raises(KeyError):
        build("no_such_family", {}, 1)
    with pytest.raises(ValueError):
        register("toy")(lambda cfg, n: family)
    register("toy")(toy_family.build_toy)  # re-registering the same builder is harmless


def test_lr_schedule_values():
    kw = dict(base_lr=1.0, total_steps=21, warmup_steps=4, min_lr_ratio=0.1)
    assert [lr_at_step(s, **kw) for s in range(4)] == [0.25, 0.5, 0.75, 1.0]
    assert lr_at_step(4, **kw) == pytest.approx(1.0)
    assert lr_at_step(12, **kw) == pytest.approx(0.55)
    assert lr_at_step(20, **kw) == pytest.approx(0.1)
    values = [lr_at_step(s, **kw) for s in range(4, 21)]
    assert all(a > b for a, b in zip(values, values[1:]))
    # no warm-up: starts at the base lr; constant schedule stays there
    assert lr_at_step(0, 0.2, 10, 0, 0.5) == pytest.approx(0.2)
    assert lr_at_step(9, 0.2, 10, 0, 0.5) == pytest.approx(0.1)
    assert lr_at_step(7, 0.2, 10, 2, 0.5, schedule="constant") == 0.2
    assert lr_at_step(0, 0.2, 1, 0, 0.5) == pytest.approx(0.2)  # single-step run
    quarter = lr_at_step(4, 1.0, 17, 0, 0.0)
    assert quarter == pytest.approx(0.5 * (1 + math.cos(math.pi / 4)))


def test_lr_schedule_constant_tail():
    kw = dict(base_lr=1.0, total_steps=30, warmup_steps=4, min_lr_ratio=0.1, final_constant_steps=6)
    assert [lr_at_step(s, **kw) for s in range(4)] == [0.25, 0.5, 0.75, 1.0]
    assert lr_at_step(4, **kw) == pytest.approx(1.0)
    assert lr_at_step(14, **kw) == pytest.approx(0.55)  # middle of the cosine over steps 4..24
    assert lr_at_step(23, **kw) > 0.1
    assert [lr_at_step(s, **kw) for s in range(24, 30)] == [pytest.approx(0.1)] * 6
    # very short runs: the tail starts inside the warm-up, or covers the whole run
    short = dict(base_lr=1.0, total_steps=6, warmup_steps=4, min_lr_ratio=0.1)
    for tail in (2, 3, 6):
        assert [lr_at_step(s, **short, final_constant_steps=tail) for s in range(6)] == pytest.approx(
            [0.25, 0.5, 0.75, 1.0, 0.1, 0.1]
        )


def test_lr_schedule_flat_part():
    # warm-up 0.004 * (step + 1) / 50, flat until 500, then 0.0002 + 0.0038 * cos^2(pi / 2 * (step - 500) / 499)
    expected = {0: 0.00008, 24: 0.002, 49: 0.004, 50: 0.004, 499: 0.004, 500: 0.004,
                625: 0.003441387, 749: 0.002105981, 750: 0.002094019, 999: 0.0002}
    kw = dict(base_lr=0.004, total_steps=1000, warmup_steps=50, min_lr_ratio=0.05)
    for step, lr in expected.items():
        assert lr_at_step(step, **kw, flat_steps=500) == pytest.approx(lr, abs=1e-9)
    # together with a constant tail: peak, cosine over steps 500..800, minimum
    both = dict(**kw, final_constant_steps=200, flat_steps=500)
    assert lr_at_step(500, **both) == 0.004 and lr_at_step(799, **both) > 0.0002
    assert lr_at_step(650, **both) == pytest.approx(0.0021)
    assert [lr_at_step(s, **both) for s in (800, 999)] == pytest.approx([0.0002] * 2)
    # the two parts may meet, and the flat part may cover the whole run
    meet = dict(**kw, final_constant_steps=500, flat_steps=500)
    assert [lr_at_step(s, **meet) for s in (499, 500)] == pytest.approx([0.004, 0.0002])
    assert lr_at_step(999, **kw, flat_steps=1000) == 0.004


@pytest.mark.parametrize("flat", [0, 30, 50])  # none, or one that ends within the warm-up
@pytest.mark.parametrize("tail", [0, 100])
def test_lr_schedule_without_flat_part(tail, flat):
    peak, low, warmup = 0.004, 0.0002, 50

    def expected(step):
        if step < warmup:
            return peak * (step + 1) / warmup
        if tail and step >= 900:
            return low
        length = 850 if tail else 949  # the minimum is reached at step 900, or at the last step 999
        return low + (peak - low) * math.cos(math.pi / 2 * (step - warmup) / length) ** 2

    assert expected(24) == pytest.approx(0.002) and expected(999) == pytest.approx(0.0002)
    assert not tail or expected(475) == pytest.approx(0.0021)  # half-way down
    kw = dict(base_lr=peak, total_steps=1000, warmup_steps=warmup, min_lr_ratio=0.05, final_constant_steps=tail)
    for step in (0, 1, 24, 49, 50, 51, 200, 475, 500, 700, 899, 900, 901, 998, 999):
        assert lr_at_step(step, **kw, flat_steps=flat) == pytest.approx(expected(step), abs=1e-12), step


def test_lr_schedule_quadratic_warmup():
    kw = dict(base_lr=1.0, total_steps=21, warmup_steps=4, min_lr_ratio=0.1)
    assert [lr_at_step(s, **kw, warmup_shape="quadratic") for s in range(4)] == [0.0625, 0.25, 0.5625, 1.0]
    assert [lr_at_step(s, **kw, warmup_shape="linear") for s in range(4)] == [0.25, 0.5, 0.75, 1.0]
    # Only the warm-up differs, with every schedule.
    for extra in ({}, {"schedule": "constant"}, {"final_constant_steps": 6}, {"flat_steps": 10}):
        for step in range(4, 21):
            assert lr_at_step(step, **kw, **extra, warmup_shape="quadratic") == lr_at_step(step, **kw, **extra)
        assert lr_at_step(1, **kw, **extra, warmup_shape="quadratic") == 0.25
    assert lr_at_step(0, 0.2, 10, 0, 0.5, warmup_shape="quadratic") == pytest.approx(0.2)  # no warm-up
    # The last warm-up step runs at the full rate, and the rate is the square of the linear fraction.
    assert lr_at_step(1999, 4e-4, 10**5, 2000, 0.5, warmup_shape="quadratic") == 4e-4
    assert lr_at_step(999, 4e-4, 10**5, 2000, 0.5, warmup_shape="quadratic") == pytest.approx(1e-4, rel=1e-12)
    cfg = config_from_dict({"optim": {"warmup_shape": "quadratic", "schedule": "constant", "warmup_epochs": 1.5}})
    assert cfg.optim.warmup_shape == "quadratic" and Config().optim.warmup_shape == "linear"


def test_lr_schedule_quadratic_warmup_flat_part_cosine_and_tail_together():
    """1000 steps: 100 of warm-up, the peak until step 400, half a cosine to half of it at step 900, then constant."""
    kw = dict(base_lr=0.004, total_steps=1000, warmup_steps=100, min_lr_ratio=0.5, final_constant_steps=100,
              flat_steps=400, warmup_shape="quadratic")

    def expected(step):
        if step < 100:
            return 0.004 * ((step + 1) / 100) ** 2
        if step < 400:
            return 0.004
        if step >= 900:
            return 0.002
        return 0.002 + 0.001 * (1 + math.cos(math.pi * (step - 400) / 500))

    for step in range(1000):
        assert lr_at_step(step, **kw) == pytest.approx(expected(step), rel=1e-12), step
    values = {step: lr_at_step(step, **kw) for step in (0, 49, 99, 100, 399, 400, 525, 650, 775, 899, 900, 999)}
    assert values == pytest.approx({
        0: 4e-7, 49: 0.001, 99: 0.004, 100: 0.004, 399: 0.004, 400: 0.004, 525: 0.003707107, 650: 0.003,
        775: 0.002292893, 899: 0.00200001974, 900: 0.002, 999: 0.002,
    }, rel=1e-6)
    assert values[99] == values[400] == 0.004 and values[900] == values[999] == 0.002


def _lr_before_the_warmup_shape(step, base_lr, total_steps, warmup_steps, min_lr_ratio, schedule, tail, flat):
    """The schedule as it was before ``optim.warmup_shape`` existed, operation for operation."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if schedule == "constant":
        return base_lr
    cosine_end = total_steps - tail if tail > 0 else total_steps - 1
    if tail > 0 and step >= cosine_end:
        return base_lr * min_lr_ratio
    cosine_start = max(warmup_steps, flat)
    if step < cosine_start:
        return base_lr
    span = max(cosine_end - cosine_start, 1)
    progress = min((step - cosine_start) / span, 1.0)
    min_lr = base_lr * min_lr_ratio
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
LINEAR_CONFIGS = sorted(
    path.name for path in CONFIG_DIR.glob("*.toml") if load_config(path).optim.warmup_shape == "linear"
)


def test_configs_of_the_families_without_a_quadratic_warmup():
    families = {name.split("_")[0] for name in LINEAR_CONFIGS}
    assert families == {"yolox", "rtmdet", "rtdetrv2", "dfine"} and len(LINEAR_CONFIGS) == 23
    assert all("warmup_shape" not in (CONFIG_DIR / name).read_text() for name in LINEAR_CONFIGS)


@pytest.mark.parametrize("name", LINEAR_CONFIGS)
def test_learning_rates_of_the_linear_configs_are_bit_for_bit_what_they_were(name):
    """Every warm-up step and every 61st step after it, on COCO train2017 or on the subset of the smoke runs."""
    cfg = load_config(CONFIG_DIR / name)
    optim = cfg.optim
    steps_per_epoch = (256 if cfg.data.train_subset else 118_287) // optim.batch_size
    total = steps_per_epoch * optim.epochs
    warmup = min(optim.warmup_steps or round(optim.warmup_epochs * steps_per_epoch), total)
    tail, flat = min(optim.final_constant_epochs * steps_per_epoch, total), optim.flat_epochs * steps_per_epoch
    assert warmup > 0
    steps = [*range(warmup + 2), *range(warmup + 2, total, 61), total - 1]
    for step in steps:
        before = _lr_before_the_warmup_shape(
            step, optim.lr, total, warmup, optim.min_lr_ratio, optim.schedule, tail, flat)
        now = lr_at_step(
            step, optim.lr, total, warmup, optim.min_lr_ratio, optim.schedule, tail, flat, optim.warmup_shape)
        assert now == before and math.copysign(1.0, now) == 1.0, step


def test_linear_warmup_keeps_its_order_of_operations():
    """The rate times ``step + 1``, then divided: dividing first would change the last bit of a third of the values."""
    values = [lr_at_step(step, 1e-4, 10**5, 2000, 0.05) for step in range(2000)]
    assert values == [1e-4 * (step + 1) / 2000 for step in range(2000)]
    assert sum(value != 1e-4 * ((step + 1) / 2000) for step, value in enumerate(values)) == 666


def test_flat_and_constant_epochs_may_fill_the_run():
    optim = config_from_dict({"optim": {"flat_epochs": 3, "final_constant_epochs": 1, "epochs": 4}}).optim
    assert (optim.flat_epochs, optim.final_constant_epochs) == (3, 1)
    # without a flat part the constant tail may be longer than the run
    assert config_from_dict({"optim": {"final_constant_epochs": 5, "epochs": 4}}).optim.final_constant_epochs == 5


def test_optimizer_param_groups():
    cfg = config_from_dict({"optim": {"optimizer": "sgd", "weight_decay": 0.01, "nesterov": True, "momentum": 0.8}})
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Flatten(), nn.LazyLinear(2), nn.LayerNorm(2))
    model(torch.zeros(1, 3, 5, 5))
    opt = build_optimizer(model, cfg.optim)
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.01 and no_decay["weight_decay"] == 0.0
    assert {id(p) for p in decay["params"]} == {id(model[0].weight), id(model[3].weight)}
    assert len(no_decay["params"]) == 6  # 2 biases + BN weight/bias + LN weight/bias
    assert decay["nesterov"] and decay["momentum"] == 0.8
    adamw = build_optimizer(model, config_from_dict({"optim": {"optimizer": "adamw", "lr": 0.003}}).optim)
    assert isinstance(adamw, torch.optim.AdamW) and adamw.param_groups[1]["weight_decay"] == 0.0


def test_ema_moves_towards_model():
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    ema = ModelEMA(model, decay=0.5)
    assert not ema.module.training and not any(p.requires_grad for p in ema.module.parameters())
    start = ema.module[0].weight.clone()
    with torch.no_grad():
        model[0].weight.add_(1.0)
        model[1].num_batches_tracked.fill_(9)
    ema.update(model)  # first update: d = min(0.5, 2 / 11)
    d = 2 / 11
    assert torch.allclose(ema.module[0].weight, d * start + (1 - d) * model[0].weight)
    assert ema.module[1].num_batches_tracked.item() == 9
    for _ in range(60):
        ema.update(model)
    assert torch.allclose(ema.module[0].weight, model[0].weight, atol=1e-5)


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    class_map = ClassMap((3, 7, 20), ("red", "green", "blue"))
    family = build("toy", {"num_boxes": 3}, class_map.num_classes)
    ema = ModelEMA(family.model, 0.9)
    with torch.no_grad():
        for p in ema.module.parameters():
            p.add_(0.5)
    optimizer = torch.optim.SGD(family.model.parameters(), lr=0.1, momentum=0.9)
    family.model(torch.randn(2, 3, 32, 32)).sum().backward()
    optimizer.step()
    path = tmp_path / "ckpt" / "test.pt"
    save_checkpoint(
        path, family="toy", model_cfg={"num_boxes": 3}, class_map=class_map, model=family.model,
        ema_model=ema.module, optimizer=optimizer, step=11, epoch=2, meta={"seed": 1, "config": Config().to_dict()},
    )
    assert not path.with_name("test.pt.tmp").exists()

    raw = read_checkpoint(path)
    assert set(raw) == {
        "format_version", "family", "model_cfg", "class_map", "model_state", "ema_state",
        "optimizer_state", "step", "epoch", "meta", "train_state",
    }
    assert raw["train_state"] is None  # only a training run stores one
    assert raw["format_version"] == 1 and raw["step"] == 11 and raw["epoch"] == 2
    assert raw["class_map"] == {"ids": [3, 7, 20], "names": ["red", "green", "blue"]}

    x = torch.randn(1, 3, 32, 32)
    loaded, loaded_map, _ = load_checkpoint(path)  # EMA weights by default
    assert loaded_map == class_map
    assert torch.equal(loaded.model.eval()(x), ema.module(x))
    loaded_raw, _, _ = load_checkpoint(path, use_ema=False)
    assert torch.equal(loaded_raw.model.eval()(x), family.model.eval()(x))
    for key, value in family.model.state_dict().items():
        assert torch.equal(loaded_raw.model.state_dict()[key], value)
    restored = torch.optim.SGD(loaded_raw.model.parameters(), lr=0.1, momentum=0.9)
    restored.load_state_dict(raw["optimizer_state"])

    raw["format_version"] = 2
    torch.save(raw, tmp_path / "future.pt")
    with pytest.raises(ValueError, match="format version"):
        read_checkpoint(tmp_path / "future.pt")


def test_checkpoint_refuses_pickled_objects(tmp_path):
    torch.save({"format_version": 1, "model": nn.Linear(1, 1)}, tmp_path / "module.pt")
    with pytest.raises(Exception):
        read_checkpoint(tmp_path / "module.pt")


def test_train_eval_predict_end_to_end(toy_config_file, coco_dirs, capsys):
    toy_family.EVENTS.clear()
    cfg = load_config(toy_config_file)
    summary = train(cfg)
    run = coco_dirs["root"] / "run"

    # 6 images, batch 2, 3 epochs
    assert summary["steps"] == 9 and math.isfinite(summary["final_loss"])
    assert set(summary["metrics"]) == set(METRIC_NAMES)
    assert all(math.isfinite(v) for v in summary["metrics"].values())

    # run directory contents
    assert load_config(run / "config.toml") == cfg
    meta = json.loads((run / "meta.json").read_text())
    for key in ("seed", "started", "ended", "duration_s", "python", "torch", "cuda", "device", "device_name", "git_commit"):
        assert key in meta
    assert meta["seed"] == 7 and meta["ended"] is not None and meta["duration_s"] > 0
    lines = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    steps = [line for line in lines if "loss" in line]
    evals = [line for line in lines if "eval" in line]
    assert [line["step"] for line in steps] == list(range(1, 10)) and len(evals) == 3
    for line in steps:
        assert {"step", "epoch", "lr", "loss", "box", "cls", "obj", "images_per_s"} <= set(line)
        assert math.isfinite(line["loss"])
    assert steps[0]["lr"] == pytest.approx(0.025) and steps[1]["lr"] == pytest.approx(0.05)
    assert steps[-1]["lr"] == pytest.approx(0.05 * cfg.optim.min_lr_ratio)
    assert [line["epoch"] for line in steps] == [0, 0, 0, 1, 1, 1, 2, 2, 2]

    # optional hooks
    events = toy_family.EVENTS
    assert ("transform_bind", 6) in events
    assert [e for e in events if e[0] == "criterion_epoch"] == [("criterion_epoch", e, 3) for e in range(3)]
    assert [e for e in events if e[0] == "transform_epoch"] == [("transform_epoch", e, 3) for e in range(3)]
    assert [e for e in events if e[0] == "criterion_step"] == [("criterion_step", s, 9) for s in range(9)]

    # checkpoints: weights changed from initialisation, EMA stored, config embedded
    assert (run / "best.pt").exists()
    ckpt = read_checkpoint(run / "last.pt")
    assert ckpt["step"] == 9 and ckpt["epoch"] == 3 and ckpt["family"] == "toy"
    assert ckpt["ema_state"] is not None and ckpt["class_map"]["ids"] == [3, 7, 20]
    assert ckpt["meta"]["config"] == cfg.to_dict()
    torch.manual_seed(cfg.runtime.seed)
    fresh = build("toy", cfg.model.params, 3).model.state_dict()
    assert any(not torch.equal(fresh[k], ckpt["model_state"][k]) for k in fresh if k.endswith("weight"))
    assert all(torch.isfinite(v).all() for v in ckpt["model_state"].values())

    # CLI eval reproduces the metrics of the last in-training evaluation
    capsys.readouterr()
    assert main(["eval", "--checkpoint", str(run / "last.pt"), "--config", str(toy_config_file)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["images"] == 6
    assert report["metrics"] == pytest.approx(summary["metrics"])

    # prediction on a file: boxes in original pixels, class ids mapped through the class map
    image_path = coco_dirs["val_images"] / "509.png"  # 50 x 120
    outputs = Predictor(run / "last.pt").predict([image_path], score_thr=0.0)
    assert len(outputs) == 1 and outputs[0]["width"] == 120 and outputs[0]["height"] == 50
    detections = outputs[0]["detections"]
    assert 1 <= len(detections) <= 4
    scores = [d["score"] for d in detections]
    assert scores == sorted(scores, reverse=True)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 <= x2 <= 120 and 0 <= y1 <= y2 <= 50
        assert d["category_id"] == (3, 7, 20)[d["class_index"]]
        assert d["name"] == ("red", "green", "blue")[d["class_index"]]

    out_json = coco_dirs["root"] / "pred.json"
    assert main(["predict", "--checkpoint", str(run / "last.pt"), "--image", str(image_path),
                 "--out", str(out_json), "--score-thr", "0.0"]) == 0
    assert json.loads(out_json.read_text()) == json.loads(json.dumps(outputs))


def test_train_cli_with_subsets_and_overrides(toy_config_file, coco_dirs, capsys):
    root = coco_dirs["root"]
    for split in ("train", "val"):
        assert main(["make-subset", "--ann", str(coco_dirs[f"{split}_ann"]), "--count", "4", "--seed", "3",
                     "--out", str(root / f"{split}_subset.json")]) == 0
    text = toy_config_file.read_text().replace(
        "workers = 0", f'workers = 0\ntrain_subset = "{root / "train_subset.json"}"\nval_subset = "{root / "val_subset.json"}"'
    )
    toy_config_file.write_text(text)
    capsys.readouterr()
    out_dir = root / "run_subset"
    assert main(["train", "--config", str(toy_config_file), "--device", "cpu", "--out", str(out_dir)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["output_dir"] == str(out_dir) and summary["steps"] == 6  # 4 images / batch 2 * 3 epochs
    assert json.loads((out_dir / "subset_train.json").read_text())["count"] == 4
    assert json.loads((out_dir / "subset_val.json").read_text())["source"] == "instances_val.json"
    meta = json.loads((out_dir / "meta.json").read_text())
    assert meta["subsets"]["train"] == {"source": "instances_train.json", "seed": 3, "count": 4}
    assert read_checkpoint(out_dir / "last.pt")["meta"]["subsets"]["val"]["count"] == 4

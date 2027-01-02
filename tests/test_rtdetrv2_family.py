"""RT-DETRv2 family builder, its use by the trainer and the shipped RT-DETRv2 configs."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from libretensor.cli import main
from libretensor.config import Config, DataConfig, OptimConfig, config_from_dict, load_config
from libretensor.inference import Predictor
from libretensor.models.registry import build
from libretensor.models.rtdetrv2.augment import AUG_DEFAULTS, Rtdetrv2TrainTransform
from libretensor.models.rtdetrv2.loss import CRITERION_DEFAULTS
from libretensor.models.rtdetrv2.network import NETWORK_DEFAULTS, Rtdetrv2Net
from libretensor.training import trainer
from libretensor.training.checkpoint import load_checkpoint, read_checkpoint
from libretensor.training.trainer import train

pytestmark = pytest.mark.usefixtures("one_thread")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
REFERENCE = "rtdetrv2_s_coco.toml"
SMOKE = "rtdetrv2_smoke_overfit.toml"

DEFAULTS = {
    "backbone_depth": 18, "backbone_variant": "d", "backbone_width": 64, "hidden_dim": 256, "ffn_dim": 1024, "num_heads": 8,
    "fusion_blocks": 3, "fusion_expansion": 0.5, "num_decoder_layers": 3, "num_queries": 300,
    "sampling_points": [4, 4, 4], "sampling": "bilinear",
    "dn_queries": 200, "dn_label_noise": 0.5, "dn_box_noise": 1.0,
    "cost_class": 2.0, "cost_l1": 5.0, "cost_giou": 2.0, "loss_class": 1.0, "loss_l1": 5.0, "loss_giou": 2.0,
    "backbone_lr_mult": 1.0,
    "final_epochs": 2, "photometric": True, "zoom_out": True, "zoom_out_max": 4.0, "iou_crop": True, "flip_prob": 0.5,
}
TINY = {
    "backbone_width": 8, "hidden_dim": 32, "ffn_dim": 48, "num_heads": 4, "fusion_blocks": 1,
    "num_decoder_layers": 2, "num_queries": 10, "sampling_points": [2, 3, 1], "dn_queries": 12,
}


def _build(params, num_classes=3):
    return build("rtdetrv2", params, num_classes)


def _parameter_count(params, num_classes=80):
    return sum(p.numel() for p in _build(params, num_classes).model.parameters())


# --- builder ------------------------------------------------------------------------------------


def test_default_of_every_key():
    parts = (NETWORK_DEFAULTS, CRITERION_DEFAULTS, {"backbone_lr_mult": 1.0}, AUG_DEFAULTS)
    assert {k: v for part in parts for k, v in part.items()} == DEFAULTS
    assert sum(len(part) for part in parts) == len(DEFAULTS)  # no key belongs to two parts


def test_builder_accepts_all_keys_and_rejects_unknown_ones():
    family = _build(DEFAULTS, 80)
    assert family.model_takes_targets is True
    assert sum(p.numel() for p in family.model.parameters()) == 19_675_496
    assert _parameter_count({}) == 19_675_496 and _parameter_count({}, 1) == 19_614_666
    with pytest.raises(ValueError, match=r"hiden_dim.*known: .*backbone_lr_mult.*hidden_dim.*zoom_out_max"):
        _build({"hiden_dim": 64})


def test_builder_passes_on_every_network_key():
    params = {
        "backbone_depth": 34, "backbone_variant": "a", "backbone_width": 10, "hidden_dim": 24, "ffn_dim": 20, "num_heads": 6,
        "fusion_blocks": 2, "fusion_expansion": 0.25, "num_decoder_layers": 1, "num_queries": 7,
        "sampling_points": [1, 2, 3], "sampling": "discrete", "dn_queries": 8, "dn_label_noise": 0.25, "dn_box_noise": 0.75,
    }
    assert set(params) == set(NETWORK_DEFAULTS)
    model = _build(params).model
    expected = Rtdetrv2Net(3, params)
    assert {k: v.shape for k, v in model.state_dict().items()} == {k: v.shape for k, v in expected.state_dict().items()}
    assert (model.num_queries, model.dn_queries, model.dn_label_noise, model.dn_box_noise) == (7, 8, 0.25, 0.75)
    attention = model.decoder.layers[0].cross_attention
    assert (attention.num_heads, attention.points, attention.mode) == (6, (1, 2, 3), "discrete")


def test_builder_passes_on_every_criterion_key():
    params = {"cost_class": 1.5, "cost_l1": 2.5, "cost_giou": 3.5, "loss_class": 4.5, "loss_l1": 5.5, "loss_giou": 6.5}
    assert set(params) == set(CRITERION_DEFAULTS)
    criterion = _build({**TINY, **params}).criterion
    assert tuple(criterion.cost_weights) == (1.5, 2.5, 3.5)
    assert (criterion.loss_class, criterion.loss_l1, criterion.loss_giou) == (4.5, 5.5, 6.5)
    assert criterion.num_classes == 3


def test_builder_passes_on_every_augmentation_key():
    params = {
        "final_epochs": 3, "photometric": False, "zoom_out": False, "zoom_out_max": 1.5, "iou_crop": False, "flip_prob": 0.125,
    }
    assert set(params) == set(AUG_DEFAULTS)
    transform = _build({**TINY, **params}).train_transform(DataConfig(input_size=(64, 96)))
    assert transform.input_size == (64, 96) and transform._flip.p == 0.125
    assert {k: getattr(transform, k) for k in params if k != "flip_prob"} == {
        k: v for k, v in params.items() if k != "flip_prob"}


@pytest.mark.parametrize("params", [
    {"backbone_variant": "b"}, {"backbone_width": 9}, {"backbone_width": 6}, {"hidden_dim": 250}, {"hidden_dim": 64.0},
    {"ffn_dim": 0}, {"num_heads": 0}, {"fusion_blocks": 0}, {"fusion_expansion": 1.5}, {"num_decoder_layers": 0},
    {"num_queries": "300"}, {"sampling_points": [4, 4]}, {"sampling_points": [4, 0, 4]}, {"sampling": "nearest"},
    {"dn_queries": -1}, {"dn_label_noise": 1.5}, {"dn_box_noise": 0}, {"dn_box_noise": 1.5},
    {"cost_class": -1.0}, {"cost_l1": "5"}, {"cost_giou": True}, {"loss_class": 0}, {"loss_l1": 0.0}, {"loss_giou": -2},
    {"backbone_lr_mult": 0.1}, {"backbone_lr_mult": True}, {"backbone_lr_mult": "1.0"},
    {"final_epochs": -1}, {"photometric": 1}, {"zoom_out": "true"}, {"zoom_out_max": 0.5}, {"iou_crop": 0}, {"flip_prob": 2},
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
    decayed = {f"{n}.weight" for n, m in model.named_modules() if isinstance(m, weighted)} - frozen
    assert len(groups[1e-4]) == len(set(groups[1e-4])) and set(groups[1e-4]) == decayed
    assert len(groups[0.0]) == len(set(groups[0.0]))
    assert set(groups[0.0]) == set(names.values()) - decayed - frozen


# --- shipped configs ----------------------------------------------------------------------------


def test_reference_config():
    cfg = load_config(CONFIG_DIR / REFERENCE)
    assert "has not been run" in " ".join((CONFIG_DIR / REFERENCE).read_text().split("[data]")[0].split())
    assert cfg.model.family == "rtdetrv2" and cfg.model.params == DEFAULTS
    assert cfg.data.input_size == (640, 640) and cfg.data.train_subset is None
    assert cfg.optim == OptimConfig(
        optimizer="adamw", lr=1e-4, batch_size=16, momentum=0.9, weight_decay=1e-4, warmup_steps=2000,
        schedule="constant", epochs=72, grad_clip=0.1, ema=True, ema_decay=0.9999, amp=False,
    )
    assert (cfg.eval.score_thr, cfg.eval.max_det) == (0.001, 300)


def test_smoke_config():
    cfg = load_config(CONFIG_DIR / SMOKE)
    assert cfg.model.family == "rtdetrv2"
    assert _parameter_count(cfg.model.params) == 5_002_168 and _parameter_count(cfg.model.params, 1) == 4_971_674
    assert {**DEFAULTS, **cfg.model.params} == {
        **DEFAULTS, "backbone_width": 32, "hidden_dim": 128, "ffn_dim": 512, "num_queries": 100, "dn_queries": 100,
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
        "model": {"family": "rtdetrv2", "params": {**TINY, "final_epochs": 0, **dict(params)}},
        "optim": {"optimizer": "adamw", "lr": 1e-3, "epochs": 3, "batch_size": 2, "warmup_steps": 2, "grad_clip": 0.1,
                  "schedule": "constant", "ema": True, **dict(optim)},
        "eval": {"score_thr": 0.001, "max_det": 300},
        "runtime": {"device": "cpu", "log_interval": 1, "eval_interval": 3, "output_dir": str(coco_dirs["root"] / "run"),
                    **runtime},
    })


def test_training_evaluation_prediction_and_checkpoint(coco_dirs, monkeypatch, capsys):
    """All augmentations on, both phases, non-square input; one of the images has no objects."""
    strong, calls = [], []
    forward = Rtdetrv2Net.forward

    def record(self, images, targets=None):
        raw = forward(self, images, targets)
        calls.append((self.training, None if targets is None else [len(t["labels"]) for t in targets], list(raw)))
        return raw

    class Transform(Rtdetrv2TrainTransform):
        def on_epoch_start(self, epoch, total_epochs):
            super().on_epoch_start(epoch, total_epochs)
            strong.append(self.strong)

    monkeypatch.setattr(Rtdetrv2Net, "forward", record)
    monkeypatch.setattr("libretensor.models.rtdetrv2.family.Rtdetrv2TrainTransform", Transform)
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
    for r in steps:
        parts = ("loss_vfl", "loss_l1", "loss_giou", "loss_aux", "loss_enc", "loss_dn")
        assert r["loss"] == pytest.approx(sum(r[k] for k in parts), rel=1e-5)
    assert any(r["loss_dn"] > 0 for r in steps)

    monkeypatch.undo()
    # Round trip: the rebuilt model holds the stored averaged weights and gives the same metrics.
    checkpoint = read_checkpoint(run / "last.pt")
    assert checkpoint["family"] == "rtdetrv2" and checkpoint["model_cfg"] == cfg.model.params
    for use_ema, key in ((True, "ema_state"), (False, "model_state")):
        family, class_map, _ = load_checkpoint(run / "last.pt", use_ema=use_ema)
        state = family.model.state_dict()
        assert state.keys() == checkpoint[key].keys()
        assert all(torch.equal(v, checkpoint[key][k]) for k, v in state.items())
    assert class_map.num_classes == 3
    assert main(["eval", "--checkpoint", str(run / "last.pt"), "--config", str(run / "config.toml")]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"] == pytest.approx(summary["metrics"], abs=1e-6)

    images = sorted(coco_dirs["val_images"].glob("*.png"))
    results = Predictor(run / "last.pt").predict(images, score_thr=0.0, max_det=7)
    assert len(results) == 6
    for result in results:
        assert 0 < len(result["detections"]) <= 7
        scores = [d["score"] for d in result["detections"]]
        assert scores == sorted(scores, reverse=True)
        for d in result["detections"]:
            x1, y1, x2, y2 = d["box"]
            assert 0 <= x1 < x2 <= result["width"] and 0 <= y1 < y2 <= result["height"]
            assert d["category_id"] in (3, 7, 20)


def test_training_is_reproducible(coco_dirs):
    states = []
    for name in ("a", "b"):
        train(_run_config(coco_dirs, optim={"epochs": 1}, eval_interval=0, output_dir=str(coco_dirs["root"] / name)))
        states.append(read_checkpoint(coco_dirs["root"] / name / "last.pt")["model_state"])
    assert all(torch.equal(v, states[1][k]) for k, v in states[0].items())


@pytest.mark.parametrize("params", [{"dn_queries": 0}, {"sampling": "discrete", "backbone_variant": "a"}, {"num_queries": 1}],
                         ids=str)
def test_training_of_other_variants(coco_dirs, params):
    summary = train(_run_config(coco_dirs, params=params, optim={"epochs": 2}, eval_interval=2))
    assert summary["steps"] == 6 and math.isfinite(summary["final_loss"])
    log = (coco_dirs["root"] / "run" / "log.jsonl").read_text().splitlines()
    dn = [json.loads(line).get("loss_dn", 0.0) for line in log]
    assert any(dn) == ("dn_queries" not in params)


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

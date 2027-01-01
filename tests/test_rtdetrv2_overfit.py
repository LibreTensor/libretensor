"""End to end on the CPU: a tiny RT-DETRv2 learns a few synthetic images through the real trainer,
then the ``eval``, ``predict`` and ``export-onnx`` commands run on its checkpoint.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from helpers import (
    SCENE_COLOURS, SCENES, assert_every_object_found_and_ranked_first, scene_paths, write_scenes,
)
from libretensor.cli import main
from libretensor.config import config_from_dict
from libretensor.inference import Predictor
from libretensor.training.trainer import train

REPEATS = 6  # listings per image: more steps per epoch, fewer checkpoints to write
NUM_QUERIES = 30


@pytest.fixture(scope="module")
def trained(tmp_path_factory, one_thread):
    """``(directory with the images, run directory, training summary)`` of the one training run."""
    root = tmp_path_factory.mktemp("rtdetrv2_overfit")
    data, run_dir = str(root), root / "run"
    ann_file = str(write_scenes(root, REPEATS))
    summary = train(config_from_dict({
        "data": {"train_ann": ann_file, "train_images": data, "val_ann": ann_file, "val_images": data,
                 "input_size": [64, 64], "workers": 0},
        "model": {"family": "rtdetrv2", "params": {
            "backbone_width": 16, "hidden_dim": 64, "ffn_dim": 128, "num_heads": 4, "fusion_blocks": 1,
            "num_queries": NUM_QUERIES, "dn_queries": 20,
            "photometric": False, "zoom_out": False, "iou_crop": False, "flip_prob": 0.0, "final_epochs": 0,
        }},
        "optim": {"optimizer": "adamw", "lr": 0.002, "batch_size": 8, "epochs": 50, "warmup_epochs": 1,
                  "weight_decay": 1e-4, "grad_clip": 0.1, "ema": True},
        "runtime": {"seed": 0, "device": "cpu", "log_interval": 1, "eval_interval": 0, "output_dir": str(run_dir)},
    }))
    return root, run_dir, summary


def test_overfits_synthetic_rectangles(trained):
    root, run_dir, summary = trained
    records = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    assert len(records) == summary["steps"] == 300
    values = [record["loss"] for record in records]
    assert np.mean(values[-10:]) < 0.25 * np.mean(values[:10])
    # The default thresholds of predict: score 0.25, at most 100 detections.
    assert_every_object_found_and_ranked_first(Predictor(run_dir / "last.pt").predict(scene_paths(root)))


def test_eval_command(trained, capsys):
    _, run_dir, _ = trained
    assert main(["eval", "--checkpoint", str(run_dir / "last.pt"), "--config", str(run_dir / "config.toml")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["images"] == len(SCENES) * REPEATS
    assert report["metrics"]["AP"] > 0.9
    assert report["metrics"]["AP50"] > 0.95


def test_predict_command(trained, tmp_path):
    root, run_dir, _ = trained
    out = tmp_path / "predictions.json"
    args = ["predict", "--checkpoint", str(run_dir / "last.pt"), "--out", str(out), "--image", *scene_paths(root)]
    assert main(args) == 0
    results = json.loads(out.read_text())
    assert [(r["height"], r["width"]) for r in results] == [size for size, _ in SCENES]
    assert_every_object_found_and_ranked_first(results)


def test_export_onnx_command(trained, tmp_path, capfd):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    _, run_dir, _ = trained
    out = tmp_path / "model.onnx"
    args = ["export-onnx", "--checkpoint", str(run_dir / "last.pt"), "--out", str(out), "--tolerance", "1e-4"]
    assert main(args) == 0, capfd.readouterr()
    stdout = capfd.readouterr().out
    report = json.loads(stdout[stdout.index("{"):])
    assert out.stat().st_size > 0
    assert report["input_shape"] == [1, 3, 64, 64]
    assert report["output_shapes"] == [[1, NUM_QUERIES, len(SCENE_COLOURS)], [1, NUM_QUERIES, 4]]
    assert report["max_abs_diff"] <= 1e-4

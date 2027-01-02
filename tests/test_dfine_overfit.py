"""End to end on the CPU: a tiny D-FINE learns a few synthetic images through the real trainer,
then the ``eval``, ``predict`` and ``export-onnx`` commands run on its checkpoint.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from helpers import (
    SCENE_COLOURS, SCENES, assert_every_object_found_and_ranked_first, scene_paths, write_scenes,
)
from libretensor.cli import main
from libretensor.config import config_from_dict
from libretensor.inference import Predictor
from libretensor.training.checkpoint import read_checkpoint
from libretensor.training.trainer import train

REPEATS = 6  # listings per image: more steps per epoch, fewer checkpoints to write
NUM_QUERIES = 30
EPOCHS = 70
LEVELS = {3: {}, 2: {"feature_levels": 2, "sampling_points": [6, 6]}}


@pytest.fixture(scope="module", params=list(LEVELS), ids=lambda levels: f"{levels} levels")
def trained(request, tmp_path_factory, one_thread):
    """``(directory with the images, run directory, training summary)`` of the one training run per variant."""
    root = tmp_path_factory.mktemp("dfine_overfit")
    data, run_dir = str(root), root / "run"
    ann_file = str(write_scenes(root, REPEATS))
    summary = train(config_from_dict({
        "data": {"train_ann": ann_file, "train_images": data, "val_ann": ann_file, "val_images": data,
                 "input_size": [64, 64], "workers": 0},
        "model": {"family": "dfine", "params": {
            "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4,
            "gelan_dim": 16, "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8, **LEVELS[request.param],
            "num_queries": NUM_QUERIES, "dn_queries": 20,
            "photometric": False, "zoom_out": False, "iou_crop": False, "flip_prob": 0.0, "final_epochs": 0,
        }},
        "optim": {"optimizer": "adamw", "lr": 0.002, "batch_size": 8, "epochs": EPOCHS, "warmup_epochs": 1,
                  "weight_decay": 1e-4, "grad_clip": 0.1, "ema": True},
        "runtime": {"seed": 0, "device": "cpu", "log_interval": 1, "eval_interval": 0, "output_dir": str(run_dir)},
    }))
    return root, run_dir, summary


def test_overfits_synthetic_rectangles(trained):
    root, run_dir, summary = trained
    records = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    assert len(records) == summary["steps"] == 6 * EPOCHS
    values = [record["loss"] for record in records]
    assert np.mean(values[-10:]) < 0.25 * np.mean(values[:10])
    # No term was ever replaced; the distillation is zero at the first step only.
    assert all(record["num_nan"] == 0 for record in records)
    assert records[0]["loss_ddf"] == 0
    assert all(0 < record["loss_ddf"] < 10 for record in records[5:])
    assert all(record["num_gt"] <= record["num_union"] <= 4 * record["num_gt"] for record in records)
    assert np.mean([r["num_union"] / r["num_gt"] for r in records[-10:]]) < np.mean(
        [r["num_union"] / r["num_gt"] for r in records[:10]])  # the sets come to agree on their matches
    # The default thresholds of predict: score 0.25, at most 100 detections.
    assert_every_object_found_and_ranked_first(Predictor(run_dir / "last.pt").predict(scene_paths(root)))


def test_decoded_boxes_refine_the_initial_boxes(trained):
    """The edge distributions move the first box of a noised query towards its object.

    Means over the last ten epochs of the logged mean IoU with the ground truth, of the box that the
    first layer gives and of the box that the last layer decodes.
    """
    _, run_dir, _ = trained
    records = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    keys = ("iou_pre", "iou_last", "iou_dn_pre", "iou_dn_last")
    assert all(0 <= record[key] <= 1 for record in records for key in keys)
    pre, last, dn_pre, dn_last = (np.mean([record[key] for record in records[-60:]]) for key in keys)
    assert dn_last > dn_pre + 0.02  # 0.05 with three levels, 0.11 with two
    # The selection alone already solves these images, so the ordinary queries leave nothing to refine.
    assert last > pre - 1e-3 and last > 0.9
    assert np.mean([record["iou_last"] for record in records[:10]]) < 0.3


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
    levels = read_checkpoint(run_dir / "last.pt")["model_cfg"].get("feature_levels", 3)
    queries = {3: NUM_QUERIES, 2: 20}[levels]  # two levels give 20 tokens, fewer than the queries asked for
    assert report["output_shapes"] == [[1, queries, len(SCENE_COLOURS)], [1, queries, 4]]
    assert report["max_abs_diff"] <= 1e-4

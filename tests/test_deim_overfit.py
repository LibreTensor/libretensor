"""End to end on the CPU: a tiny DEIM model learns a few synthetic images through the real trainer,
then the ``eval``, ``predict`` and ``export-onnx`` commands run on its checkpoint.

The settings are those of the same test of D-FINE, with SiLU on the decoder side and the
matchability-aware loss; mosaic and mixup are off, as every other augmentation is.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from helpers import (
    SCENE_COLOURS, SCENES, assert_every_object_found_and_ranked_first, scene_paths, write_scenes,
)
from libretensor.boxes import pairwise_iou
from libretensor.cli import main
from libretensor.config import config_from_dict
from libretensor.inference import Predictor
from libretensor.training.checkpoint import read_checkpoint
from libretensor.training.trainer import train

REPEATS = 6  # listings per image: more steps per epoch, fewer checkpoints to write
NUM_QUERIES = 30
EPOCHS = 70


@pytest.fixture(scope="module")
def trained(tmp_path_factory, one_thread):
    """``(directory with the images, run directory, training summary)`` of the one training run."""
    root = tmp_path_factory.mktemp("deim_overfit")
    data, run_dir = str(root), root / "run"
    ann_file = str(write_scenes(root, REPEATS))
    summary = train(config_from_dict({
        "data": {"train_ann": ann_file, "train_images": data, "val_ann": ann_file, "val_images": data,
                 "input_size": [64, 64], "workers": 0},
        "model": {"family": "deim", "params": {
            "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4,
            "gelan_dim": 16, "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8,
            "num_queries": NUM_QUERIES, "dn_queries": 20,
            "decoder_activation": "silu", "class_loss": "mal", "mal_gamma": 1.5,
            "photometric": False, "zoom_out": False, "iou_crop": False, "flip_prob": 0.0, "final_epochs": 0,
            "mosaic_prob": 0.0, "mixup_prob": 0.0, "aug_warmup_epochs": 0, "dense_stop_epoch": 0,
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
    assert all("loss_mal" in record and "loss_vfl" not in record for record in records)
    print(f"loss: first ten steps {np.mean(values[:10]):.4f}, last ten {np.mean(values[-10:]):.4f}")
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
    """Means over the last ten epochs of the logged mean IoU with the ground truth, first and last box."""
    _, run_dir, _ = trained
    records = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    keys = ("iou_pre", "iou_last", "iou_dn_pre", "iou_dn_last")
    assert all(0 <= record[key] <= 1 for record in records for key in keys)
    pre, last, dn_pre, dn_last = (np.mean([record[key] for record in records[-60:]]) for key in keys)
    print(f"mean IoU: first box {pre:.4f}, last {last:.4f}; denoising slots: first {dn_pre:.4f}, last {dn_last:.4f}")
    assert dn_last > dn_pre + 0.02
    assert last > pre - 1e-3 and last > 0.9
    assert np.mean([record["iou_last"] for record in records[:10]]) < 0.3


def test_scores_follow_the_overlap(trained):
    """This loss asks for the score ``IoU^1.5`` of a matched query: the best detection scores below its IoU."""
    root, run_dir, _ = trained
    results = Predictor(run_dir / "last.pt").predict(scene_paths(root), score_thr=0.0)
    scores, overlaps = [], []
    for result, (_, objects) in zip(results, SCENES, strict=True):
        detections = result["detections"]
        iou = pairwise_iou(
            torch.tensor([box for _, box in objects], dtype=torch.float32), torch.tensor([d["box"] for d in detections])
        )
        for row, (category, _) in zip(iou, objects):
            same = torch.tensor([d["category_id"] == category for d in detections])
            best = int(torch.where(same, torch.tensor([d["score"] for d in detections]), -torch.ones(())).argmax())
            scores.append(detections[best]["score"])
            overlaps.append(float(row[best]))
    print(f"best detection per object: mean score {np.mean(scores):.4f}, mean IoU {np.mean(overlaps):.4f}, "
          f"mean IoU^1.5 {np.mean(np.array(overlaps) ** 1.5):.4f}")
    assert np.mean(overlaps) > 0.9
    assert np.mean(scores) < np.mean(overlaps) + 0.05


def test_eval_command(trained, capsys):
    _, run_dir, _ = trained
    assert main(["eval", "--checkpoint", str(run_dir / "last.pt"), "--config", str(run_dir / "config.toml")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["images"] == len(SCENES) * REPEATS
    print(f"AP {report['metrics']['AP']:.4f}, AP50 {report['metrics']['AP50']:.4f}")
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
    checkpoint = read_checkpoint(run_dir / "last.pt")
    assert checkpoint["family"] == "deim"
    assert report["output_shapes"] == [[1, NUM_QUERIES, len(SCENE_COLOURS)], [1, NUM_QUERIES, 4]]
    print(f"largest difference to the exported graph: {report['max_abs_diff']:.2e}")
    assert report["max_abs_diff"] <= 1e-4

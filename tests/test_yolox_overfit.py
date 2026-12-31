"""End to end: a tiny YOLOX learns a handful of synthetic images through the real trainer."""

from __future__ import annotations

import json

import numpy as np

from helpers import assert_every_object_found_and_ranked_first, scene_paths, write_scenes
from libretensor.config import config_from_dict
from libretensor.inference import Predictor
from libretensor.training.trainer import train

REPEATS = 4  # every image is listed this often: more steps per epoch, fewer checkpoints to write


def test_overfits_synthetic_rectangles(tmp_path, one_thread):
    ann_file = write_scenes(tmp_path, REPEATS)
    run_dir = tmp_path / "run"
    summary = train(config_from_dict({
        "data": {"train_ann": str(ann_file), "train_images": str(tmp_path), "input_size": [64, 64], "workers": 0},
        "model": {"family": "yolox", "params": {
            "depth_factor": 0.1, "width_factor": 0.125,  # one ResUnit per stage, 8 to 128 channels
            "mosaic": False, "color_jitter": False, "final_epochs": 0, "l1_from_start": True,
        }},
        "optim": {"optimizer": "adamw", "lr": 0.005, "batch_size": 4, "epochs": 60, "warmup_epochs": 1, "ema": True},
        "runtime": {"seed": 0, "device": "cpu", "log_interval": 1, "eval_interval": 0, "output_dir": str(run_dir)},
    }))

    losses = [json.loads(line)["loss"] for line in (run_dir / "log.jsonl").read_text().splitlines()]
    assert len(losses) == summary["steps"] == 480
    assert np.mean(losses[-10:]) < 0.25 * np.mean(losses[:10])

    results = Predictor(run_dir / "last.pt").predict(scene_paths(tmp_path), score_thr=0.25, nms_iou=0.45)
    assert_every_object_found_and_ranked_first(results)

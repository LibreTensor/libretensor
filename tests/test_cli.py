"""Command line, prediction and export."""

from __future__ import annotations

import json

import pytest
import torch
from PIL import Image

from libretensor import export, inference
from libretensor.cli import main
from libretensor.config import load_config
from libretensor.inference import Predictor
from libretensor.training.trainer import train


@pytest.fixture()
def checkpoint(toy_config_file, coco_dirs):
    """A toy checkpoint whose [eval] settings differ from the prediction defaults."""
    text = toy_config_file.read_text().replace("epochs = 3", "epochs = 1").replace("eval_interval = 1", "eval_interval = 0")
    toy_config_file.write_text(text.replace("score_thr = 0.0", "score_thr = 0.0\nnms_iou = 0.65\nmax_det = 50"))
    train(load_config(toy_config_file))
    return coco_dirs["root"] / "run" / "last.pt"


@pytest.fixture()
def red_image(tmp_path):
    path = tmp_path / "red.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(path)
    return path


@pytest.fixture()
def calls(monkeypatch):
    """Thresholds passed to postprocess and images passed to the model by ``predict``."""
    recorded = {"thresholds": [], "images": []}
    real_load = inference.load_checkpoint

    def load(*args, **kwargs):
        family, class_map, ckpt = real_load(*args, **kwargs)
        family.model.register_forward_pre_hook(lambda _, inputs: recorded["images"].append(inputs[0].clone()))

        def postprocess(raw, score_thr, nms_iou, max_det):
            recorded["thresholds"].append((score_thr, nms_iou, max_det))
            # one normal box, one zero-size box
            return [{"boxes": torch.tensor([[1.0, 2.0, 30.0, 40.0], [5.0, 5.0, 5.0, 5.0]]),
                     "scores": torch.tensor([0.9, 0.8]), "labels": torch.tensor([1, 1])}]

        family.postprocess = postprocess
        return family, class_map, ckpt

    monkeypatch.setattr(inference, "load_checkpoint", load)
    return recorded


def test_predict_defaults_and_options(checkpoint, red_image, calls, capsys):
    base = ["predict", "--checkpoint", str(checkpoint), "--image", str(red_image)]
    assert main(base) == 0
    Predictor(checkpoint).predict([red_image])
    assert calls["thresholds"] == [(0.25, 0.45, 100)] * 2  # not the checkpoint's 0.0 / 0.65 / 50
    assert main([*base, "--score-thr", "0", "--nms-iou", "0.7", "--max-det", "5"]) == 0
    assert calls["thresholds"][-1] == (0.0, 0.7, 5)


def test_predict_feeds_rgb_drops_empty_boxes_and_creates_the_output_directory(checkpoint, red_image, calls, tmp_path):
    out = tmp_path / "new" / "dir" / "pred.json"
    assert main(["predict", "--checkpoint", str(checkpoint), "--image", str(red_image), "--out", str(out)]) == 0
    detections = json.loads(out.read_text())[0]["detections"]
    assert [d["box"] for d in detections] == [[1.0, 2.0, 30.0, 40.0]]
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    expected = (torch.tensor([1.0, 0.0, 0.0]) - mean) / std
    assert torch.allclose(calls["images"][0][0, :, 10, 10], expected, atol=1e-5)


@pytest.mark.parametrize(
    "key, old, new, shown",
    [
        ("input_size", "input_size = [64, 64]", "input_size = [32, 64]", ("[32, 64]", "[64, 64]")),
        ("mean", "workers = 0", "workers = 0\nmean = [0.5, 0.5, 0.5]", ("[0.5, 0.5, 0.5]", "[0.485, 0.456, 0.406]")),
        ("std", "workers = 0", "workers = 0\nstd = [1.0, 1.0, 1.0]", ("[1.0, 1.0, 1.0]", "[0.229, 0.224, 0.225]")),
    ],
)
def test_eval_refuses_other_preprocessing_than_the_checkpoint(checkpoint, toy_config_file, key, old, new, shown):
    args = ["eval", "--checkpoint", str(checkpoint), "--config", str(toy_config_file)]
    assert main(args) == 0
    toy_config_file.write_text(toy_config_file.read_text().replace(old, new))
    with pytest.raises(SystemExit) as error:
        main(args)
    message = str(error.value)
    assert f"data.{key}" in message and all(value in message for value in shown)


def test_predict_maps_boxes_back_to_original_frame(checkpoint, tmp_path):
    predictor = Predictor(checkpoint)
    predictor.family.postprocess = lambda raw, *_: [
        {"boxes": torch.tensor([[0.0, 0.0, 64.0, 64.0], [16.0, 8.0, 32.0, 16.0]]),
         "scores": torch.tensor([0.9, 0.8]), "labels": torch.tensor([2, 0])}
    ]
    path = tmp_path / "wide.png"
    Image.new("RGB", (200, 100)).save(path)  # scale 64 / 200
    detections = predictor.predict([path])[0]["detections"]
    assert detections[0]["box"] == pytest.approx([0.0, 0.0, 200.0, 100.0])  # clipped to the image
    assert detections[1]["box"] == pytest.approx([50.0, 25.0, 100.0, 50.0])
    assert [d["category_id"] for d in detections] == [20, 3]


def test_train_overwrite_flag(checkpoint, toy_config_file, capsys):
    with pytest.raises(SystemExit, match="--overwrite"):
        main(["train", "--config", str(toy_config_file)])
    assert main(["train", "--config", str(toy_config_file), "--overwrite"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["steps"] > 0   # the summary stays the only thing on stdout
    assert "loss " in captured.err


def test_exported_onnx_model_matches_pytorch(checkpoint, tmp_path, capsys):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    out = tmp_path / "export" / "toy.onnx"
    assert main(["export-onnx", "--checkpoint", str(checkpoint), "--out", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert out.exists() and report["input_shape"] == [1, 3, 64, 64]
    assert report["output_shapes"] == [[1, 4, 8]] and report["max_abs_diff"] < 1e-3
    assert "reordered_rows" not in report  # only for families that align their outputs


@pytest.mark.parametrize("error, code", [(0.0, 0), (0.5, 1)])
def test_export_compares_the_aligned_outputs(checkpoint, tmp_path, monkeypatch, capsys, error, code):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    real_load = export.load_checkpoint
    calls = []

    def align(reference, other):
        calls.append((reference, other))
        return [reference[0] + error], 3

    def load(*args):
        family, class_map, ckpt = real_load(*args)
        family.align_raw = align
        return family, class_map, ckpt

    monkeypatch.setattr(export, "load_checkpoint", load)
    assert main(["export-onnx", "--checkpoint", str(checkpoint), "--out", str(tmp_path / "toy.onnx")]) == code
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["reordered_rows"] == 3 and report["max_abs_diff"] == pytest.approx(error, abs=1e-5)
    assert ("near-tie" in captured.err) == bool(code)
    [(reference, other)] = calls
    assert [t.shape for t in reference] == [t.shape for t in other] == [(1, 4, 8)]


@pytest.mark.parametrize(
    "difference, options, code",
    [(9e-4, [], 0), (2e-3, [], 1), (2e-3, ["--tolerance", "0.01"], 0), (1e-5, ["--tolerance", "1e-6"], 1), (float("nan"), [], 1)],
)
def test_export_exit_code_follows_the_tolerance(monkeypatch, capsys, difference, options, code):
    monkeypatch.setattr("libretensor.export.export_onnx", lambda *_: {"path": "x.onnx", "max_abs_diff": difference})
    assert main(["export-onnx", "--checkpoint", "x.pt", "--out", "x.onnx", *options]) == code
    captured = capsys.readouterr()
    assert "max_abs_diff" in captured.out
    assert ("parity check failed" in captured.err) == bool(code)

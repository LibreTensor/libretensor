"""Scores and limits of the YOLOX postprocessing."""

from __future__ import annotations

import torch

from libretensor.models.yolox import postprocess as post_module
from libretensor.models.yolox.postprocess import yolox_postprocess

LOW = -20.0
CELL = (0.5, 0.5, 0.0, 0.0)  # raw box of the cell itself


def blank(batch=1, classes=2, size=(64, 96)):
    raw = tuple(torch.zeros(batch, 5 + classes, size[0] // s, size[1] // s) for s in (8, 16, 32))
    for out in raw:
        out[:, :2] = 0.5
        out[:, 4:] = LOW
    return raw


def put(raw, level, cell, box_raw, obj, cls, image=0):
    i, j = cell
    raw[level][image, :, j, i] = torch.tensor([*box_raw, obj, *cls], dtype=torch.float32)


def test_untrained_scores_are_below_the_evaluation_threshold():
    raw = tuple(torch.full((2, 7, n, n), -4.595120) for n in (8, 4, 2))  # untrained: score 0.01 * 0.01
    results = yolox_postprocess(raw, 0.001, 0.65, 100)
    assert len(results) == 2
    for result in results:
        assert result["boxes"].shape == (0, 4) and result["boxes"].dtype == torch.float32
        assert result["scores"].shape == (0,) and result["scores"].dtype == torch.float32
        assert result["labels"].shape == (0,) and result["labels"].dtype == torch.int64


def test_decoding_score_label_and_order_on_a_non_square_input():
    raw = blank()
    put(raw, 0, (11, 7), CELL, 1.0, (LOW, 2.0))  # last cell: (88, 56, 96, 64)
    put(raw, 1, (3, 0), (0.25, 0.75, 0.693147, -0.693147), 3.0, (4.0, LOW))
    result = yolox_postprocess(raw, 0.25, 0.45, 100)[0]
    torch.testing.assert_close(
        result["boxes"], torch.tensor([[36.0, 8, 68, 16], [88, 56, 96, 64]]), atol=1e-4, rtol=0
    )
    expected = torch.tensor([3.0, 1.0]).sigmoid() * torch.tensor([4.0, 2.0]).sigmoid()
    torch.testing.assert_close(result["scores"], expected)
    assert result["labels"].tolist() == [0, 1]


def test_pre_nms_limit_keeps_highest_scores_with_ties_by_flat_index(monkeypatch):
    assert post_module.PRE_NMS_TOPK == 1000
    monkeypatch.setattr(post_module, "PRE_NMS_TOPK", 3)
    raw = blank()
    for i, logit in enumerate((1.0, 1.0, 1.0, 4.0, 1.0)):
        put(raw, 0, (2 * i, 0), CELL, 10.0, (logit, LOW))
    result = yolox_postprocess(raw, 0.25, 0.5, 100)[0]
    assert result["boxes"][:, 0].tolist() == [48.0, 0.0, 16.0]

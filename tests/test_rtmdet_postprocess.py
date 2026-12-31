"""Scores and limits of the RTMDet postprocessing."""

from __future__ import annotations

import torch

from libretensor.models.rtmdet import postprocess as post_module
from libretensor.models.rtmdet.postprocess import rtmdet_postprocess

LOW = -20.0
CELL = (0.5, 0.5, 0.0, 0.0)  # raw box of the cell itself


def blank(batch=1, classes=2, size=(64, 96)):
    raw = tuple(torch.full((batch, 4 + classes, size[0] // s, size[1] // s), LOW) for s in (8, 16, 32))
    for out in raw:
        out[:, :2] = 0.5
        out[:, 2:4] = 0.0
    return raw


def put(raw, level, cell, box_raw, cls, image=0):
    i, j = cell
    raw[level][image, :, j, i] = torch.tensor([*box_raw, *cls], dtype=torch.float32)


def test_decoding_score_label_and_order_on_a_non_square_input():
    raw = blank()
    put(raw, 0, (11, 7), CELL, (LOW, 2.0))  # last cell: (88, 56, 96, 64)
    put(raw, 1, (3, 0), (0.25, 0.75, 0.693147, -0.693147), (4.0, LOW))  # 32 x 8 at (52, 12)
    put(raw, 2, (0, 1), CELL, (LOW, 3.0))
    result = rtmdet_postprocess(raw, 0.25, 0.45, 100)[0]
    want = torch.tensor([[36.0, 8, 68, 16], [0, 32, 32, 64], [88, 56, 96, 64]])
    torch.testing.assert_close(result["boxes"], want, atol=1e-4, rtol=0)
    torch.testing.assert_close(result["scores"], torch.tensor([4.0, 3.0, 2.0]).sigmoid())
    assert result["labels"].tolist() == [0, 1, 1]
    assert result["labels"].dtype == torch.int64


def test_pre_nms_limit_keeps_highest_scores_with_ties_by_flat_index(monkeypatch):
    assert post_module.PRE_NMS_TOPK == 3000
    monkeypatch.setattr(post_module, "PRE_NMS_TOPK", 3)
    raw = blank()
    for i, value in enumerate((1.0, 1.0, 1.0, 4.0, 1.0)):
        put(raw, 0, (2 * i, 0), CELL, (value, LOW))
    result = rtmdet_postprocess(raw, 0.25, 0.5, 100)[0]
    assert result["boxes"][:, 0].tolist() == [48.0, 0.0, 16.0]


def test_untrained_scores_fill_max_det_at_the_evaluation_threshold():
    raw = blank(classes=80, size=(320, 320))
    for out in raw:
        out[:, 4:] = -4.595120  # probability 0.01
    result = rtmdet_postprocess(raw, 0.001, 0.65, 300)[0]
    assert result["boxes"].shape == (300, 4)
    torch.testing.assert_close(result["scores"], torch.full((300,), 0.01), atol=1e-6, rtol=0)

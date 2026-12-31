"""Postprocessing shared by the dense detectors."""

from __future__ import annotations

import pytest
import torch

from libretensor.models.postprocess import dense_postprocess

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


def postprocess(raw, score_thr, nms_iou, max_det, topk=1000):
    """Detections with the plain class probability as score."""
    return dense_postprocess(raw, lambda flat: flat[:, 4:].sigmoid(), score_thr, nms_iou, max_det, topk)


def test_empty_result_keeps_shapes_and_types():
    results = postprocess(blank(batch=2), 0.001, 0.65, 100)
    assert len(results) == 2
    for result in results:
        assert result["boxes"].shape == (0, 4) and result["boxes"].dtype == torch.float32
        assert result["scores"].shape == (0,) and result["scores"].dtype == torch.float32
        assert result["labels"].shape == (0,) and result["labels"].dtype == torch.int64


def test_threshold_is_strict():
    raw = blank()
    put(raw, 0, (1, 1), CELL, (0.0, LOW))  # score exactly 0.5
    assert len(postprocess(raw, 0.5, 0.5, 10)[0]["scores"]) == 0
    assert len(postprocess(raw, 0.4999, 0.5, 10)[0]["scores"]) == 1


def test_nms_is_class_aware_and_one_anchor_may_give_several_classes():
    raw = blank()
    put(raw, 0, (2, 2), CELL, (3.0, 2.0))
    put(raw, 0, (3, 2), (-0.5, 0.5, 0.0, 0.0), (1.0, LOW))  # same box as its left neighbour
    result = postprocess(raw, 0.25, 0.5, 100)[0]
    assert result["labels"].tolist() == [0, 1]  # the weaker class-0 duplicate is gone
    assert torch.equal(result["boxes"][0], result["boxes"][1])


def test_nms_threshold_is_used():
    raw = blank()
    put(raw, 0, (2, 2), CELL, (3.0, LOW))
    put(raw, 0, (3, 2), (0.0, 0.5, 0.0, 0.0), (1.0, LOW))  # shifted by half a cell: IoU 1/3
    assert len(postprocess(raw, 0.25, 0.4, 100)[0]["scores"]) == 2
    assert len(postprocess(raw, 0.25, 0.3, 100)[0]["scores"]) == 1


def test_max_det_keeps_the_best():
    raw = blank()
    for index in range(6):
        put(raw, 0, (2 * index, 3), CELL, (float(index), LOW))
    result = postprocess(raw, 0.25, 0.5, 3)[0]
    assert result["boxes"][:, 0].tolist() == [80.0, 64.0, 48.0]
    assert len(postprocess(raw, 0.25, 0.5, 0)[0]["boxes"]) == 0


def test_boxes_are_clipped_and_invisible_ones_dropped():
    raw = blank()
    put(raw, 2, (0, 0), (0.0, 0.0, 0.0, 0.0), (5.0, LOW))  # (-16, -16, 16, 16)
    put(raw, 0, (5, 5), (100.0, 0.5, 0.0, 0.0), (5.0, LOW))  # outside to the right
    put(raw, 1, (5, 3), (0.5, 0.5, 20.0, 20.0), (LOW, 5.0))  # covers everything
    result = postprocess(raw, 0.25, 0.5, 100)[0]
    assert sorted(result["boxes"].tolist()) == [[0, 0, 16, 16], [0, 0, 96, 64]]


def test_images_are_independent_and_invariants_hold():
    gen = torch.Generator().manual_seed(0)
    raw = tuple(torch.randn(3, 8, 64 // s, 96 // s, generator=gen).requires_grad_() for s in (8, 16, 32))
    together = postprocess(raw, 0.05, 0.6, 50)
    for index, result in enumerate(together):
        alone = postprocess(tuple(out[index : index + 1] for out in raw), 0.05, 0.6, 50)[0]
        assert all(torch.equal(result[key], alone[key]) for key in ("boxes", "scores", "labels"))
        x1, y1, x2, y2 = result["boxes"].unbind(1)
        assert 0 < len(x1) <= 50
        assert (x1 >= 0).all() and (y1 >= 0).all() and (x2 <= 96).all() and (y2 <= 64).all()
        assert (x2 > x1).all() and (y2 > y1).all()
        assert (result["scores"].diff() <= 0).all()
        assert not result["boxes"].requires_grad


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_input_under_autocast(dtype):
    raw = blank()
    put(raw, 2, (1, 1), (0.5, 0.5, 9.0, 0.0), (5.0, LOW))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = postprocess(tuple(out.to(dtype) for out in raw), 0.25, 0.5, 100)[0]
    assert result["boxes"].dtype == result["scores"].dtype == torch.float32
    assert result["boxes"].tolist() == [[0, 32, 96, 64]]


def test_scores_come_from_the_given_function():
    raw = blank()
    put(raw, 0, (2, 2), CELL, (3.0, LOW))
    result = dense_postprocess(raw, lambda flat: flat[:, 4:].sigmoid() / 2, 0.25, 0.5, 100, 1000)[0]
    torch.testing.assert_close(result["scores"], torch.tensor([3.0]).sigmoid() / 2)

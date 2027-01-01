"""Selection, order and limits of the RT-DETRv2 postprocessing."""

from __future__ import annotations

import pytest
import torch

from libretensor.models.rtdetrv2.postprocess import rtdetrv2_postprocess

LOW = -20.0
BOXES = [[10.0, 20, 50, 60], [0, 0, 96, 64], [30, 5, 31, 6]]


def make_raw(logits, boxes=BOXES):
    return {"logits": torch.tensor([logits]), "boxes": torch.tensor([boxes])}


def test_score_label_box_and_order():
    """Query 0 yields two classes; its second one ranks between the other queries."""
    raw = make_raw([[1.0, LOW, 3.0], [LOW, 2.0, LOW], [LOW, LOW, 0.0]])
    result = rtdetrv2_postprocess(raw, 0.25, 0.45, 100)[0]
    close = torch.testing.assert_close
    close(result["scores"], torch.tensor([3.0, 2.0, 1.0, 0.0]).sigmoid())
    assert result["labels"].tolist() == [2, 1, 0, 2]
    assert result["boxes"].tolist() == [BOXES[0], BOXES[1], BOXES[0], BOXES[2]]
    assert result["boxes"].dtype == result["scores"].dtype == torch.float32
    assert result["labels"].dtype == torch.int64


def test_score_threshold_is_strict():
    raw = make_raw([[0.0, LOW], [0.001, LOW], [-0.001, LOW]])
    assert rtdetrv2_postprocess(raw, 0.5, 0.45, 100)[0]["boxes"].tolist() == [BOXES[1]]


def test_overlapping_boxes_are_kept_for_every_nms_iou():
    raw = make_raw([[3.0], [2.0], [1.0]], [BOXES[0]] * 3)
    for nms_iou in (0.0, 0.45, 1.0):
        assert len(rtdetrv2_postprocess(raw, 0.25, nms_iou, 100)[0]["scores"]) == 3


def test_empty_boxes_are_dropped_before_the_limit():
    boxes = [[10.0, 10, 10, 20], [10, 10, 20, 10], [0, 0, 5, 5]]
    result = rtdetrv2_postprocess(make_raw([[5.0], [4.0], [1.0]], boxes), 0.25, 0.45, 1)[0]
    assert result["boxes"].tolist() == [[0, 0, 5, 5]]


def test_equal_scores_are_ordered_by_query_then_class():
    queries, classes = 200, 5  # enough candidates for an unstable sort to show
    boxes = torch.zeros(1, queries, 4)
    boxes[0, :, 0] = torch.arange(queries)
    boxes[0, :, 2:] = 1000.0
    logits = torch.zeros(1, queries, classes)
    logits[0, 150, 3] = 1.0
    result = rtdetrv2_postprocess({"logits": logits, "boxes": boxes}, 0.25, 0.45, 300)[0]
    flat = result["boxes"][:, 0].long() * classes + result["labels"]
    assert flat.tolist() == [753, *range(299)]


def test_nothing_survives():
    result = rtdetrv2_postprocess(make_raw([[LOW, LOW]] * 3), 0.25, 0.45, 100)[0]
    shapes = {key: tuple(value.shape) for key, value in result.items()}
    assert shapes == {"boxes": (0, 4), "scores": (0,), "labels": (0,)}
    assert result["labels"].dtype == torch.int64


def test_images_are_independent_and_inputs_unchanged():
    gen = torch.Generator().manual_seed(0)
    corner, extent = torch.rand(3, 50, 2, generator=gen) * 40, torch.rand(3, 50, 2, generator=gen) * 20
    raw = {"logits": torch.randn(3, 50, 4, generator=gen), "boxes": torch.cat((corner, corner + extent), dim=-1)}
    before = {key: value.clone() for key, value in raw.items()}
    results = rtdetrv2_postprocess(raw, 0.001, 0.45, 60)
    assert all(torch.equal(raw[key], before[key]) for key in raw)
    for index, result in enumerate(results):
        assert len(result["scores"]) == 60
        assert (result["scores"].diff() <= 0).all()
        want = raw["logits"][index].sigmoid().flatten().sort(descending=True).values[:60]
        torch.testing.assert_close(result["scores"], want)
        alone = rtdetrv2_postprocess({key: value[index : index + 1] for key, value in raw.items()}, 0.001, 0.45, 60)
        assert all(torch.equal(alone[0][key], result[key]) for key in result)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_logits_and_gradient(dtype):
    raw = make_raw([[1.0], [2.0], [0.5]])
    raw["logits"] = raw["logits"].to(dtype).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = rtdetrv2_postprocess(raw, 0.25, 0.45, 100)[0]
    assert result["scores"].dtype == torch.float32 and not result["scores"].requires_grad
    torch.testing.assert_close(result["scores"], torch.tensor([2.0, 1.0, 0.5]).sigmoid())


def test_untrained_scores_fill_max_det_at_the_evaluation_threshold():
    raw = {"logits": torch.full((1, 300, 80), -4.595120), "boxes": torch.tensor([0.0, 0, 8, 8]).expand(1, 300, 4)}
    result = rtdetrv2_postprocess(raw, 0.001, 0.65, 300)[0]
    assert result["boxes"].shape == (300, 4)
    torch.testing.assert_close(result["scores"], torch.full((300,), 0.01), atol=1e-6, rtol=0)

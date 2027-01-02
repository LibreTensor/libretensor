"""Selection, order and limits of the D-FINE postprocessing; alignment of raw outputs for comparisons."""

from __future__ import annotations

import pytest
import torch

from libretensor.models.dfine.postprocess import align_queries, dfine_postprocess

LOW = -20.0
BOXES = [[10.0, 20, 50, 60], [0, 0, 96, 64], [30, 5, 31, 6]]


def make_raw(logits, boxes=BOXES):
    return {"logits": torch.tensor([logits]), "boxes": torch.tensor([boxes])}


def outputs(seed=0, batch=2, queries=20, classes=5):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(batch, queries, classes, generator=gen), torch.rand(batch, queries, 4, generator=gen) * 640]


def max_diff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))


# --- postprocess --------------------------------------------------------------------------------


def test_score_label_box_and_order():
    """Query 0 yields two classes; its second one ranks between the other queries."""
    raw = make_raw([[1.0, LOW, 3.0], [LOW, 2.0, LOW], [LOW, LOW, 0.0]])
    result = dfine_postprocess(raw, 0.25, 0.45, 100)[0]
    torch.testing.assert_close(result["scores"], torch.tensor([3.0, 2.0, 1.0, 0.0]).sigmoid())
    assert result["labels"].tolist() == [2, 1, 0, 2]
    assert result["boxes"].tolist() == [BOXES[0], BOXES[1], BOXES[0], BOXES[2]]
    assert result["boxes"].dtype == result["scores"].dtype == torch.float32
    assert result["labels"].dtype == torch.int64


def test_score_threshold_is_strict():
    raw = make_raw([[0.0, LOW], [0.001, LOW], [-0.001, LOW]])
    assert dfine_postprocess(raw, 0.5, 0.45, 100)[0]["boxes"].tolist() == [BOXES[1]]


def test_overlapping_boxes_are_kept_for_every_nms_iou():
    raw = make_raw([[3.0], [2.0], [1.0]], [BOXES[0]] * 3)
    for nms_iou in (0.0, 0.45, 1.0):
        assert len(dfine_postprocess(raw, 0.25, nms_iou, 100)[0]["scores"]) == 3


def test_boxes_without_area_are_dropped_before_the_limit():
    """A decoded box may have crossed or equal corners; after clipping it has no positive width or height."""
    boxes = [[10.0, 10, 10, 20], [10, 10, 20, 10], [30, 30, 20, 40], [0, 0, 5, 5]]
    result = dfine_postprocess(make_raw([[5.0], [4.0], [3.0], [1.0]], boxes), 0.25, 0.45, 1)[0]
    assert result["boxes"].tolist() == [[0, 0, 5, 5]]
    nothing = dfine_postprocess(make_raw([[5.0], [4.0], [3.0]], boxes[:3]), 0.0, 0.45, 100)[0]
    assert nothing["boxes"].shape == (0, 4) and nothing["scores"].shape == (0,) and nothing["labels"].shape == (0,)


def test_limit_and_images_are_independent():
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 40, 4, generator=gen)
    corner = torch.rand(3, 40, 2, generator=gen) * 50
    boxes = torch.cat((corner, corner + 1 + torch.rand(3, 40, 2, generator=gen) * 40), -1)
    before = (logits.clone(), boxes.clone())
    results = dfine_postprocess({"logits": logits, "boxes": boxes}, 0.3, 0.45, 25)
    assert torch.equal(logits, before[0]) and torch.equal(boxes, before[1])
    for image, result in enumerate(results):
        alone = dfine_postprocess(
            {"logits": logits[image : image + 1], "boxes": boxes[image : image + 1]}, 0.3, 0.45, 25
        )[0]
        assert all(torch.equal(result[k], alone[k]) for k in result)
        scores = logits[image].sigmoid().flatten()
        expected = scores[scores > 0.3].sort(descending=True).values[:25]
        torch.testing.assert_close(result["scores"], expected)
        assert (result["scores"] > 0.3).all() and len(result["scores"]) == 25


def test_untrained_scores_fill_max_det_at_the_evaluation_threshold():
    logits = torch.full((1, 300, 80), -4.595120)  # the initial class bias: every score is 0.01
    boxes = torch.tensor([0.0, 0, 32, 32]).expand(1, 300, 4)
    result = dfine_postprocess({"logits": logits, "boxes": boxes}, 0.001, 0.65, 300)[0]
    assert len(result["scores"]) == 300 and result["scores"].max().item() == pytest.approx(0.01, abs=1e-6)


# --- alignment ----------------------------------------------------------------------------------


def test_alignment_undoes_a_permutation():
    reference = outputs()
    gen = torch.Generator().manual_seed(1)
    order = torch.stack([torch.arange(20), torch.arange(20)])
    order[0, [3, 4]] = order[0, [4, 3]]
    order[1, [0, 7, 19]] = order[1, [7, 19, 0]]
    noise = [1e-5, 1e-4]  # boxes are in pixels
    other = [
        t[torch.arange(2)[:, None], order] + scale * (torch.rand(t.shape, generator=gen) - 0.5)
        for t, scale in zip(reference, noise)
    ]
    assert max_diff(reference, other) > 1
    aligned, moved = align_queries(reference, other)
    assert moved == 5
    assert max_diff(reference, aligned) < 1e-4


@pytest.mark.parametrize("output", [0, 1], ids=["logits", "boxes"])
def test_alignment_uses_both_outputs(output):
    """Queries that agree in one of the outputs are told apart by the other."""
    reference = outputs()
    reference[output] = reference[output][:, :1].expand(-1, 20, -1).clone()
    aligned, moved = align_queries(reference, [t.flip(1) for t in reference])
    assert moved == 40 and all(map(torch.equal, aligned, reference))


def test_alignment_leaves_outputs_in_order_alone():
    reference = outputs()
    other = [t + 1e-5 for t in reference]
    aligned, moved = align_queries(reference, other)
    assert moved == 0 and all(map(torch.equal, aligned, other))


@pytest.mark.parametrize("output, size", [(0, 0.01), (1, 0.01), (1, 3.0)])
def test_alignment_does_not_hide_a_changed_value(output, size):
    reference = outputs()
    other = [t.flip(1) for t in reference]
    other[output][1, 6, 2] += size
    aligned, moved = align_queries(reference, other)
    assert moved == 40
    assert max_diff(reference, aligned) == pytest.approx(size, abs=1e-4)


def test_alignment_needs_a_smaller_largest_difference():
    """The first two queries changed places, but the third differs by as much: the given order is kept."""
    reference = [torch.zeros(1, 3, 1), torch.tensor([[[0.0, 0, 1, 1], [10, 10, 11, 11], [100, 100, 101, 101]]])]
    other = [torch.zeros(1, 3, 1), torch.tensor([[[10.0, 10, 11, 11], [0, 0, 1, 1], [110, 110, 111, 111]]])]
    aligned, moved = align_queries(reference, other)
    assert moved == 0 and all(a is o for a, o in zip(aligned, other))
    other[1][0, 2] -= 1.0  # now the exchange lowers the largest difference from 10 to 9
    aligned, moved = align_queries(reference, other)
    assert moved == 2 and torch.equal(aligned[1][0, :2], reference[1][0, :2])


def test_equal_queries_are_interchangeable():
    """Selected tokens on the border of a large input share one feature and give the same output."""
    reference = outputs()
    for values in reference:
        values[:, [2, 9, 10, 17]] = values[:, 2:3]
    other = [t.flip(1) for t in reference]
    aligned, moved = align_queries(reference, other)
    assert all(map(torch.equal, aligned, reference)) and 32 <= moved <= 40
    # Also when the rest of the queries kept their places and only equal ones moved.
    shuffled = [t.clone() for t in reference]
    aligned, moved = align_queries(reference, shuffled)
    assert moved == 0 and all(map(torch.equal, aligned, reference))
    # A difference in one of the equal queries stays visible.
    other[0][0, 2, 0] += 0.5
    aligned, _ = align_queries(reference, other)
    assert max_diff(reference, aligned) == pytest.approx(0.5, abs=1e-5)


def test_outputs_that_alignment_cannot_improve_are_returned_unchanged():
    """One query is another one, as after a near-tie at the selection limit; the rest is swapped."""
    reference = outputs()
    other = [t.clone() for t in reference]
    for values, replacement in zip(other, outputs(seed=9)):
        values[0, 5] = replacement[0, 5]
    aligned, moved = align_queries(reference, other)
    assert moved == 0 and all(a is b for a, b in zip(aligned, other))
    assert max_diff(reference, aligned) > 1


def test_alignment_keeps_non_finite_values():
    reference = outputs()
    for value in (float("nan"), float("inf")):
        other = [t.clone() for t in reference]
        other[0][0, 2, 1] = value
        aligned, _ = align_queries(reference, other)
        assert not aligned[0].isfinite().all()

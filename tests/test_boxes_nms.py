"""Box utilities and non-maximum suppression."""

from __future__ import annotations

import pytest
import torch

from libretensor import boxes as B
from libretensor.ops import nms as nms_module
from libretensor.ops.nms import batched_nms, nms


def test_conversions_known_values_and_round_trips():
    xywh = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    xyxy = torch.tensor([[10.0, 20.0, 40.0, 60.0]])
    cxcywh = torch.tensor([[25.0, 40.0, 30.0, 40.0]])
    assert torch.equal(B.xywh_to_xyxy(xywh), xyxy)
    assert torch.equal(B.xyxy_to_xywh(xyxy), xywh)
    assert torch.equal(B.cxcywh_to_xyxy(cxcywh), xyxy)
    assert torch.equal(B.xyxy_to_cxcywh(xyxy), cxcywh)

    rand = torch.rand(5, 7, 4) * 100
    assert torch.allclose(B.xyxy_to_xywh(B.xywh_to_xyxy(rand)), rand, atol=1e-4)
    assert torch.allclose(B.xyxy_to_cxcywh(B.cxcywh_to_xyxy(rand)), rand, atol=1e-4)
    assert B.xywh_to_xyxy(torch.zeros(0, 4)).shape == (0, 4)
    assert B.xywh_to_xyxy(rand).dtype == torch.float32


def test_area_is_width_times_height_without_plus_one():
    boxes = torch.tensor([[0.0, 0.0, 2.0, 3.0], [5.0, 5.0, 5.0, 9.0], [4.0, 4.0, 2.0, 2.0]])
    assert B.box_area(boxes).tolist() == [6.0, 0.0, 0.0]


def test_pairwise_iou_values():
    a = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 1.0, 1.0]])
    b = torch.tensor([[1.0, 1.0, 3.0, 3.0], [0.0, 0.0, 2.0, 2.0], [5.0, 5.0, 6.0, 6.0]])
    iou = B.pairwise_iou(a, b)
    assert iou.shape == (2, 3)
    expected = torch.tensor([[1 / 7, 1.0, 0.0], [0.0, 0.25, 0.0]])
    assert torch.allclose(iou, expected)
    # touching boxes share an edge only
    assert B.pairwise_iou(a[1:], torch.tensor([[1.0, 0.0, 2.0, 1.0]])).item() == 0.0


def test_iou_degenerate_boxes_are_zero_not_nan():
    point = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    inverted = torch.tensor([[3.0, 3.0, 1.0, 1.0]])
    normal = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    for a, b in [(point, point), (point, normal), (inverted, normal), (inverted, inverted)]:
        assert B.pairwise_iou(a, b).item() == 0.0
        assert B.elementwise_iou(a, b).item() == 0.0
    assert B.pairwise_iou(torch.zeros(0, 4), normal).shape == (0, 1)
    assert B.pairwise_iou(normal, torch.zeros(0, 4)).shape == (1, 0)


def test_elementwise_iou_matches_pairwise_diagonal():
    torch.manual_seed(0)
    a = B.xywh_to_xyxy(torch.rand(20, 4) * 50)
    b = B.xywh_to_xyxy(torch.rand(20, 4) * 50)
    assert torch.allclose(B.elementwise_iou(a, b), B.pairwise_iou(a, b).diagonal())
    assert B.elementwise_iou(a.view(4, 5, 4), b.view(4, 5, 4)).shape == (4, 5)


def test_iou_and_giou_values():
    p = torch.tensor([[0, 0, 10, 10], [0, 0, 4, 4], [0, 0, 2, 2], [0, 0, 10, 10], [18, 12, 42, 36]]).float()
    g = torch.tensor([[5, 5, 15, 15], [1, 1, 3, 5], [3, 3, 5, 5], [0, 0, 10, 10], [8, 8, 40, 40]]).float()
    iou = torch.tensor([25 / 175, 6 / 18, 0, 1, 528 / 1072])  # intersection / union
    gap = torch.tensor([50 / 225, 2 / 20, 17 / 25, 0, 16 / 1088])  # (hull - union) / hull
    torch.testing.assert_close(B.elementwise_iou(p, g), iou, atol=1e-5, rtol=0)
    torch.testing.assert_close(B.pairwise_iou(p, g).diagonal(), iou, atol=1e-5, rtol=0)
    torch.testing.assert_close(B.elementwise_giou(p, g), iou - gap, atol=1e-5, rtol=0)


def test_clip_and_valid_mask():
    boxes = torch.tensor(
        [[-5.0, -5.0, 10.0, 10.0], [90.0, 40.0, 120.0, 70.0], [99.5, 10.0, 130.0, 20.0], [200.0, 0.0, 210.0, 5.0]]
    )
    clipped = B.clip_boxes(boxes, (50, 100))  # h=50, w=100
    assert clipped.tolist() == [
        [0.0, 0.0, 10.0, 10.0], [90.0, 40.0, 100.0, 50.0], [99.5, 10.0, 100.0, 20.0], [100.0, 0.0, 100.0, 5.0]
    ]
    assert B.valid_box_mask(clipped).tolist() == [True, True, False, False]
    exactly_one = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.999, 5.0], [0.0, 0.0, float("nan"), 5.0]])
    assert B.valid_box_mask(exactly_one).tolist() == [True, False, False]
    assert B.valid_box_mask(torch.zeros(0, 4)).shape == (0,)


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _reference_nms(boxes, scores, thr, labels=None):
    """Brute-force greedy NMS in plain Python."""
    order = sorted(range(len(boxes)), key=lambda i: (-scores[i], i))
    keep = []
    for i in order:
        if all(
            (labels is not None and labels[i] != labels[j]) or _iou(boxes[i], boxes[j]) <= thr
            for j in keep
        ):
            keep.append(i)
    return keep


def _random_boxes(n, generator):
    xy = torch.randint(0, 60, (n, 2), generator=generator)
    wh = torch.randint(1, 40, (n, 2), generator=generator)
    return torch.cat((xy, xy + wh), dim=1).float()


@pytest.mark.parametrize("thr", [0.0, 0.3, 0.5, 0.75, 1.0])
def test_nms_matches_brute_force(thr):
    g = torch.Generator().manual_seed(123)
    for n in (1, 2, 17, 120):
        boxes = _random_boxes(n, g)
        scores = torch.randint(0, 12, (n,), generator=g).float() / 12  # many ties
        labels = torch.randint(0, 3, (n,), generator=g)
        expected = _reference_nms(boxes.tolist(), scores.tolist(), thr)
        assert nms(boxes, scores, thr).tolist() == expected
        expected = _reference_nms(boxes.tolist(), scores.tolist(), thr, labels.tolist())
        assert batched_nms(boxes, scores, labels, thr).tolist() == expected


@pytest.mark.parametrize("block", [1, 7, 64, 1024])
def test_nms_block_size_never_changes_the_result(monkeypatch, block):
    """Randomised: clustered boxes, tied scores, block boundaries falling anywhere."""
    monkeypatch.setattr(nms_module, "_BLOCK", block)
    g = torch.Generator().manual_seed(7)
    for trial in range(25):
        n = int(torch.randint(1, 220, (1,), generator=g))
        boxes = _random_boxes(n, g)
        scores = torch.randint(0, 40, (n,), generator=g).float() / 40
        labels = torch.randint(0, 3, (n,), generator=g)
        thr = (0.1, 0.45, 0.65)[trial % 3]
        assert nms(boxes, scores, thr).tolist() == _reference_nms(boxes.tolist(), scores.tolist(), thr)
        expected = _reference_nms(boxes.tolist(), scores.tolist(), thr, labels.tolist())
        assert batched_nms(boxes, scores, labels, thr).tolist() == expected


def test_nms_matches_brute_force_on_more_boxes_than_one_block():
    g = torch.Generator().manual_seed(11)
    n = 2 * nms_module._BLOCK + 500
    boxes = _random_boxes(n, g) + torch.randint(0, 5, (n, 1), generator=g) * 150.0  # five separate clusters
    scores = torch.randint(0, 500, (n,), generator=g).float() / 500
    labels = torch.randint(0, 2, (n,), generator=g)
    expected = _reference_nms(boxes.tolist(), scores.tolist(), 0.3, labels.tolist())
    keep = batched_nms(boxes, scores, labels, 0.3)
    assert keep.dtype == torch.int64 and keep.tolist() == expected
    assert 100 < len(expected) < n // 2  # both outcomes are common


def test_nms_empty_input():
    keep = nms(torch.zeros(0, 4), torch.zeros(0), 0.5)
    assert keep.shape == (0,) and keep.dtype == torch.int64
    keep = batched_nms(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.int64), 0.5)
    assert keep.shape == (0,) and keep.dtype == torch.int64


def test_nms_threshold_is_strict_and_ties_prefer_lower_index():
    # IoU of these two boxes is exactly 0.5
    boxes = torch.tensor([[0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    scores = torch.tensor([0.9, 0.8])
    assert nms(boxes, scores, 0.5).tolist() == [0, 1]
    assert nms(boxes, scores, 0.49).tolist() == [0]
    same = torch.tensor([[0.0, 0.0, 4.0, 4.0]] * 3)
    assert nms(same, torch.tensor([0.5, 0.5, 0.5]), 0.5).tolist() == [0]
    assert nms(same, torch.tensor([0.5, 0.7, 0.7]), 0.5).tolist() == [1]


def test_batched_nms_is_class_aware_and_sorted_by_score():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]])
    scores = torch.tensor([0.6, 0.9, 0.8, 0.7])
    labels = torch.tensor([0, 1, 0, 1])
    assert nms(boxes, scores, 0.5).tolist() == [1, 3]
    assert batched_nms(boxes, scores, labels, 0.5).tolist() == [1, 2, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_nms_cuda_matches_cpu():
    g = torch.Generator().manual_seed(5)
    boxes, scores = _random_boxes(200, g), torch.rand(200, generator=g)
    labels = torch.randint(0, 4, (200,), generator=g)
    keep = batched_nms(boxes.cuda(), scores.cuda(), labels.cuda(), 0.5)
    assert keep.is_cuda
    assert keep.cpu().tolist() == batched_nms(boxes, scores, labels, 0.5).tolist()

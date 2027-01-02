"""D-FINE matching, union of matchings and criterion: worked examples, normalisers, gradient stops, empty cases."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from libretensor.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from libretensor.models.dfine import loss as loss_module
from libretensor.models.dfine.assign import iou_and_giou, match_image, matching_cost, to_corners, union_set
from libretensor.models.dfine.denoise import slot_layout
from libretensor.models.dfine.loss import (
    CRITERION_DEFAULTS,
    DfineCriterion,
    ddf_loss,
    fgl_cross_entropy,
    fgl_targets,
    union_ratio,
    varifocal_loss,
)
from libretensor.models.dfine.network import decode, decode_corners, edge_offsets, weighting_function
from libretensor.models.rtdetrv2.assign import CostWeights, classification_cost

WF4 = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
BASE = torch.tensor([0.5, 0.4, 0.2, 0.3])
TRUTH = torch.tensor([0.38, 0.28, 0.66, 0.58])  # corners; as a box (0.52, 0.43, 0.28, 0.3)
ZERO = [0.0] * 5
# Edge logits (left, top, right, bottom) of the worked examples.
TEACHER_0 = [ZERO, [0, 0, 2, 0, 0], [0, 0, 0, 1, 2], [2, 1, 0, 0, 0]]
STUDENT_0 = [ZERO, [0, 0, 1, 0, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0]]
TEACHER_1 = [[0, 1, 0, 0, 0], ZERO, [0, 0, 0, 2, 0], ZERO]
TEACHER_2 = [[0, 0, 0, 0, 1]] * 4
FDR4 = {"fdr_bins": 4}
IOU_MEANS = ("iou_pre", "iou_last", "iou_dn_pre", "iou_dn_last")


def close(value, expected, tolerance: float = 2e-6) -> None:
    value = torch.as_tensor(value, dtype=torch.float32)
    expected = torch.as_tensor(expected, dtype=torch.float32).expand_as(value)
    torch.testing.assert_close(value, expected, atol=tolerance, rtol=0)


def example(requires_grad: bool = False) -> tuple[dict, list[dict]]:
    """One image, three queries, two layers, two classes, four bins, one ground truth of class 1."""
    pre_boxes = torch.tensor([[BASE.tolist(), [0.55, 0.45, 0.3, 0.3], [0.2, 0.2, 0.1, 0.1]]])
    dist = torch.tensor([
        [[STUDENT_0, [ZERO] * 4, [ZERO] * 4]],
        [[TEACHER_0, TEACHER_1, TEACHER_2]],
    ])
    train = {
        "size": torch.tensor([100, 100]),
        "dec_logits": torch.tensor([[[[-2.0, -1], [-3, 2], [-4, -4]]], [[[-2.0, 1], [-3, -6], [-4, -1]]]]),
        "enc_logits": torch.tensor([[[-2.0, -2], [-1, -3], [-3, -3]]]),
        "enc_boxes": torch.tensor([[[0.5, 0.45, 0.3, 0.25], [0.6, 0.5, 0.2, 0.2], [0.25, 0.25, 0.2, 0.2]]]),
        "pre_logits": torch.tensor([[[-1.0, -2], [-3, 0.5], [-4, -4]]]),
        "pre_boxes": pre_boxes,
        "dist_logits": dist,
    }
    if requires_grad:
        for value in train.values():
            if value.is_floating_point():
                value.requires_grad_(True)
    train["dec_boxes"] = decode(train["pre_boxes"].detach(), edge_offsets(train["dist_logits"].detach(), WF4))
    train["dec_boxes"].requires_grad_(requires_grad)
    train["dn_groups"] = torch.tensor(0)
    targets = [{"boxes": TRUTH[None] * 100, "labels": torch.tensor([1])}]
    return train, targets


def random_case(
    counts: list[int], queries: int = 6, layers: int = 3, classes: int = 4, bins: int = 8, groups: int = 0,
    seed: int = 0, requires_grad: bool = False,
) -> tuple[dict, list[dict]]:
    """Raw training output with random values in the layout of ``groups`` denoising groups."""
    gen = torch.Generator().manual_seed(seed)
    batch = len(counts)
    width = 2 * max(counts, default=0) * groups + queries

    def rand(*shape):
        return torch.rand(*shape, generator=gen)

    def boxes(*shape):
        return torch.cat((0.2 + 0.6 * rand(*shape, 2), 0.1 + 0.4 * rand(*shape, 2)), -1)

    train = {
        "size": torch.tensor([80, 100]),
        "dec_logits": 2 * torch.randn(layers, batch, width, classes, generator=gen),
        "enc_logits": 2 * torch.randn(batch, queries, classes, generator=gen),
        "enc_boxes": boxes(batch, queries),
        "pre_logits": 2 * torch.randn(batch, width, classes, generator=gen),
        "pre_boxes": boxes(batch, width),
        "dist_logits": 2 * torch.randn(layers, batch, width, 4, bins + 1, generator=gen),
    }
    if requires_grad:
        for value in train.values():
            if value.is_floating_point():
                value.requires_grad_(True)
    table = weighting_function(bins, 0.5, 0.25)
    train["dec_boxes"] = decode(train["pre_boxes"].detach(), edge_offsets(train["dist_logits"].detach(), table))
    train["dec_boxes"].requires_grad_(requires_grad)
    train["dn_groups"] = torch.tensor(groups)
    targets = []
    for count in counts:
        low = rand(count, 2) * 0.5
        corners = torch.cat((low, low + 0.1 + 0.4 * rand(count, 2)), -1) * torch.tensor([100.0, 80, 100, 80])
        targets.append({"boxes": corners, "labels": torch.randint(classes, (count,), generator=gen)})
    return train, targets


def criterion_for(classes: int = 4, bins: int = 8, **cfg) -> DfineCriterion:
    return DfineCriterion(classes, {"fdr_bins": bins, **cfg})


# --- boxes ------------------------------------------------------------------------------------


def test_corner_conversion_of_degenerate_boxes_golden():
    boxes = torch.tensor([[0.8, 0.4, -0.2, 0.3], [0.5, 0.4, -0.2, -0.3], [0.555299, 0.317052, 0.310598, 0.134104]])
    corners = to_corners(boxes)
    close(corners[:2], torch.tensor([[0.8, 0.25, 0.8, 0.55], [0.5, 0.4, 0.5, 0.4]]), 1e-6)
    close(corners[2], cxcywh_to_xyxy(boxes[2]), 1e-7)
    iou, giou = iou_and_giou(corners, TRUTH)
    close(iou, torch.tensor([0.0, 0.0, 0.274554]))
    close(giou, torch.tensor([-0.393939, 0.0, 0.178200]))
    assert iou[0] == 0 and iou[1] == 0 and giou[1] == 0  # a point inside the ground truth: no penalty
    close((boxes[:2] - xyxy_to_cxcywh(TRUTH)).abs().sum(-1), torch.tensor([0.79, 1.13]))
    # The conversion without the floor has crossed corners for the first box and would give another value.
    hull = (0.7 - 0.38) * (0.58 - 0.25)
    assert -(hull - 0.28 * 0.3) / hull == pytest.approx(-0.204545, abs=1e-6)


def test_iou_and_giou():
    a = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    b = torch.tensor([[1.0, 1.0, 3.0, 3.0], [0.0, 0.0, 1.0, 1.0], [2.0, 0.0, 3.0, 1.0], [0.25, 0.25, 0.75, 0.75]])
    iou, giou = iou_and_giou(a, b)
    close(iou, torch.tensor([1 / 7, 1.0, 0.0, 0.25]))
    close(giou, torch.tensor([1 / 7 - 2 / 9, 1.0, -1 / 3, 0.25]))
    assert iou[1] == 1 and giou[1] == 1  # no epsilon
    pairwise = iou_and_giou(a[:, None], b[None])[0]
    assert pairwise.shape == (4, 4) and torch.equal(pairwise.diagonal(), iou)
    # Two boxes without area, apart or at one point: not a number, by the literal formula.
    point = torch.tensor([0.5, 0.5, 0.5, 0.5])
    assert iou_and_giou(point, point)[0].isnan() and iou_and_giou(point, point + 0.1)[0].isnan()
    assert all(v.isfinite() for v in iou_and_giou(point, b[0]))


def test_decoded_boxes_of_the_example():
    train, _ = example()
    expected = {
        (0, 0): ([0.525576, 0.361636, 0.251152, 0.223271], 0.530298, 0.520932),
        (0, 1): ([0.55, 0.45, 0.3, 0.3], 0.719368, 0.707649),
        (0, 2): ([0.2, 0.2, 0.1, 0.1], 0.0, -0.571363),
        (1, 0): ([0.555299, 0.317052, 0.310598, 0.134104], 0.274554, 0.178200),
        (1, 1): ([0.611256, 0.45, 0.345783, 0.3], 0.493790, 0.465565),
        (1, 2): ([0.2, 0.2, 0.151152, 0.151152], 0.0, -0.562095),
    }
    for (layer, query), (box, iou, giou) in expected.items():
        got = train["dec_boxes"][layer, 0, query]
        close(got, torch.tensor(box))
        close(torch.stack(iou_and_giou(to_corners(got), TRUTH)), torch.tensor([iou, giou]))
    close(edge_offsets(train["dist_logits"][0, 0, 0], WF4), torch.tensor([0, 0, 0.255762, -0.255762]))
    close(edge_offsets(train["dist_logits"][1, 0, 1], WF4), torch.tensor([-0.127881, 0, 0.280491, 0]))
    close(edge_offsets(train["dist_logits"][1, 0, 2], WF4), torch.full((4,), 0.255762))
    corners = decode_corners(BASE, edge_offsets(torch.tensor(STUDENT_0), WF4))
    close(corners, torch.tensor([0.4, 0.25, 0.651152, 0.473271]))
    for key, values in (("pre_boxes", [(0.6, 0.574026), (0.719368, 0.707649), (0.0, -0.571363)]),
                        ("enc_boxes", [(0.737705, 0.721576), (0.302521, 0.232209), (0.0, -0.434565)])):
        got = torch.stack(iou_and_giou(to_corners(train[key][0]), TRUTH), -1)
        close(got, torch.tensor(values))


# --- matching ---------------------------------------------------------------------------------


def test_class_cost_with_and_without_the_quality_term_golden():
    logits = torch.tensor([0.7, 1.484769, -2.3, -1.515231])
    close(logits.sigmoid(), torch.tensor([0.668188, 0.815292, 0.091123, 0.180165]))
    cost = classification_cost(logits)
    close(cost, torch.tensor([-0.358311, -0.840257, 0.494120, 0.283152]))
    close(2 * cost[:2], torch.tensor([-0.716622, -1.680514]), 4e-6)


def test_matching_costs_of_the_example():
    train, _ = example()
    logits = torch.cat((train["dec_logits"][:, 0], train["pre_logits"], train["enc_logits"]))  # dec_1, dec_2, pre, enc
    boxes = torch.cat((train["dec_boxes"][:, 0], train["pre_boxes"], train["enc_boxes"]))
    gt_boxes, gt_labels = xyxy_to_cxcywh(TRUTH)[None], torch.tensor([1])
    cost = matching_cost(logits, boxes, gt_boxes, gt_labels, CostWeights(2.0, 5.0, 2.0))
    assert cost.shape == (4, 1, 3)
    expected = [
        [0.172668, -3.539513, 7.730171],
        [0.325830, 2.940476, 5.579612],
        [0.324282, -1.597628, 7.730171],
        [-0.070818, 2.568559, 5.402105],
    ]
    close(cost[:, 0], torch.tensor(expected), 5e-6)
    parts = {  # weighted class term, L1, GIoU
        (1, 0): (-0.520737, 0.344741, 0.178200), (1, 1): (1.493206, 0.177039, 0.465565),
        (1, 2): (0.158474, 0.827695, -0.562095), (0, 0): (0.158474, 0.179517, 0.520932),
        (0, 1): (-1.237108, 0.07, 0.707649), (0, 2): (0.968722, 0.93, -0.571363),
        (2, 0): (0.411167, 0.13, 0.574026), (2, 1): (-0.266165, 0.07, 0.707649),
        (3, 0): (0.411167, 0.11, 0.721576), (3, 1): (0.691488, 0.33, 0.232209), (3, 2): (0.691488, 0.63, -0.434565),
    }
    for (s, q), (cls, l1, giou) in parts.items():
        close(classification_cost(logits[s, q, 1]), cls, 2e-6)
        close((boxes[s, q] - gt_boxes[0]).abs().sum(), l1)
        close(iou_and_giou(to_corners(boxes[s, q]), TRUTH)[1], giou)
        close(cost[s, 0, q], 2 * classification_cost(logits[s, q, 1]) + 5 * l1 - 2 * giou, 1e-5)
    matches = match_image(logits, boxes, gt_boxes, gt_labels, CostWeights(2.0, 5.0, 2.0))
    assert matches == [[(0, 1)], [(0, 0)], [(0, 1)], [(0, 0)]]


def test_matching_cost_is_never_not_a_number():
    logits = torch.zeros(1, 3, 2)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2], [math.nan, 0.5, 0.2, 0.2], [0.5, 0.5, math.inf, 0.2]]])
    gt_boxes, gt_labels = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]]), torch.tensor([0, 1])
    cost = matching_cost(logits, boxes, gt_boxes, gt_labels)
    assert cost.shape == (1, 2, 3) and cost.isfinite().all()
    assert (cost[0, :, 1] == 1.0).all()  # not a number: the fixed cost
    assert (cost[0, :, 2] == 1.0).all() or (cost[0, :, 2] == torch.finfo(torch.float32).max).all()
    assert match_image(logits, boxes, gt_boxes, gt_labels)[0][0] == (0, 0)
    # Degenerate predictions are matched like any other.
    boxes = torch.tensor([[[0.5, 0.5, -0.2, 0.2], [0.5, 0.5, 0.0, 0.0]]])
    cost = matching_cost(logits[:, :2], boxes, gt_boxes, gt_labels)
    assert cost.isfinite().all() and len(match_image(logits[:, :2], boxes, gt_boxes, gt_labels)[0]) == 2


def test_match_image():
    gen = torch.Generator().manual_seed(0)
    logits, boxes = torch.randn(5, 7, 3, generator=gen), torch.rand(5, 7, 4, generator=gen) * 0.5 + 0.2
    gt_boxes, gt_labels = torch.rand(4, 4, generator=gen) * 0.4 + 0.2, torch.tensor([0, 2, 2, 1])
    matches = match_image(logits, boxes, gt_boxes, gt_labels)
    assert len(matches) == 5
    for s, pairs in enumerate(matches):
        assert [g for g, _ in pairs] == [0, 1, 2, 3] and len({q for _, q in pairs}) == 4
        alone = match_image(logits[s : s + 1], boxes[s : s + 1], gt_boxes, gt_labels)[0]
        assert alone == pairs
        cost = matching_cost(logits[s], boxes[s], gt_boxes, gt_labels)
        chosen = sum(float(cost[g, q]) for g, q in pairs)
        for _ in range(20):  # no other choice of queries is cheaper
            other = torch.randperm(7, generator=gen)[:4]
            assert chosen <= float(cost[torch.arange(4), other].sum()) + 1e-6
    assert match_image(logits, boxes, gt_boxes[:0], gt_labels[:0]) == [[]] * 5
    # More ground truths than queries: every query is matched.
    many = match_image(logits[:, :2], boxes[:, :2], gt_boxes, gt_labels)
    assert all(len(pairs) == 2 and {q for _, q in pairs} == {0, 1} for pairs in many)


def test_union_set_golden():
    dec_2, dec_1, pre, enc = [(0, 4), (1, 1)], [(0, 4), (1, 2)], [(0, 1), (1, 2)], [(0, 1), (1, 3)]
    assert union_set([dec_2, dec_1, pre, enc]) == [(0, 1), (0, 4), (1, 2), (1, 3)]
    # A tie goes to the deepest set.
    enc = [(0, 0), (1, 3)]
    assert union_set([dec_2, dec_1, pre, enc]) == [(0, 0), (0, 4), (1, 1), (1, 2), (1, 3)]
    assert union_set([pre, dec_1, dec_2, enc]) == [(0, 0), (0, 1), (0, 4), (1, 2), (1, 3)]
    assert union_set([]) == [] and union_set([[], []]) == []
    assert union_set([dec_2]) == sorted(dec_2)


def test_union_set_properties():
    gen = torch.Generator().manual_seed(0)
    for _ in range(50):
        num_gt, queries, sets = 4, 9, 5
        matchings = [
            [(g, int(q)) for g, q in enumerate(torch.randperm(queries, generator=gen)[:num_gt])] for _ in range(sets)
        ]
        union = union_set(matchings)
        members = [q for _, q in union]
        assert len(set(members)) == len(members) <= min(queries, sets * num_gt)
        assert set(members) == {q for pairs in matchings for _, q in pairs}
        for g, q in union:
            votes = [pair_g for pairs in matchings for pair_g, pair_q in pairs if pair_q == q]
            counts = {value: votes.count(value) for value in votes}
            assert counts[g] == max(counts.values())
            first = next(value for value in votes if counts[value] == counts[g])  # the earliest set among equals
            assert g == first


def test_criterion_ranks_the_sets_deepest_layer_first(monkeypatch):
    """Sets come as the layers in order, the initial box, the selection; a tie goes to the deepest layer."""
    dec_1, dec_2, pre, enc = [(0, 4), (1, 2)], [(0, 4), (1, 1)], [(0, 1), (1, 2)], [(0, 0), (1, 3)]
    monkeypatch.setattr(loss_module, "match_image", lambda *args: [dec_1, dec_2, pre, enc])
    criterion = criterion_for(classes=2)
    logits, boxes = torch.zeros(4, 1, 5, 2), torch.rand(4, 1, 5, 4)
    (sets, own), union = criterion._match(logits, boxes, torch.rand(2, 4), torch.tensor([0, 1]), [2])
    assert list(zip(union.gt.tolist(), union.query.tolist())) == [(0, 0), (0, 4), (1, 1), (1, 2), (1, 3)]
    assert sets.tolist() == [0, 0, 1, 1, 2, 2, 3, 3] and own.query.tolist() == [4, 2, 4, 1, 1, 2, 0, 3]
    # With the initial box and the selection against each other the initial box wins.
    monkeypatch.setattr(loss_module, "match_image", lambda *args: [[], [], [(0, 1)], [(1, 1)]])
    _, union = criterion._match(logits, boxes, torch.rand(2, 4), torch.tensor([0, 1]), [2])
    assert (union.gt.tolist(), union.query.tolist()) == ([0], [1])
    # Ground-truth indices count through the batch.
    monkeypatch.setattr(loss_module, "match_image", lambda *args: [[(0, 3)], [(0, 3)], [(0, 3)], [(0, 2)]])
    logits, boxes = logits.expand(-1, 2, -1, -1), boxes.expand(-1, 2, -1, -1)
    _, union = criterion._match(logits, boxes, torch.rand(2, 4), torch.tensor([0, 1]), [1, 1])
    assert (union.image.tolist(), union.query.tolist(), union.gt.tolist()) == ([0, 0, 1, 1], [2, 3, 2, 3], [0, 0, 1, 1])


# --- varifocal loss ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("logit", "target", "positive", "value", "gradient"),
    [
        (-1.0, 0.0, False, 0.016994, 0.014589),
        (0.5, 0.0, False, 0.283059, 0.180882),
        (-4.595120, 0.0, False, 0.000001, 0.000001),
        (2.0, 0.719368, True, 0.495063, 0.116127),
        (-1.0, 0.274554, True, 0.161387, -0.001541),
        (-1.0, 0.0, True, 0.0, 0.0),
        (0.5, 0.0, True, 0.0, 0.0),
    ],
)
def test_varifocal_loss_golden(logit, target, positive, value, gradient):
    z = torch.tensor(logit, requires_grad=True)
    loss = varifocal_loss(z, torch.tensor(target), torch.tensor(positive))
    loss.backward()
    close(loss.detach(), value, 1e-6)
    close(z.grad, gradient, 1e-6)
    p = z.detach().sigmoid()
    weight = target if positive else 0.75 * p**2
    close(z.grad, weight * (p - target), 1e-7)  # the weight passes no gradient
    if positive and target == 0:
        assert loss.item() == 0 and z.grad.item() == 0


def test_varifocal_loss_of_a_matched_query_without_overlap():
    logits = torch.tensor([-2.0, 1.0])
    positive = torch.tensor([False, True])
    close(varifocal_loss(logits, torch.zeros(2), positive).sum(), 0.001353, 1e-6)
    # Treating that entry as a negative would give much more.
    close(varifocal_loss(logits, torch.zeros(2), torch.zeros(2, dtype=torch.bool)).sum(), 0.527754, 2e-6)
    p = torch.tensor(0.01)
    assert (0.75 * p**3).item() == pytest.approx(7.5e-7)
    assert torch.tensor(-4.595120).sigmoid().item() == pytest.approx(0.01, abs=1e-7)


# --- fine-grained localisation ----------------------------------------------------------------


def offsets_to_truth(offsets: list[float]) -> tuple[Tensor, Tensor]:
    """A unit box at the origin and the corners that lie at these offsets from it."""
    left, top, right, bottom = offsets
    return torch.tensor([[0.0, 0.0, 1.0, 1.0]]), torch.tensor(
        [[-(left + 0.5), -(top + 0.5), right + 0.5, bottom + 0.5]]
    )


def test_fgl_of_one_pair_golden():
    left, weight = fgl_targets(BASE[None], TRUTH[None], WF4, 0.0)
    assert left.tolist() == [[2, 1, 2, 2]] and left.dtype == torch.int64
    close(weight, torch.tensor([[0.8, 0.2, 0.4, 0.8]]), 1e-5)
    cross_entropy = fgl_cross_entropy(torch.tensor(TEACHER_0)[None], left, weight)
    close(cross_entropy, torch.tensor([[1.609438, 0.832653, 1.973172, 2.573172]]), 1e-5)
    assert math.log(5) == pytest.approx(1.609438, abs=1e-6)
    close(cross_entropy.sum(), 6.988435, 2e-5)
    box = decode(BASE, edge_offsets(torch.tensor(TEACHER_0), WF4))
    iou = iou_and_giou(to_corners(box), TRUTH)[0]
    close(iou * cross_entropy.sum(), 1.918700, 1e-5)
    # The targets, as offsets, decode to the ground truth.
    close(decode_corners(BASE, torch.tensor([0.1, -0.1, 0.3, 0.1])), TRUTH)


def test_fgl_targets_are_clamped_to_the_table():
    base, truth = offsets_to_truth([0.0, 0.0, 1.7, -3.0])
    left, weight = fgl_targets(base, truth, WF4, 0.0)
    assert left[0, 2:].tolist() == [3, 0] and weight[0, 2:].tolist() == [0.0, 1.0]
    cross_entropy = fgl_cross_entropy(torch.tensor(TEACHER_0)[None], left, weight)
    close(cross_entropy[0, 2:], torch.tensor([0.573172, 0.573172]), 1e-6)


@pytest.mark.parametrize(
    ("offset", "bins", "weights", "value"),
    [(0.0, (2, 3), (1, 0), 0.432653), (-0.5, (1, 2), (1, 0), 2.432653), (0.5, (3, 4), (1, 0), 2.432653),
     (1.0, (3, 4), (0, 1), 2.432653), (-1.0, (0, 1), (1, 0), 2.432653)],
)
def test_fgl_target_on_a_table_value_golden(offset, bins, weights, value):
    base, truth = offsets_to_truth([0.0, offset, 0.0, 0.0])
    left, weight = fgl_targets(base, truth, WF4, 0.0)
    assert (left[0, 1].item(), left[0, 1].item() + 1) == bins and weight[0, 1].item() == weights[0]
    logits = torch.tensor([ZERO, [0, 0, 2, 0, 0], ZERO, ZERO])[None]
    close(logits[0, 1].log_softmax(-1), torch.tensor([-2.432653, -2.432653, -0.432653, -2.432653, -2.432653]), 1e-6)
    close(fgl_cross_entropy(logits, left, weight)[0, 1], value, 1e-6)


def test_fgl_with_the_default_table_golden():
    table = weighting_function(32, 0.5, 0.25)
    base, truth = offsets_to_truth([0.07] * 4)
    left, weight = fgl_targets(base, truth, table, 0.0)
    assert left.tolist() == [[19] * 4]
    close(table[19:21], torch.tensor([0.061433, 0.085098]), 1e-6)
    close(weight, 0.637987, 2e-5)
    logits = torch.zeros(1, 4, 33)
    logits[..., 20], logits[..., 21] = 3.0, 2.0
    close(fgl_cross_entropy(logits, left, weight), 2.982555, 1e-5)
    close(edge_offsets(logits, table), 0.039856, 1e-6)
    uniform = fgl_cross_entropy(torch.zeros(1, 4, 33), left, weight)
    close(uniform, 3.496508, 1e-6)
    close(uniform.sum(), 13.986030, 4e-6)
    ends = {1.25: (31, 0.0), 1.0: (31, 0.0), 0.75: (31, 0.5), -1.0: (0, 1.0), -1.125: (0, 1.0)}
    for offset, (bin_, share) in ends.items():
        left, weight = fgl_targets(*offsets_to_truth([offset] * 4), table, 0.0)
        assert left.tolist() == [[bin_] * 4], offset
        close(weight, share, 1e-6)


def test_fgl_targets_properties():
    gen = torch.Generator().manual_seed(0)
    table = weighting_function(32, 0.5, 0.25)
    base = torch.cat((torch.rand(200, 2, generator=gen), 0.05 + 0.4 * torch.rand(200, 2, generator=gen)), -1)
    low = torch.rand(200, 2, generator=gen) * 0.6
    truth = torch.cat((low, low + 0.02 + 0.35 * torch.rand(200, 2, generator=gen)), -1)
    left, weight = fgl_targets(base, truth, table, 0.0)
    assert left.min() >= 0 and left.max() <= 31 and weight.min() >= 0 and weight.max() <= 1
    # The two bins bracket the clamped target, and their weighted table values give it back.
    offsets = weight * table[left] + (1 - weight) * table[left + 1]
    inside = (offsets.abs() < 1).all(dim=1)
    assert inside.sum() > 20 and (~inside).sum() > 20
    close(decode_corners(base[inside], offsets[inside]), truth[inside], 2e-6)
    # Any distribution with its mass on these two bins in these shares has the same offset.
    logits = torch.full((200, 4, 33), -1e4)
    logits.scatter_(-1, left[..., None], weight.clamp(min=1e-30).log()[..., None])
    logits.scatter_(-1, left[..., None] + 1, (1 - weight).clamp(min=1e-30).log()[..., None])
    close(edge_offsets(logits, table), offsets, 1e-5)
    # A zero size is guarded.
    left, weight = fgl_targets(torch.tensor([[0.5, 0.5, 0.0, 0.0]]), truth[:1], table, 1e-16 / 0.25)
    assert weight.isfinite().all() and set(left[0].tolist()) <= {0, 31}
    assert criterion_for().size_guard == pytest.approx(4e-16)
    assert criterion_for(fdr_c=0.125).size_guard == pytest.approx(8e-16)


# --- distillation -----------------------------------------------------------------------------


def test_union_ratio_golden():
    values = {(10, 290): 0.156613, (160, 4640): 0.156613, (3, 2): 0.550510, (2, 1): 0.585786, (1, 1): 0.5}
    for (matched, unmatched), expected in values.items():
        assert union_ratio(matched, unmatched) == pytest.approx(expected, abs=1e-6)
    assert 1 - union_ratio(10, 290) == pytest.approx(0.843387, abs=1e-6)
    assert 1 - union_ratio(3, 2) == pytest.approx(0.449490, abs=1e-6)
    assert union_ratio(0, 7) == 0 and union_ratio(0, 0) == 0 and union_ratio(5, 0) == 1


def kl_per_edge(student: Tensor, teacher: Tensor) -> Tensor:
    """The softened divergence of every edge on its own, through the function under test."""
    student, teacher = student[:, None].expand(-1, 4, -1), teacher[:, None].expand(-1, 4, -1)
    ones = torch.ones(1)
    return torch.stack([
        ddf_loss(s[None], t[None], ones / 25, ones.bool(), 1.0, 5.0) for s, t in zip(student, teacher)
    ])


def test_ddf_golden():
    student = torch.tensor([STUDENT_0, [ZERO] * 4])
    teacher = torch.tensor([TEACHER_0, TEACHER_1])
    close(kl_per_edge(student[0], teacher[0]), torch.tensor([0, 0.003834, 0.004963, 0.004963]), 1e-6)
    close(kl_per_edge(student[1], teacher[1]), torch.tensor([0.003456, 0, 0.014835, 0]), 1e-6)
    close((teacher[0, 2] / 5).softmax(-1), torch.tensor([0.175032, 0.175032, 0.175032, 0.213785, 0.261118]), 1e-6)
    close((student[0, 2] / 5).softmax(-1), torch.tensor([0.191519, 0.191519, 0.191519, 0.191519, 0.233922]), 1e-6)

    box = decode(BASE, edge_offsets(student[0], WF4))
    iou = iou_and_giou(to_corners(box), TRUTH)[0]
    close(iou, 0.530298)
    weight = torch.stack((iou, torch.tensor(-1.0).sigmoid()))
    matched = torch.tensor([True, False])
    close(25 * weight[0] * kl_per_edge(student[0], teacher[0]), torch.tensor([0, 0.050835, 0.065791, 0.065791]), 2e-6)
    close(25 * weight[1] * kl_per_edge(student[1], teacher[1]), torch.tensor([0.023238, 0, 0.099745, 0]), 2e-6)
    close(ddf_loss(student, teacher, weight, matched, 1.0, 5.0), 0.045604)
    close(ddf_loss(student, teacher, weight, matched, 0.0, 5.0), 0.030746)
    value = ddf_loss(student, teacher, weight, matched, union_ratio(1, 1), 5.0)
    close(value, 0.038175)
    close(1.5 * value, 0.057262)


def test_ddf_of_denoising_slots_golden():
    """Positive, padding, negative, padding: padding slots are in the unmatched mean."""
    student = torch.tensor([STUDENT_0, TEACHER_1, [ZERO] * 4, [ZERO] * 4])
    teacher = torch.tensor([TEACHER_0, TEACHER_1, TEACHER_1, TEACHER_2])
    confidence = torch.tensor(-1.0).sigmoid().item()
    weight = torch.tensor([0.530298, confidence, confidence, confidence])
    matched = torch.tensor([True, False, False, False])
    close(kl_per_edge(student[3], teacher[3]), 0.003456, 1e-6)
    close(ddf_loss(student, teacher, weight, matched, 1.0, 5.0), 0.045604)
    close(ddf_loss(student, teacher, weight, matched, 0.0, 5.0), 0.017995)
    value = ddf_loss(student, teacher, weight, matched, 0.5, 5.0)
    close(value, 0.031799)
    close(1.5 * value, 0.047699)


def test_ddf_properties():
    gen = torch.Generator().manual_seed(0)
    student = torch.randn(2, 6, 4, 9, generator=gen, requires_grad=True)
    teacher = torch.randn(2, 6, 4, 9, generator=gen, requires_grad=True)
    weight, matched = torch.rand(2, 6, generator=gen), torch.rand(2, 6, generator=gen) < 0.4
    value = ddf_loss(student, teacher, weight, matched, 0.3, 5.0)
    assert value > 0
    value.backward()
    assert teacher.grad is None and student.grad.abs().sum() > 0  # the teacher is a constant
    # Exactly zero, with a zero gradient, when the distributions are the same.
    same = ddf_loss(student, student.detach().clone(), weight, matched, 0.3, 5.0)
    assert same.item() == 0 and not same.requires_grad
    assert ddf_loss(student, student, weight, matched, 0.3, 5.0).item() == 0
    # Bounded by the largest single element; independent of the number of queries.
    with torch.no_grad():
        target = (teacher / 5).softmax(-1)
        element = weight[..., None] * 25 * (target * (target.log() - (student / 5).log_softmax(-1))).sum(-1)
        assert 0 <= value <= element.max()
        expected = 0.3 * element[matched].mean() + 0.7 * element[~matched].mean()
        close(value, expected, 1e-6)
        doubled = [torch.cat((t, t), 1) for t in (student, teacher, weight, matched)]
        close(ddf_loss(*doubled, 0.3, 5.0), value, 1e-6)
        # An empty group counts as zero.
        nobody = torch.zeros_like(matched)
        close(ddf_loss(student, teacher, weight, nobody, 0.0, 5.0), element.mean(), 1e-6)
        close(ddf_loss(student, teacher, weight, nobody, 0.4, 5.0), 0.6 * element.mean(), 1e-6)
        close(ddf_loss(student, teacher, weight, ~nobody, 1.0, 5.0), element.mean(), 1e-6)
        # A constant added to the logits of an edge changes nothing.
        close(ddf_loss(student + 3.0, teacher - 2.0, weight, matched, 0.3, 5.0), value, 1e-6)
        # A teacher probability that underflows to zero contributes nothing.
        peaked = torch.zeros(1, 4, 9)
        peaked[..., 0] = 1e5
        everyone = torch.ones(1, dtype=torch.bool)
        assert ddf_loss(torch.zeros(1, 4, 9), peaked, torch.ones(1), everyone, 1.0, 5.0).isfinite()


# --- complete example -------------------------------------------------------------------------


def test_complete_example_golden():
    train, targets = example()
    out = criterion_for(classes=2, **FDR4)({"train": train}, targets)
    expected = {
        "loss": 10.999763, "loss_vfl": 0.303614, "loss_l1": 1.304449, "loss_giou": 1.356235, "loss_fgl": 0.423747,
        "loss_aux": 2.515517, "loss_pre": 1.678737, "loss_enc": 3.346860, "loss_ddf": 0.070605, "loss_dn": 0.0,
        "num_gt": 1.0, "num_union": 2.0, "num_nan": 0.0,
        "iou_pre": (0.6 + 0.719368) / 2, "iou_last": (0.274554 + 0.493790) / 2, "iou_dn_pre": 0.0, "iou_dn_last": 0.0,
    }
    assert list(out) == list(expected)
    assert {k: v.item() for k, v in out.items()} == pytest.approx(expected, abs=1e-5)
    assert all(v.ndim == 0 and v.dtype == torch.float32 for v in out.values())
    last = out["loss_vfl"] + out["loss_l1"] + out["loss_giou"] + out["loss_fgl"]
    close(last, 3.388044, 1e-5)
    close(
        last + out["loss_aux"] + out["loss_pre"] + out["loss_enc"] + out["loss_ddf"] + out["loss_dn"], out["loss"],
        1e-5,
    )
    assert union_ratio(2, 1) == pytest.approx(0.585786, abs=1e-6)


def test_terms_of_the_example_golden():
    """Every weight in turn: the difference to a criterion without it is the term."""
    train, targets = example()

    def total(**cfg):
        out = criterion_for(classes=2, **FDR4, **cfg)({"train": train}, targets)
        return {k: v.item() for k, v in out.items()}

    base = total()
    without_fgl, without_ddf = total(loss_fgl=0.0), total(loss_ddf=0.0)
    assert base["loss_aux"] - without_fgl["loss_aux"] == pytest.approx(0.15 * 4.045369, abs=1e-5)
    assert base["loss_fgl"] == pytest.approx(0.15 * 2.824978, abs=1e-5) and without_fgl["loss_fgl"] == 0
    assert without_ddf["loss_ddf"] == 0
    assert base["loss"] - without_ddf["loss"] == pytest.approx(1.5 * 0.047070, abs=1e-5)
    double = total(loss_class=2.0, loss_l1=10.0, loss_giou=4.0)
    assert double["loss_vfl"] - base["loss_vfl"] == pytest.approx(0.303614, abs=1e-5)
    assert double["loss_l1"] - base["loss_l1"] == pytest.approx(5 * 0.260890, abs=1e-5)
    assert double["loss_giou"] - base["loss_giou"] == pytest.approx(2 * 0.678117, abs=1e-5)
    assert double["loss_pre"] - base["loss_pre"] == pytest.approx(1.678737, abs=1e-5)
    assert double["loss_enc"] - base["loss_enc"] == pytest.approx(3.346860, abs=1e-5)
    assert double["loss_aux"] - base["loss_aux"] == pytest.approx(0.513501 + 5 * 0.124758 + 2 * 0.385710, abs=1e-5)
    only_class = {"loss_l1": 1e-9, "loss_giou": 1e-9, "loss_fgl": 0.0, "loss_ddf": 0.0}
    values = total(**only_class)
    assert values["loss_vfl"] == pytest.approx(0.303614, abs=1e-5)
    assert values["loss_aux"] == pytest.approx(0.513501, abs=1e-5)
    assert values["loss_pre"] == pytest.approx(0.460412, abs=1e-5)
    assert values["loss_enc"] == pytest.approx(1.200645, abs=1e-5)

    # Rows of the table.
    union_boxes = {"dec_1": train["dec_boxes"][0, 0, :2], "dec_2": train["dec_boxes"][1, 0, :2],
                   "pre": train["pre_boxes"][0, :2], "enc": train["enc_boxes"][0, :2]}
    rows = {"dec_1": ([0.179517, 0.07], [0.479068, 0.292351]), "dec_2": ([0.344741, 0.177039], [0.821800, 0.534435]),
            "pre": ([0.13, 0.07], [0.425974, 0.292351]), "enc": ([0.11, 0.33], [0.278424, 0.767791])}
    for name, (l1, giou) in rows.items():
        close((union_boxes[name] - xyxy_to_cxcywh(TRUTH)).abs().sum(-1), torch.tensor(l1))
        close(1 - iou_and_giou(to_corners(union_boxes[name]), TRUTH)[1], torch.tensor(giou))
    left, weight = fgl_targets(train["pre_boxes"][0, :2], TRUTH.expand(2, 4), WF4, 0.0)
    offsets = weight * WF4[left] + (1 - weight) * WF4[left + 1]
    close(offsets, torch.tensor([[0.1, -0.1, 0.3, 0.1], [0.066667, 0.066667, -0.133333, -0.066667]]), 1e-5)
    cross_entropy = fgl_cross_entropy(train["dist_logits"][:, 0, :2], left, weight)
    expected = [
        [[1.609438, 1.104832, 1.904832, 1.904832], [1.609438] * 4],
        [[1.609438, 0.832653, 1.973172, 2.573172], [1.904832, 1.609438, 2.432653, 1.609438]],
    ]
    close(cross_entropy, torch.tensor(expected), 1e-5)
    close(cross_entropy.sum(-1), torch.tensor([[6.523935, 6.437752], [6.988435, 7.556361]]), 2e-5)
    iou = iou_and_giou(to_corners(train["dec_boxes"][:, 0, :2]), TRUTH)[0]
    close(iou * cross_entropy.sum(-1), torch.tensor([[3.459628, 4.631110], [1.918700, 3.731255]]), 2e-5)

    # Distillation: both union queries by the IoU of the first layer's box, the third by its confidence.
    student, teacher = train["dist_logits"][0, 0], train["dist_logits"][1, 0]
    weight = torch.stack((iou[0, 0], iou[0, 1], torch.tensor(-1.0).sigmoid()))
    matched = torch.tensor([True, True, False])
    close(25 * weight[1] * kl_per_edge(student[1], teacher[1]), torch.tensor([0.062159, 0, 0.266799, 0]), 3e-6)
    close(25 * weight[2] * kl_per_edge(student[2], teacher[2]), 0.023238, 2e-6)
    close(ddf_loss(student, teacher, weight, matched, 1.0, 5.0), 0.063922)
    close(ddf_loss(student, teacher, weight, matched, 0.0, 5.0), 0.023238)
    close(ddf_loss(student, teacher, weight, matched, union_ratio(2, 1), 5.0), 0.047070)


# --- criterion --------------------------------------------------------------------------------


def by_hand(train: dict, targets: list[dict], criterion: DfineCriterion) -> dict[str, float]:
    """The loss as plain loops over sets, images and pairs."""
    table = criterion.table.double()
    layers, batch, width, _ = train["dec_logits"].shape
    queries = train["enc_logits"].shape[1]
    slots = width - queries
    scale = torch.tensor([100.0, 80, 100, 80])
    corners = [(t["boxes"] / scale).double() for t in targets]
    num_gt = sum(len(c) for c in corners)
    ordinary = [(train["dec_logits"][i, :, slots:], train["dec_boxes"][i, :, slots:]) for i in range(layers)]
    ordinary.append((train["pre_logits"][:, slots:], train["pre_boxes"][:, slots:]))
    ordinary.append((train["enc_logits"], train["enc_boxes"]))
    dist = train["dist_logits"].double()

    def vfl(logits, pairs_of_image, boxes):
        total = 0.0
        for image in range(batch):
            target = torch.zeros_like(logits[image], dtype=torch.float64)
            positive = torch.zeros_like(target, dtype=torch.bool)
            for g, q in pairs_of_image[image]:
                label = targets[image]["labels"][g]
                target[q, label] = iou_and_giou(to_corners(boxes[image, q].double()), corners[image][g])[0]
                positive[q, label] = True
            total += varifocal_loss(logits[image].double(), target, positive).sum().item()
        return total

    def box_terms(boxes, pairs_of_image, layer_dist, base):
        l1 = giou = fgl = 0.0
        for image in range(batch):
            for g, q in pairs_of_image[image]:
                box, truth = boxes[image, q].double(), corners[image][g]
                l1 += (box - xyxy_to_cxcywh(truth)).abs().sum().item()
                iou, g_iou = iou_and_giou(to_corners(box), truth)
                giou += 1 - g_iou.item()
                if layer_dist is not None:
                    left, weight = fgl_targets(base[image, q].double()[None], truth[None], table, criterion.size_guard)
                    fgl += iou.item() * fgl_cross_entropy(layer_dist[image, q][None], left, weight).sum().item()
        return l1, giou, fgl

    def ddf(layer, first, last, members, ratio):
        confidence = train["dec_logits"][-1].double().sigmoid().amax(-1)
        matched = torch.zeros(batch, width, dtype=torch.bool)
        weight = confidence.clone()
        for image in range(batch):
            for g, q in members[image]:
                matched[image, q] = True
                box = train["dec_boxes"][layer, image, q].double()
                weight[image, q] = iou_and_giou(to_corners(box), corners[image][g])[0]
        cut = slice(first, last)
        return ddf_loss(
            dist[layer][:, cut], dist[-1][:, cut], weight[:, cut], matched[:, cut], ratio, criterion.temperature
        ).item()

    priority = [*reversed(range(layers)), layers, layers + 1]
    own, union = [], []
    for image in range(batch):
        matches = match_image(
            torch.stack([s[0][image] for s in ordinary]), torch.stack([s[1][image] for s in ordinary]),
            xyxy_to_cxcywh(corners[image].float()), targets[image]["labels"], criterion.cost_weights,
        )
        own.append(matches)
        union.append(union_set([matches[s] for s in priority]))
    size = sum(len(u) for u in union)
    totals = []
    for s, (logits, boxes) in enumerate(ordinary):
        l1, giou, fgl = box_terms(
            boxes, union, dist[s][:, slots:] if s < layers else None, train["pre_boxes"][:, slots:]
        )
        totals.append((
            vfl(logits, [own[image][s] for image in range(batch)], boxes) / max(num_gt, 1),
            5 * l1 / max(size, 1), 2 * giou / max(size, 1), 0.15 * fgl / max(size, 1),
        ))
    ratio = union_ratio(size, batch * queries - size)
    shifted = [[(g, q + slots) for g, q in pairs] for pairs in union]
    loss_ddf = 1.5 * sum(ddf(layer, slots, width, shifted, ratio) for layer in range(layers - 1))

    def mean_iou(boxes, pairs_of_image):
        values = [
            iou_and_giou(to_corners(boxes[image, q].double()), corners[image][g])[0].item()
            for image in range(batch) for g, q in pairs_of_image[image]
        ]
        return sum(values) / max(len(values), 1)

    loss_dn = 0.0
    positives = [[] for _ in range(batch)]
    if slots:
        groups = int(train["dn_groups"])
        layout = slot_layout([len(c) for c in corners], groups)
        positives = [
            [(int(layout.gt_index[slot]), slot) for slot in range(slots)
             if layout.real[image, slot] and not layout.negative[slot]]
            for image in range(batch)
        ]
        normaliser = max(num_gt * groups, 1)
        assert sum(len(p) for p in positives) == num_gt * groups
        sets = [(train["dec_logits"][i, :, :slots], train["dec_boxes"][i, :, :slots]) for i in range(layers)]
        sets.append((train["pre_logits"][:, :slots], train["pre_boxes"][:, :slots]))
        for s, (logits, boxes) in enumerate(sets):
            l1, giou, fgl = box_terms(
                boxes, positives, dist[s][:, :slots] if s < layers else None, train["pre_boxes"][:, :slots]
            )
            loss_dn += (vfl(logits, positives, boxes) + 5 * l1 + 2 * giou + 0.15 * fgl) / normaliser
        loss_dn += 1.5 * sum(ddf(layer, 0, slots, positives, ratio) for layer in range(layers - 1))

    sums = [sum(t) for t in totals]
    return {
        "loss": sum(sums) + loss_ddf + loss_dn, "loss_vfl": totals[layers - 1][0], "loss_l1": totals[layers - 1][1],
        "loss_giou": totals[layers - 1][2], "loss_fgl": totals[layers - 1][3], "loss_aux": sum(sums[: layers - 1]),
        "loss_pre": sums[layers], "loss_enc": sums[layers + 1], "loss_ddf": loss_ddf, "loss_dn": loss_dn,
        "num_gt": float(num_gt), "num_union": float(size), "num_nan": 0.0,
        "iou_pre": mean_iou(ordinary[layers][1], union), "iou_last": mean_iou(ordinary[layers - 1][1], union),
        "iou_dn_pre": mean_iou(train["pre_boxes"], positives),
        "iou_dn_last": mean_iou(train["dec_boxes"][-1], positives),
    }


@pytest.mark.parametrize(
    ("counts", "groups", "layers"),
    [([2, 3], 0, 3), ([2, 3], 2, 3), ([3, 0, 1], 1, 2), ([0, 0], 0, 3), ([1], 4, 1), ([9, 2], 1, 3), ([2, 2], 3, 4)],
)
def test_criterion_equals_its_definition_as_loops(counts, groups, layers):
    train, targets = random_case(counts, layers=layers, groups=groups, seed=len(counts) + groups)
    criterion = criterion_for()
    out = criterion({"train": train}, targets)
    expected = by_hand(train, targets, criterion)
    assert list(out) == list(expected)
    assert {k: v.item() for k, v in out.items()} == pytest.approx(expected, rel=2e-5, abs=2e-5)
    if groups == 0 or sum(counts) == 0:
        assert out["loss_dn"].item() == 0
    else:
        assert out["loss_dn"].item() > 0
    if layers == 1:
        assert out["loss_ddf"].item() == 0 and out["loss_aux"].item() == 0
    assert out["num_union"] <= min(len(counts) * 6, (layers + 2) * sum(counts))


def test_normalisers():
    """Class terms by the number of objects, box terms by the size of the union, both at least one."""
    train, targets = random_case([2, 3], requires_grad=True)
    criterion = criterion_for()
    out = criterion({"train": train}, targets)
    assert out["num_gt"].item() == 5 and 5 <= out["num_union"].item() <= 12
    assert out["loss"].requires_grad and not any(v.requires_grad for k, v in out.items() if k != "loss")
    # The order of the images changes nothing.
    flipped = {k: v.flip(1 if k.startswith(("dec", "dist")) else 0) if v.ndim > 1 else v for k, v in train.items()}
    other = criterion({"train": flipped}, targets[::-1])
    assert {k: v.item() for k, v in other.items()} == pytest.approx({k: v.item() for k, v in out.items()}, rel=1e-5)


def test_no_objects():
    train, targets = random_case([0, 0], requires_grad=True)
    out = criterion_for()({"train": train}, targets)
    assert all(v.isfinite() for v in out.values())
    zero = ("loss_l1", "loss_giou", "loss_fgl", "loss_dn", "num_gt", "num_union", "num_nan", *IOU_MEANS)
    assert all(out[k].item() == 0 for k in zero)
    assert out["loss_vfl"] > 0 and out["loss_pre"] > 0 and out["loss_enc"] > 0
    assert out["loss_ddf"] > 0  # every query is unmatched and weighted by its confidence
    out["loss"].backward()
    assert train["dec_logits"].grad.abs().sum() > 0 and train["dist_logits"].grad[:-1].abs().sum() > 0
    assert train["dist_logits"].grad[-1].abs().sum() == 0
    for key in ("pre_boxes", "enc_boxes", "dec_boxes"):
        assert train[key].grad is None or train[key].grad.abs().sum() == 0
    # Target tensors of other shapes for "no boxes".
    empty = [
        {"boxes": torch.zeros(0), "labels": torch.zeros(0)},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)},
    ]
    again = criterion_for()({"train": train}, empty)
    assert again["loss"].item() == pytest.approx(out["loss"].item())


def test_more_objects_than_queries():
    train, targets = random_case([9, 2], queries=4)
    out = criterion_for()({"train": train}, targets)
    assert out["num_gt"].item() == 11 and out["num_union"].item() <= 8 and out["num_nan"].item() == 0
    assert all(v.isfinite() for v in out.values())


def test_duplicate_ground_truths():
    train, targets = random_case([2], requires_grad=True)
    targets[0]["boxes"][1] = targets[0]["boxes"][0]
    targets[0]["labels"][1] = targets[0]["labels"][0]
    out = criterion_for()({"train": train}, targets)
    assert out["loss"].isfinite() and out["num_union"] >= 2 and out["num_nan"] == 0


def test_gradient_reaches_exactly_the_entries_in_use():
    train, targets = random_case([2, 1], groups=2, requires_grad=True)
    out = criterion_for()({"train": train}, targets)
    out["loss"].backward()
    layout = slot_layout([2, 1], 2)
    slots = layout.real.shape[1]
    assert slots == 8
    # Class logits: every entry, padding slots included; only a matched entry without overlap has none.
    for key in ("dec_logits", "pre_logits", "enc_logits"):
        assert (train[key].grad != 0).float().mean() > 0.9, key
    padding = ~layout.real[1]
    assert (train["dec_logits"].grad[:, 1, :slots][:, padding] != 0).all()
    assert (train["pre_logits"].grad[1, :slots][padding] != 0).all()
    # Boxes: the positive slots and the union queries.
    positive = layout.real & ~layout.negative
    for key in ("dec_boxes", "pre_boxes"):
        gradient = train[key].grad.abs().sum(-1)
        gradient = gradient if gradient.ndim == 3 else gradient[None]
        assert ((gradient[:, :, :slots] > 0) == positive).all(), key
        used = gradient[:, :, slots:] > 0
        assert (used == used[0]).all() and int(used[0].sum()) == int(out["num_union"])
    assert int((train["enc_boxes"].grad.abs().sum(-1) > 0).sum()) == int(out["num_union"])
    # Distributions of the layers before the last: through the distillation every query whose weight is not zero,
    # so every slot that is not positive and every query outside the union.
    students = train["dist_logits"].grad[:-1].abs().sum(dim=(-1, -2)) > 0
    assert students[:, :, :slots][:, ~positive].all() and students.float().mean() > 0.6
    outside = ~(train["enc_boxes"].grad.abs().sum(-1) > 0)
    assert students[:, :, slots:][:, outside].all()
    last = train["dist_logits"].grad[-1].abs().sum(dim=(-1, -2)) > 0
    assert not (last[:, :slots] & ~positive).any() and last[:, :slots].any()  # FGL only, weighted by the IoU
    assert not (last[:, slots:] & outside).any() and last[:, slots:].any()


def difference_of_gradients(key: str, **cfg) -> dict[str, Tensor]:
    """Gradient of the loss with the default weights minus that with ``cfg``."""
    gradients = []
    for options in ({}, cfg):
        train, targets = random_case([2, 3], groups=1, requires_grad=True)
        criterion_for(**options)({"train": train}, targets)["loss"].backward()
        gradients.append({k: v.grad for k, v in train.items() if v.is_floating_point() and v.requires_grad})
    return {k: gradients[0][k] - gradients[1][k] for k in gradients[0]}


def test_fgl_passes_gradient_to_the_distributions_only():
    difference = difference_of_gradients("loss_fgl", loss_fgl=0.0)
    assert difference["dist_logits"].abs().sum() > 0
    for key in ("dec_boxes", "pre_boxes", "enc_boxes", "dec_logits", "pre_logits", "enc_logits"):
        assert difference[key].abs().max() == 0, key  # neither the IoU weight nor the targets


def test_ddf_passes_gradient_to_the_students_only():
    difference = difference_of_gradients("loss_ddf", loss_ddf=0.0)
    assert (difference["dist_logits"][:-1].abs().sum(dim=(-1, -2)) > 0).float().mean() > 0.6
    assert difference["dist_logits"][-1].abs().max() == 0  # the teacher
    for key in ("dec_boxes", "pre_boxes", "enc_boxes", "dec_logits", "pre_logits", "enc_logits"):
        assert difference[key].abs().max() == 0, key  # neither the IoU weight nor the confidence


def test_class_gradient_is_weight_times_error():
    train, targets = random_case([2, 1], requires_grad=True)
    tiny = {"loss_l1": 1e-30, "loss_giou": 1e-30, "loss_fgl": 0.0, "loss_ddf": 0.0}
    out = criterion_for(**tiny)({"train": train}, targets)
    out["loss"].backward()
    logits = train["enc_logits"].detach()
    gradient = train["enc_logits"].grad * 3  # the normaliser
    p = logits.sigmoid()
    negative = torch.isclose(gradient, 0.75 * p**3, atol=1e-6, rtol=1e-4)
    assert int((~negative).sum()) <= 3  # the matched entries, with weight t and error p - t
    matched = gradient[~negative] / (p[~negative] - gradient[~negative].sign() * 0).clamp(min=1e-9)
    assert matched.isfinite().all()
    assert train["enc_boxes"].grad.abs().max() < 1e-20  # the IoU target is a constant


def test_degenerate_boxes():
    """A box without area: IoU 0, no FGL, no matched distillation weight, but L1 and GIoU as usual."""
    train, targets = random_case([1], queries=1, layers=2, requires_grad=True)
    with torch.no_grad():
        train["dec_boxes"][0, 0, 0] = torch.tensor([0.5, 0.5, -0.2, 0.3])
    criterion = criterion_for()
    out = criterion({"train": train}, targets)
    assert out["num_union"].item() == 1 and out["num_nan"].item() == 0 and all(v.isfinite() for v in out.values())
    out["loss"].backward()
    assert train["dist_logits"].grad[0].abs().sum() == 0  # FGL and matched distillation weight are zero
    assert train["dec_boxes"].grad[0].abs().sum() > 0  # L1
    without = criterion_for(loss_fgl=0.0, loss_ddf=0.0)({"train": train}, targets)
    assert out["loss_aux"].item() == pytest.approx(without["loss_aux"].item(), abs=1e-6)
    truth = xyxy_to_cxcywh(targets[0]["boxes"] / torch.tensor([100.0, 80, 100, 80]))[0]
    l1 = (train["dec_boxes"][0, 0, 0].detach() - truth).abs().sum().item()
    assert l1 > abs(-0.2 - truth[2].item())  # the raw numbers, negative width included


def test_values_that_are_not_finite_are_replaced_and_counted():
    train, targets = random_case([1], queries=1, layers=2)
    clean = criterion_for()({"train": train}, targets)
    assert clean["num_nan"].item() == 0
    train["enc_boxes"][0, 0, 0] = math.nan
    out = criterion_for()({"train": train}, targets)
    assert out["num_nan"].item() == 3  # class, L1 and GIoU term of the selection
    assert out["loss_enc"].item() == 0 and out["loss"].isfinite()
    for key in ("loss_vfl", "loss_l1", "loss_giou", "loss_fgl", "loss_aux", "loss_pre", "loss_ddf"):
        assert out[key].item() == pytest.approx(clean[key].item(), rel=1e-6), key
    assert out["loss"].item() == pytest.approx(clean["loss"].item() - clean["loss_enc"].item(), rel=1e-5)

    # An infinity becomes the largest finite number.
    train, targets = random_case([1], queries=1, layers=2)
    train["pre_boxes"][0, 0, 2] = math.inf
    out = criterion_for()({"train": train}, targets)
    assert out["num_nan"].item() >= 1 and out["loss_pre"].item() == torch.finfo(torch.float32).max
    assert not out["loss"].isnan()

    # Distribution logits: the distribution terms of that layer and of the layers it teaches or learns from.
    train, targets = random_case([2, 1], groups=1)
    train["dist_logits"][0, 0, 0, 0, 0] = math.nan  # a denoising slot, first layer
    out = criterion_for()({"train": train}, targets)
    assert out["num_nan"].item() == 2 and out["loss"].isfinite()  # FGL and distillation of the slots
    assert out["loss_ddf"].item() > 0 and out["loss_dn"].item() > 0


def test_loss_with_mixed_precision_inputs():
    train, targets = random_case([2, 1], groups=1)
    expected = criterion_for()({"train": train}, targets)
    half = {**train, **{k: train[k].to(torch.bfloat16) for k in ("dec_logits", "pre_logits", "enc_logits")}}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = criterion_for()({"train": half}, targets)
    assert all(v.dtype == torch.float32 for v in out.values())
    assert out["loss"].item() == pytest.approx(expected["loss"].item(), rel=0.05)


def test_mean_iou_entries_are_not_part_of_the_loss():
    train, targets = random_case([2, 1], groups=2, requires_grad=True)
    out = criterion_for()({"train": train}, targets)
    assert list(out)[-4:] == list(IOU_MEANS)
    assert all(not out[k].requires_grad and out[k].ndim == 0 and 0 <= out[k] <= 1 for k in IOU_MEANS)
    parts = ("loss_vfl", "loss_l1", "loss_giou", "loss_fgl", "loss_aux", "loss_pre", "loss_enc", "loss_ddf", "loss_dn")
    torch.testing.assert_close(out["loss"].detach(), sum(out[k] for k in parts), rtol=1e-5, atol=0)
    # A positive slot that is moved onto its object raises the mean of the slots, and only that.
    truth = xyxy_to_cxcywh(targets[0]["boxes"] / torch.tensor([100.0, 80, 100, 80]))
    moved = {k: v.detach().clone() for k, v in train.items()}
    moved["dec_boxes"][-1, 0, 0] = truth[0]  # the first positive slot of the first object
    again = criterion_for()({"train": moved}, targets)
    assert again["iou_dn_last"] > out["iou_dn_last"]
    for key in ("iou_pre", "iou_last", "iou_dn_pre", "num_union", "loss_pre", "loss_enc"):
        assert again[key].item() == out[key].item(), key


def test_mean_iou_entries_stay_finite():
    train, targets = random_case([1], queries=1, layers=2, groups=1)
    train["pre_boxes"][0, :, 0] = math.nan
    out = criterion_for()({"train": train}, targets)
    assert out["iou_pre"].item() == 0 and out["iou_dn_pre"].item() == 0
    assert out["iou_last"].isfinite() and out["iou_dn_last"].isfinite() and out["num_nan"] > 0


def test_an_infinite_term_is_counted_once_and_becomes_the_largest_number():
    """Two large class logits of queries without a match: their sum overflows, nothing is not a number."""
    train, targets = random_case([2, 1])
    for target in targets:
        target["labels"].zero_()
    clean = criterion_for()({"train": train}, targets)
    train["enc_logits"][0, :2, 3] = 3e38
    out = criterion_for()({"train": train}, targets)
    assert out["num_nan"].item() == 1 and clean["num_nan"].item() == 0
    assert out["loss_enc"].item() == torch.finfo(torch.float32).max
    for key in ("loss_vfl", "loss_l1", "loss_giou", "loss_fgl", "loss_aux", "loss_pre", "loss_ddf", "loss_dn"):
        assert out[key].item() == pytest.approx(clean[key].item(), rel=1e-6), key
    assert not out["loss"].isnan()


def test_matching_cost_floors_the_size_of_a_degenerate_box():
    """A box of negative width is a vertical line in the GIoU term and keeps its raw numbers in the L1 term."""
    logits = torch.tensor([[0.7, -2.3]])
    boxes = torch.tensor([[0.8, 0.4, -0.2, 0.3]])
    cost = matching_cost(logits, boxes, xyxy_to_cxcywh(TRUTH)[None], torch.tensor([0]))
    assert cost.shape == (1, 1)
    close(cost[0, 0], 2 * -0.358311 + 5 * 0.79 + 2 * 0.393939, 5e-6)
    assert abs(cost.item() - (2 * -0.358311 + 5 * 0.79 + 2 * 0.204545)) > 0.3  # not the plain conversion


# --- denoising slots --------------------------------------------------------------------------


def test_denoising_terms_are_divided_by_the_number_of_positive_slots():
    """Two groups of the same values give the loss of one group."""
    train, targets = random_case([2, 1], groups=1, seed=3)
    slots = 4

    def repeat(value: Tensor, axis: int) -> Tensor:
        head, tail = value.narrow(axis, 0, slots), value.narrow(axis, slots, value.shape[axis] - slots)
        return torch.cat((head, head, tail), axis)

    with_slots = [k for k in train if k not in ("size", "dn_groups") and not k.startswith("enc")]
    doubled = {**train, **{k: repeat(train[k], 2 if k.startswith(("dec", "dist")) else 1) for k in with_slots}}
    doubled["dn_groups"] = torch.tensor(2)
    first = criterion_for()({"train": train}, targets)
    second = criterion_for()({"train": doubled}, targets)
    assert {k: v.item() for k, v in second.items()} == pytest.approx({k: v.item() for k, v in first.items()}, rel=1e-5)


def test_ordinary_terms_do_not_depend_on_the_denoising_slots():
    train, targets = random_case([2, 1], groups=2)
    slots = 8
    with_slots = [k for k in train if k not in ("size", "dn_groups") and not k.startswith("enc")]
    cut = {**train, **{k: train[k].narrow(2 if k.startswith(("dec", "dist")) else 1, slots, 6) for k in with_slots}}
    cut["dn_groups"] = torch.tensor(0)
    with_slots = criterion_for()({"train": train}, targets)
    without = criterion_for()({"train": cut}, targets)
    assert without["loss_dn"].item() == 0 and with_slots["loss_dn"].item() > 0
    for key in without:
        if key not in ("loss", "loss_dn", "iou_dn_pre", "iou_dn_last"):
            assert without[key].item() == pytest.approx(with_slots[key].item(), rel=1e-6), key
    assert without["iou_dn_pre"] == 0 == without["iou_dn_last"] and with_slots["iou_dn_pre"] > 0
    assert with_slots["loss"].item() == pytest.approx(without["loss"].item() + with_slots["loss_dn"].item(), rel=1e-5)


def test_padding_slots_count_in_the_class_and_distillation_terms_only():
    train, targets = random_case([2, 1], groups=1, requires_grad=True)
    criterion_for()({"train": train}, targets)["loss"].backward()
    padding = ~slot_layout([2, 1], 1).real[1]  # slots 1 and 3 of the second image
    assert padding.tolist() == [False, True, False, True]
    assert (train["dec_logits"].grad[:, 1, :4][:, padding] != 0).all()
    assert (train["pre_logits"].grad[1, :4][padding] != 0).all()
    assert train["dec_boxes"].grad[:, 1, :4][:, padding].abs().sum() == 0
    assert train["pre_boxes"].grad[1, :4][padding].abs().sum() == 0
    assert (train["dist_logits"].grad[:-1, 1, :4][:, padding].abs().sum(dim=(-1, -2)) > 0).all()
    assert train["dist_logits"].grad[-1, 1, :4][padding].abs().sum() == 0


@pytest.mark.parametrize(
    ("groups", "message"), [(2, "do not fit 2 group"), (0, "do not fit 0 group"), (None, "lacks dn_groups")]
)
def test_slot_layout_must_fit(groups, message):
    train, targets = random_case([2, 1], groups=1)
    train["dn_groups"] = None if groups is None else torch.tensor(groups)
    with pytest.raises(ValueError, match=message):
        criterion_for()({"train": train}, targets)


# --- interface --------------------------------------------------------------------------------


def test_criterion_defaults():
    assert CRITERION_DEFAULTS == {
        "cost_class": 2.0, "cost_l1": 5.0, "cost_giou": 2.0, "loss_class": 1.0, "loss_l1": 5.0, "loss_giou": 2.0,
        "loss_fgl": 0.15, "loss_ddf": 1.5, "distill_temperature": 5.0,
    }
    criterion = DfineCriterion(3, {})
    assert criterion.cost_weights == CostWeights(2.0, 5.0, 2.0) and criterion.bins == 32
    assert criterion.temperature == 5.0
    assert torch.equal(criterion.table, weighting_function(32, 0.5, 0.25))
    assert dict(criterion.state_dict()) == {} and list(criterion.parameters()) == []
    assert torch.equal(DfineCriterion(3, {"fdr_c": 0.125}).table, weighting_function(32, 0.5, 0.125))


@pytest.mark.parametrize(
    ("key", "value"),
    [("cost_class", -1.0), ("cost_l1", "5"), ("cost_giou", math.nan), ("loss_class", 0.0), ("loss_l1", -5.0),
     ("loss_giou", 0), ("loss_giou", True), ("loss_fgl", -0.1), ("loss_fgl", math.inf), ("loss_ddf", "1.5"),
     ("loss_ddf", -1), ("distill_temperature", 0.0), ("distill_temperature", -5), ("distill_temperature", None),
     ("fdr_bins", 5), ("fdr_a", 0.0), ("fdr_c", -1.0)],
)
def test_invalid_criterion_options(key, value):
    with pytest.raises(ValueError, match=f"^{key} must be"):
        DfineCriterion(3, {key: value})


def test_zero_weights_that_are_allowed():
    DfineCriterion(3, {"loss_fgl": 0, "loss_ddf": 0.0, "cost_class": 0, "cost_l1": 0.0})
    with pytest.raises(ValueError, match="must not all be 0"):
        DfineCriterion(3, {"cost_class": 0, "cost_l1": 0, "cost_giou": 0})


def test_inputs_of_the_wrong_form():
    train, targets = random_case([2, 1])
    criterion = criterion_for()
    with pytest.raises(ValueError, match="training mode only"):
        criterion({"logits": train["dec_logits"][-1]}, targets)
    for key in ("dist_logits", "pre_boxes", "size"):
        with pytest.raises(ValueError, match=f"lacks {key}"):
            criterion({"train": {k: v for k, v in train.items() if k != key}}, targets)
    with pytest.raises(ValueError, match="batch size 2 but there are 1 targets"):
        criterion({"train": train}, targets[:1])
    with pytest.raises(ValueError, match="4 classes, expected 5"):
        criterion_for(classes=5)({"train": train}, targets)
    with pytest.raises(ValueError, match="9 bins per edge, expected fdr_bins \\+ 1 = 33"):
        DfineCriterion(4, {})({"train": train}, targets)
    short = {**train, "enc_logits": torch.zeros(2, 7, 4), "enc_boxes": torch.rand(2, 7, 4)}
    with pytest.raises(ValueError, match="fewer than the 7 selected"):
        criterion({"train": short}, targets)

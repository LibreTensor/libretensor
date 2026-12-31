"""SimOTA assignment and criterion of the YOLOX family."""

from __future__ import annotations

import math

import pytest
import torch

from helpers import make_target, random_raw
from libretensor.boxes import pairwise_iou
from libretensor.models.grid import build_grid, decode_boxes, encode_boxes, flatten_raw, grid_for_raw
from libretensor.models.matching import dynamic_k_match, in_box_mask
from libretensor.models.yolox import loss as loss_module
from libretensor.models.yolox.assign import (
    DYNAMIC_K_TOPQ,
    assign_image,
    centre_region_mask,
    classification_cost,
    total_cost,
)
from libretensor.models.yolox.loss import YoloxCriterion
from libretensor.models.yolox.postprocess import yolox_postprocess

PRIOR = -4.595120  # logit of 0.01


def assign_neutral(gt):
    """``(fg, matched_gt, grid)`` on a 128 x 128 input where every anchor predicts its own cell with logits 0."""
    grid = build_grid([(16, 16), (8, 8), (4, 4)])
    count = grid.strides.shape[0]
    pred = decode_boxes(torch.tensor([0.5, 0.5, 0.0, 0.0]).expand(count, 4), grid.corners, grid.strides)
    labels = torch.zeros(len(gt), dtype=torch.int64)
    return *assign_image(gt, labels, pred, torch.zeros(count, 2), grid), grid


def test_centre_region_per_level():
    # Box centre (120, 110): the centre region reaches 20, 40 and 80 px on the three levels.
    grid = build_grid([(28, 28), (14, 14), (7, 7)])
    gt = torch.tensor([[100.0, 100.0, 140.0, 120.0]])
    in_centre, in_box = centre_region_mask(gt, grid), in_box_mask(gt, grid.centres)
    expected = {  # stride: candidate x, candidate y, how many of them are inside the box
        8: ([108, 116, 124, 132], [92, 100, 108, 116, 124], 8),
        16: ([88, 104, 120, 136, 152], [72, 88, 104, 120, 136], 3),
        32: ([48, 80, 112, 144, 176], [48, 80, 112, 144, 176], 1),
    }
    for stride, (xs, ys, inside) in expected.items():
        mask = in_centre[0] & (grid.strides == stride)
        points = grid.centres[mask]
        assert points[:, 0].unique().tolist() == xs
        assert points[:, 1].unique().tolist() == ys
        assert len(points) == len(xs) * len(ys)
        assert int((mask & in_box[0]).sum()) == inside
    assert int(in_centre.sum()) == 70
    assert int((in_centre & in_box).sum()) == 12


# softplus(x) = ln(1 + e^x): sp(-2) = 0.126928, sp(-1) = 0.313262, sp(0) = ln 2, sp(1) = 1.313262, sp(2) = 2.126928.
@pytest.mark.parametrize(
    "logits, label, cost_cls",
    [
        ([0.0], 0, 0.693147),
        ([0.0, 0.0], 0, 1.386294),
        ([2.0, -1.0, 0.0], 0, 1.133337),  # sp(-2) + sp(-1) + sp(0)
        ([2.0, -1.0, 0.0], 1, 4.133337),  # sp(2) + sp(1) + sp(0)
        ([PRIOR] * 80, 17, 5.399147),  # -ln 0.01 - 79 ln 0.99
    ],
    ids=["one-class", "two-classes", "best-class", "wrong-class", "prior"],
)
def test_cost_values(logits, label, cost_cls):
    cls = classification_cost(torch.tensor([logits]), torch.tensor([label]))
    assert cls.item() == pytest.approx(cost_cls, abs=1e-5)
    iou = torch.tensor([[0.5]])
    inside = total_cost(cls, iou, torch.tensor([[True]]))
    outside = total_cost(cls, iou, torch.tensor([[False]]))
    assert inside.item() == pytest.approx(cost_cls + 3 * math.log(2), abs=1e-5)
    assert outside.item() == pytest.approx(cost_cls + 3 * math.log(2) + 1e4, abs=2e-3)


def test_classification_cost_equals_summed_bce():
    torch.manual_seed(0)
    cls, labels = torch.randn(7, 5) * 3, torch.tensor([4, 0, 2])
    one_hot = torch.nn.functional.one_hot(labels, 5).float()
    direct = torch.nn.functional.binary_cross_entropy_with_logits(
        cls.expand(3, 7, 5), one_hot[:, None].expand(3, 7, 5), reduction="none"
    ).sum(dim=-1)
    torch.testing.assert_close(classification_cost(cls, labels), direct, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize("channel, sign", [(1, -1), (0, 1), (2, 1)], ids=["true", "wrong-0", "wrong-2"])
def test_classification_cost_is_strictly_monotonic(channel, sign):
    values = torch.linspace(-6, 6, 25)
    logits = torch.tensor([0.3, -0.7, 1.1]).repeat(len(values), 1)
    logits[:, channel] = values
    cost = classification_cost(logits, torch.tensor([1]))[0]
    assert (sign * cost.diff() > 0).all()


def test_assignment_is_invariant_to_objectness():
    raw = random_raw(9, 1, seed=5, requires_grad=False)
    flat, grid = flatten_raw(raw), grid_for_raw(raw)
    targets = [make_target([[10, 10, 60, 50], [30, 20, 90, 100]], [0, 3])]
    criterion = YoloxCriterion(4, {})
    expected = criterion._assign(flat, grid, targets)
    assert expected[0].any()
    for obj in (torch.full_like(flat[..., 4], -20.0), torch.full_like(flat[..., 4], 20.0), -5 * flat[..., 4]):
        changed = flat.clone()
        changed[..., 4] = obj
        for got, want in zip(criterion._assign(changed, grid, targets), expected):
            assert torch.equal(got, want)


@pytest.mark.parametrize("obj_better, obj_worse", [(10.0, -10.0), (-10.0, 10.0), (PRIOR, PRIOR)])
def test_higher_iou_wins_at_prior_logits_whatever_the_objectness(obj_better, obj_worse):
    grid = build_grid([(16, 16), (8, 8), (4, 4)])
    flat = torch.zeros(1, len(grid.strides), 85)
    flat[..., :2] = 0.5
    flat[..., 4] = PRIOR
    flat[..., 5:] = PRIOR + 0.01 * torch.randn(flat[..., 5:].shape, generator=torch.Generator().manual_seed(0))
    better, worse = 6 * 16 + 6, 7 * 16 + 7  # stride 8, both centres inside the box
    # Same box with the height scaled: IoU 0.9 and 0.6; every other anchor is below 0.5.
    boxes = torch.tensor([[40.0, 41.6, 72.0, 70.4], [40.0, 46.4, 72.0, 65.6]])
    index = torch.tensor([better, worse])
    flat[0, index, :4] = encode_boxes(boxes, grid.corners[index], grid.strides[index])
    flat[0, index, 4] = torch.tensor([obj_better, obj_worse])
    criterion = YoloxCriterion(80, {"dynamic_k_topq": 1})  # one positive: the cheapest anchor
    fg, _, _ = criterion._assign(flat, grid, [make_target([[40, 40, 72, 72]], [7])])
    assert fg[0].nonzero()[:, 0].tolist() == [better]


def single_positive(params, cells, boxes, logits):
    """Flat index of the only positive for the ground truth (0, 0, 128, 128) of class 0.

    The stride-8 ``cells`` (column, row) predict ``boxes`` with the given class-0 ``logits``; all
    other anchors predict their own cell (IoU at most 1/16) with class logits 0.
    """
    grid = build_grid([(16, 16), (8, 8), (4, 4)])
    flat = torch.zeros(1, len(grid.strides), 7)
    flat[..., :2] = 0.5
    index = torch.tensor([j * 16 + i for i, j in cells])
    flat[0, index, :4] = encode_boxes(torch.tensor(boxes), grid.corners[index], grid.strides[index])
    flat[0, index, 5] = torch.tensor(logits)
    criterion = YoloxCriterion(2, {"dynamic_k_topq": 1, **params})  # one positive: the cheapest candidate
    fg, _, _ = criterion._assign(flat, grid, [make_target([[0, 0, 128, 128]], [0])])
    (positive,) = fg[0].nonzero()[:, 0].tolist()
    return positive


@pytest.mark.parametrize("params, reached", [({}, False), ({"center_radius": 4.5}, False), ({"center_radius": 4.6}, True)])
def test_center_radius_setting_limits_the_candidates(params, reached):
    # Cell (3, 8) has the centre (28, 68), 36 px = 4.5 strides left of the box centre (64, 64).
    # Its prediction is perfect, so it is the positive exactly when the centre region contains it (strictly).
    positive = single_positive(params, [(3, 8)], [[0.0, 0.0, 128.0, 128.0]], [0.0])
    assert (positive == 8 * 16 + 3) is reached


@pytest.mark.parametrize("params, winner", [({}, 0), ({"iou_cost_weight": 0.5}, 1)])
def test_iou_cost_weight_setting_balances_the_cost(params, winner):
    # IoU 0.9 with true-class logit 0 against IoU 0.6 with logit 1. The class cost differs by
    # softplus(0) - softplus(-1) = 0.380, -ln IoU by ln(0.9 / 0.6) = 0.405: 3 * 0.405 > 0.380 > 0.5 * 0.405.
    cells = [(7, 7), (8, 8)]
    boxes = [[0.0, 0.0, 128.0, 115.2], [0.0, 0.0, 128.0, 76.8]]
    i, j = cells[winner]
    assert single_positive(params, cells, boxes, [0.0, 1.0]) == j * 16 + i


def test_cost_is_bounded_so_the_penalty_dominates():
    cost_cls = torch.tensor([[1e8, 0.0]])
    cost = total_cost(cost_cls, torch.tensor([[0.0, 1.0]]), torch.tensor([[True, False]]))
    assert cost[0, 0] == 1000.0
    assert cost[0, 0] < cost[0, 1]


def test_assign_image_equals_matching_over_all_anchors():
    raw = random_raw(9, 1, seed=3, requires_grad=False)
    flat, grid = flatten_raw(raw)[0], grid_for_raw(raw)
    gt = torch.tensor([[10.0, 10, 60, 50], [30, 20, 90, 100], [100, 100, 104, 103]])
    labels = torch.tensor([0, 3, 1])
    pred = decode_boxes(flat[:, :4], grid.corners, grid.strides)
    fg, matched_gt = assign_image(gt, labels, pred, flat[:, 5:], grid)

    iou = pairwise_iou(gt, pred)
    cost = total_cost(classification_cost(flat[:, 5:], labels), iou, in_box_mask(gt, grid.centres))
    expected_fg, expected_gt = dynamic_k_match(cost, iou, centre_region_mask(gt, grid), DYNAMIC_K_TOPQ)
    assert torch.equal(fg, expected_fg)
    assert torch.equal(matched_gt, expected_gt)


@pytest.mark.parametrize(
    "box",
    [
        [65.0, 65.0, 66.5, 66.0],  # smaller than a cell, no anchor centre inside
        [0.0, 0.0, 30.0, 20.0],  # touches the corner
        [127.0, 40.0, 128.0, 60.0],  # thin, on the right border
        [96.0, 96.0, 160.0, 160.0],  # centre exactly on the image corner
        [0.0, 0.0, 128.0, 128.0],  # whole image
    ],
)
def test_every_single_object_gets_a_positive(box):
    fg, matched_gt, _ = assign_neutral(torch.tensor([box]))
    assert fg.any()
    assert (matched_gt[fg] == 0).all()


def test_assignment_prefers_anchors_inside_the_box():
    fg, _, grid = assign_neutral(torch.tensor([[40.0, 40.0, 48.0, 48.0]]))
    assert grid.centres[fg].tolist() == [[44.0, 44.0]]


@pytest.mark.parametrize("gt", [torch.zeros(0, 4), torch.tensor([[1000.0, 1000.0, 1010.0, 1010.0]])],
                         ids=["no-object", "out-of-reach"])
def test_no_positives_without_a_reachable_object(gt):
    fg, matched_gt, _ = assign_neutral(gt)
    assert not fg.any() and (matched_gt == -1).all()


def test_first_of_two_identical_ground_truths_gets_the_anchors():
    fg, matched_gt, _ = assign_neutral(torch.tensor([[20.0, 20.0, 60.0, 60.0]] * 2))
    assert fg.any() and (matched_gt[fg] == 0).all()


@pytest.mark.parametrize("box_loss", ["iou", "giou"])
def test_loss_values_with_one_positive(monkeypatch, box_loss):
    # Six anchors: 4 + 1 + 1. Anchor 0 decodes to (0, 0, 8, 8); the ground truth
    # (0, 0, 8, 16) contains it, so IoU = GIoU = 0.5.
    raw = [torch.zeros(1, 7, 1, 4), torch.zeros(1, 7, 1, 1), torch.zeros(1, 7, 1, 1)]
    for out in raw:
        out[:, 4] = PRIOR
    raw[0][0, :, 0, 0] = torch.tensor([0.5, 0.5, 0, 0, 0, 0, 0])

    def stub(*args, **kwargs):
        fg = torch.tensor([True] + [False] * 5)
        return fg, torch.where(fg, 0, -1)

    monkeypatch.setattr(loss_module, "assign_image", stub)
    criterion = YoloxCriterion(2, {"box_loss": box_loss})
    targets = [make_target([[0, 0, 8, 16]], [0])]
    out = criterion(tuple(raw), targets)
    assert out["loss_box"].item() == pytest.approx(5 * 0.5, abs=1e-4)
    assert out["loss_obj"].item() == pytest.approx(0.743399, abs=1e-4)  # ln 2 - 5 ln 0.99
    assert out["loss_cls"].item() == pytest.approx(2 * math.log(2), abs=1e-4)
    assert out["loss_l1"].item() == 0
    assert out["num_pos"].item() == 1
    assert out["loss"].item() == pytest.approx(4.629693, abs=1e-4)

    # L1: targets are (0.5, 1.0, 0, ln 2), raw is (0.5, 0.5, 0, 0).
    criterion.l1_enabled = True
    out = criterion(tuple(raw), targets)
    assert out["loss_l1"].item() == pytest.approx(0.5 + math.log(2), abs=1e-4)
    assert out["loss"].item() == pytest.approx(4.629693 + 0.5 + math.log(2), abs=1e-4)


# IoU part: 6/7 + 1 + 2/3. GIoU part: 1.079365 + 1.2 + 0.666667. Both times 5 / 3.
@pytest.mark.parametrize("box_loss, weighted_box", [("iou", 4.206349), ("giou", 4.910053)])
def test_loss_values_with_several_positives(monkeypatch, box_loss, weighted_box):
    """Three positives in two images; each predicts its own stride-8 cell.

    - image 0, anchor 0 (0, 0, 8, 8),   object (4, 4, 12, 12): IoU 16/112, GIoU 1/7 - 32/144
    - image 1, anchor 2 (16, 0, 24, 8), object (28, 0, 36, 8): IoU 0,      GIoU -32/160
    - image 1, anchor 3 (24, 0, 32, 8), object (28, 0, 36, 8): IoU 1/3,    GIoU 1/3
    """
    raw = [torch.zeros(2, 7, 1, 4), torch.zeros(2, 7, 1, 1), torch.zeros(2, 7, 1, 1)]
    for out in raw:
        out[:, 4] = PRIOR
    raw[0][0, :, 0, 0] = torch.tensor([0.5, 0.5, 0, 0, 2, 1, -1])
    raw[0][1, :, 0, 2] = torch.tensor([0.5, 0.5, 0, 0, -1, 0, 0])
    raw[0][1, :, 0, 3] = torch.tensor([0.5, 0.5, 0, 0, 3, 2, 0])

    masks = iter([[True, False, False, False, False, False], [False, False, True, True, False, False]])

    def stub(*args, **kwargs):
        fg = torch.tensor(next(masks))
        return fg, torch.where(fg, 0, -1)

    monkeypatch.setattr(loss_module, "assign_image", stub)
    criterion = YoloxCriterion(2, {"box_loss": box_loss, "l1_from_start": True})
    out = criterion(tuple(raw), [make_target([[4, 4, 12, 12]], [0]), make_target([[28, 0, 36, 8]], [1])])
    assert out["num_pos"].item() == 3
    assert out["loss_box"].item() == pytest.approx(weighted_box, abs=1e-4)
    # BCE(2; 1/7) + BCE(-1; 0) + BCE(3; 1/3) + 9 background anchors
    # = 1.841214 + 0.313262 + 2.048587 + 9 * 0.010050; the target is the plain IoU for both box losses.
    assert out["loss_obj"].item() == pytest.approx(4.293516 / 3, abs=1e-4)
    # (softplus(-1) + softplus(-1)) + 2 ln 2 + (softplus(2) + ln 2)
    assert out["loss_cls"].item() == pytest.approx((0.626523 + 1.386294 + 2.820075) / 3, abs=1e-4)
    # Centre offsets in cells: (0.5 + 0.5) + 1.5 + 0.5; the sizes agree.
    assert out["loss_l1"].item() == pytest.approx(1.0, abs=1e-4)
    assert out["loss"].item() == pytest.approx(weighted_box + 1.431172 + 1.610964 + 1.0, abs=2e-4)


def test_loss_value_without_objects():
    raw = [torch.zeros(1, 7, n, n) for n in (80, 40, 20)]
    for out in raw:
        out[:, 4] = PRIOR
    out = YoloxCriterion(2, {"l1_from_start": True})(tuple(raw), [make_target()])
    assert out["loss"].item() == pytest.approx(84.4228, abs=1e-2)  # -8400 ln 0.99
    for name in ("loss_box", "loss_cls", "loss_l1", "num_pos"):
        assert out[name].item() == 0


SOME = make_target([[10, 10, 60, 50], [70, 60, 120, 110]], [0, 2])
TINY = make_target([[65, 65, 66.5, 66]], [1])
BORDER = make_target([[0, 100, 40, 128]], [1])
UNREACHABLE = make_target([[1000, 1000, 1010, 1010]], [0])


@pytest.mark.parametrize(
    "targets, has_positives",
    [
        ([SOME, SOME], True),
        ([SOME, make_target()], True),
        ([make_target(), make_target()], False),
        ([TINY, make_target()], True),
        ([BORDER, TINY], True),
        ([UNREACHABLE, make_target()], False),
    ],
    ids=["full", "one-empty", "all-empty", "tiny", "border", "no-candidate"],
)
@pytest.mark.parametrize("box_loss", ["iou", "giou"])
def test_loss_is_finite_with_gradients(targets, has_positives, box_loss):
    raw = random_raw(8)
    out = YoloxCriterion(3, {"box_loss": box_loss, "l1_from_start": True})(raw, targets)
    assert out["loss"].shape == () and torch.isfinite(out["loss"])
    assert (out["num_pos"].item() > 0) == has_positives
    parts = sum(out[name] for name in ("loss_box", "loss_obj", "loss_cls", "loss_l1"))
    torch.testing.assert_close(out["loss"].detach(), parts)
    assert all(not value.requires_grad for name, value in out.items() if name != "loss")
    out["loss"].backward()
    for level in raw:
        assert torch.isfinite(level.grad).all()
        assert (level.grad[:, 4] != 0).all()  # objectness is trained everywhere
    box_and_class_grad = sum(level.grad[:, [0, 1, 2, 3, 5, 6, 7]].abs().sum() for level in raw)
    assert (box_and_class_grad > 0) == has_positives


def test_box_gradient_only_at_positives_and_reaches_every_level():
    # Every anchor predicts the object slightly too large, with the same IoU on all levels.
    box = torch.tensor([[32.0, 32.0, 96.0, 96.0]])
    raw = [torch.zeros(1, 8, n, n) for n in (16, 8, 4)]
    grid = grid_for_raw(raw)
    good = encode_boxes(box.expand(len(grid.strides), 4), grid.corners, grid.strides)
    good[:, 2:] += 0.05
    offset = 0
    for out in raw:
        count = out.shape[2] * out.shape[3]
        out[0, :4] = good[offset : offset + count].T.reshape(4, *out.shape[2:])
        offset += count
        out.requires_grad_()
    # IoU = exp(-0.1), so k = floor(10 * 0.905) = 9; confident logits make three anchors per level the cheapest.
    with torch.no_grad():
        for out in raw:
            centre = out.shape[2] // 2
            for j, i in ((centre - 1, centre - 1), (centre - 1, centre), (centre, centre)):
                out[0, 4:, j, i] = torch.tensor([6.0, -6.0, 6.0, -6.0])
    result = YoloxCriterion(3, {})(tuple(raw), [make_target(box.tolist(), [1])])
    result["loss"].backward()
    positives = 0
    for out in raw:
        at = out.grad[0, :4].abs().sum(0) > 0
        assert int(at.sum()) == 3
        positives += int(at.sum())
    assert positives == result["num_pos"].item() == 9


def test_assignment_and_objectness_target_are_detached(monkeypatch):
    seen = []
    original = loss_module.assign_image

    def spy(*args, **kwargs):
        tensors = [*args[:4], *args[4]]
        seen.append(([a.requires_grad for a in tensors], original(*args, **kwargs)))
        return seen[-1][1]

    monkeypatch.setattr(loss_module, "assign_image", spy)
    raw = random_raw(8, 1)
    criterion = YoloxCriterion(3, {})
    criterion.box_loss_weight = 0.0
    criterion(raw, [SOME])["loss"].backward()
    flags, assignment = seen[0]
    assert not any(flags)
    assert not any(t.requires_grad for t in assignment)
    # Without the box term nothing may reach the box channels through the IoU target.
    assert all((level.grad[:, :4] == 0).all() for level in raw)


def test_loss_under_autocast_equals_float32():
    raw = random_raw(8)
    targets = [SOME, make_target()]
    criterion = YoloxCriterion(3, {"l1_from_start": True})
    plain = criterion(raw, targets)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = criterion(raw, targets)
        low = criterion(tuple(level.to(torch.bfloat16) for level in raw), targets)
    assert mixed["loss"].dtype == low["loss"].dtype == torch.float32
    assert torch.equal(plain["loss"], mixed["loss"])
    assert torch.isfinite(low["loss"])
    low["loss"].backward()
    assert all(torch.isfinite(level.grad).all() for level in raw)


@pytest.mark.parametrize("value", [-1e4, 1e4])
def test_extreme_raw_values_stay_finite(value):
    raw = tuple(torch.full((1, 8, n, n), value, requires_grad=True) for n in (16, 8, 4))
    out = YoloxCriterion(3, {"l1_from_start": True})(raw, [SOME])
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert all(torch.isfinite(level.grad).all() for level in raw)


@pytest.mark.parametrize(
    "cfg, total_epochs, l1_enabled",
    [
        ({"final_epochs": 2}, 5, [False, False, False, True, True]),
        ({"final_epochs": 0}, 2, [False, False]),
        ({"final_epochs": 0, "l1_from_start": True}, 2, [True, True]),
    ],
)
def test_l1_is_switched_on_in_the_final_epochs(cfg, total_epochs, l1_enabled):
    criterion = YoloxCriterion(3, cfg)
    states = []
    for epoch in range(total_epochs):
        criterion.on_epoch_start(epoch, total_epochs)
        states.append(criterion.l1_enabled)
    assert states == l1_enabled


def test_wrong_number_of_classes_raises():
    with pytest.raises(ValueError, match="channels"):
        YoloxCriterion(4, {})(random_raw(8), [SOME, SOME])


@pytest.mark.parametrize(
    "key, values",
    [
        ("box_loss", ["l2", "IoU", None, ["iou"]]),
        ("box_loss_weight", [0, -5, "5", True, math.nan, math.inf]),
        ("center_radius", [0.0, -1, "2.5", True, [2.5]]),
        ("iou_cost_weight", [0, -3.0, "3", False]),
        ("dynamic_k_topq", [0, -1, 2.9, 10.0, "10", True]),
        ("final_epochs", [-1, 1.5, "15", True]),
        ("l1_from_start", ["false", "true", 0, 1, None]),
    ],
)
def test_invalid_criterion_values_raise_and_name_the_key(key, values):
    for value in values:
        with pytest.raises(ValueError, match=f"^{key} must be"):
            YoloxCriterion(3, {key: value})


def test_boundary_criterion_values_are_accepted():
    criterion = YoloxCriterion(3, {
        "box_loss_weight": 5, "center_radius": 1, "iou_cost_weight": 1, "dynamic_k_topq": 1,
        "final_epochs": 0, "l1_from_start": False,
    })
    assert criterion.l1_enabled is False
    assert (criterion.box_loss_weight, criterion.center_radius, criterion.dynamic_k_topq) == (5.0, 1.0, 1)


def test_free_raw_tensors_can_be_optimised_to_the_targets():
    targets = [SOME, make_target([[20, 30, 100, 90], [4, 4, 24, 20]], [1, 0])]
    raw = random_raw(8, seed=1)
    criterion = YoloxCriterion(3, {"l1_from_start": True})
    optimiser = torch.optim.Adam(raw, lr=0.1)
    history = []
    for _ in range(200):
        optimiser.zero_grad()
        loss = criterion(raw, targets)["loss"]
        loss.backward()
        optimiser.step()
        history.append(loss.item())
    assert history[-1] < 0.1 * history[0]

    detections = yolox_postprocess(raw, score_thr=0.25, nms_iou=0.45, max_det=100)
    for detected, wanted in zip(detections, targets):
        assert len(detected["boxes"]) >= len(wanted["boxes"])
        iou = pairwise_iou(wanted["boxes"], detected["boxes"])
        best_iou, best = iou.max(dim=1)
        assert (best_iou > 0.5).all()
        assert torch.equal(detected["labels"][best], wanted["labels"])

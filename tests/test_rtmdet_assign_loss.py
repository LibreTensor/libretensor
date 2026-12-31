"""Dynamic soft label assignment and criterion of the RTMDet family."""

from __future__ import annotations

import math

import pytest
import torch

from helpers import make_target, random_raw, reference_match
from libretensor.boxes import pairwise_iou
from libretensor.models.grid import build_grid, decode_boxes, encode_boxes, flatten_raw, grid_for_raw
from libretensor.models.matching import dynamic_k_match, in_box_mask
from libretensor.models.rtmdet import loss as loss_module
from libretensor.models.rtmdet.assign import (
    DYNAMIC_K_TOPQ,
    assign_image,
    candidate_mask,
    centre_cell_mask,
    centre_cost,
    centre_distance,
    classification_cost,
    regression_cost,
    total_cost,
)
from libretensor.models.rtmdet.loss import CRITERION_DEFAULTS, RtmdetCriterion, quality_focal_loss
from libretensor.models.rtmdet.postprocess import rtmdet_postprocess

PRIOR = -4.595120  # logit of the initial class probability 0.01
CELL = (0.5, 0.5, 0.0, 0.0)  # raw box of the cell itself


def level_sizes(size):
    return [(size[0] // s, size[1] // s) for s in (8, 16, 32)]


def uniform_raw(classes, size, logit=PRIOR):
    """Every anchor predicts its own cell with the same logits."""
    raw = tuple(torch.full((1, 4 + classes, h, w), logit) for h, w in level_sizes(size))
    for out in raw:
        out[:, :4] = torch.tensor(CELL)[None, :, None, None]
    return raw


def set_anchor(raw, a, values, image=0):
    """Write the raw vector of flat anchor index ``a``."""
    for out in raw:
        rows, cols = out.shape[2:]
        if a < rows * cols:
            out[image, :, a // cols, a % cols] = torch.tensor(values, dtype=torch.float32)
            return
        a -= rows * cols
    raise IndexError(a)


SOME = make_target([[10, 10, 60, 50], [70, 60, 120, 110]], [0, 2])
TINY = make_target([[65, 65, 66.5, 66]], [1])
BORDER = make_target([[0, 100, 40, 128]], [1])
CORNER = make_target([[128, 128, 128, 128]], [0])  # degenerate, centre on the image corner


def assign_raw(raw, tgt):
    flat, grid = flatten_raw(raw)[0], grid_for_raw(raw)
    pred = decode_boxes(flat[:, :4], grid.corners, grid.strides)
    sizes = [tuple(out.shape[2:]) for out in raw]
    return assign_image(tgt["boxes"], tgt["labels"], pred, flat[:, 4:], grid, sizes)


def all_costs(raw, tgt):
    """``(cost, iou)`` of every pair, candidate or not: ``[G, A]`` each."""
    flat, grid = flatten_raw(raw)[0], grid_for_raw(raw)
    iou = pairwise_iou(tgt["boxes"], decode_boxes(flat[:, :4], grid.corners, grid.strides))
    distance = centre_distance(tgt["boxes"], grid.centres, grid.strides)
    cost = total_cost(
        classification_cost(flat[:, 4:], tgt["labels"], iou), regression_cost(iou), centre_cost(distance)
    )
    return cost, iou


def logit(p):
    return math.log(p / (1 - p))


def test_in_box_candidates_and_distances():
    sizes = level_sizes((224, 224))
    grid = build_grid(sizes)
    gt = torch.tensor([[100.0, 100.0, 140.0, 120.0]])
    expected = [377, 378, 379, 380, 405, 406, 407, 408, 874, 875, 876, 1004]
    assert in_box_mask(gt, grid.centres)[0].nonzero()[:, 0].tolist() == expected
    assert candidate_mask(gt, grid.centres, sizes)[0].nonzero()[:, 0].tolist() == expected  # no fallback
    # Anchor centres (116, 108), (108, 108), (108, 116), (120, 104), (104, 104), (112, 112); box centre (120, 110).
    dist = centre_distance(gt, grid.centres, grid.strides)[0, [378, 377, 405, 875, 874, 1004]]
    offsets = [(4, 2, 8), (12, 2, 8), (12, 6, 8), (0, 6, 16), (16, 6, 16), (8, 2, 32)]  # |dx|, |dy|, stride
    want = torch.tensor([math.hypot(dx, dy) / stride for dx, dy, stride in offsets])
    torch.testing.assert_close(dist, want, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "box, in_box, candidates",
    [
        ((41, 41, 43, 43), [], [45, 74, 83]),
        ((17, 17, 31, 31), [18, 19, 26, 27, 69], [18, 19, 26, 27, 69, 80]),
        ((13, 13, 19, 19), [80], [18, 69, 80]),
    ],
    ids=["no level covered", "stride 32 missing", "only stride 32 covered"],
)
def test_centre_cell_is_added_on_every_level_without_an_in_box_anchor(box, in_box, candidates):
    sizes = level_sizes((64, 64))
    grid = build_grid(sizes)
    gt = torch.tensor([box], dtype=torch.float32)
    assert in_box_mask(gt, grid.centres)[0].nonzero()[:, 0].tolist() == in_box
    assert candidate_mask(gt, grid.centres, sizes)[0].nonzero()[:, 0].tolist() == candidates


def test_no_fallback_on_a_level_with_an_in_box_anchor():
    """Only rounding tells: the centre x, just below 8, rounds to 8 and so to the next cell, whose
    centre (12, 4) is not strictly inside the box.
    """
    sizes = level_sizes((64, 64))
    grid = build_grid(sizes)
    gt = torch.tensor([[4 - 2**-22, 2.0, 12.0, 6.0]])
    assert centre_cell_mask(gt, sizes)[0].nonzero()[:, 0].tolist() == [1, 64, 80]
    assert candidate_mask(gt, grid.centres, sizes)[0].nonzero()[:, 0].tolist() == [0, 64, 80]


def reference_candidates(box, sizes):
    """The candidate rule with Python loops: one bool per anchor, in flattened order."""
    x1, y1, x2, y2 = box
    result = []
    for (rows, cols), s in zip(sizes, (8, 16, 32)):
        cells = [(i, j) for j in range(rows) for i in range(cols)]
        inside = [x1 < (i + 0.5) * s < x2 and y1 < (j + 0.5) * s < y2 for i, j in cells]
        if not any(inside):
            centre = (
                min(max((x1 + x2) / 2 // s, 0), cols - 1),
                min(max((y1 + y2) / 2 // s, 0), rows - 1),
            )
            inside = [cell == centre for cell in cells]
        result += inside
    return result


def test_candidates_match_the_scalar_reference():
    sizes = level_sizes((64, 96))
    grid = build_grid(sizes)
    gen = torch.Generator().manual_seed(0)
    # Quarter pixels: exact in float32, and box edges often coincide with anchor centres.
    corner = torch.randint(0, 4 * 64, (400, 2), generator=gen) / 4
    side = torch.randint(1, 4 * 40, (400, 2), generator=gen) / 4
    gt = torch.cat((corner, corner + side), dim=1).minimum(torch.tensor([96.0, 64.0, 96.0, 64.0]))
    in_box = in_box_mask(gt, grid.centres)
    levels = torch.stack([level.any(dim=1) for level in in_box.split([r * c for r, c in sizes], dim=1)], dim=1)
    assert (levels.any(dim=1) & ~levels.all(dim=1)).sum() > 50  # fallback on some levels only
    assert candidate_mask(gt, grid.centres, sizes).tolist() == [reference_candidates(g, sizes) for g in gt.tolist()]


def test_fallback_on_the_far_border_is_clamped_to_the_map():
    # Non-square input 64 x 96; degenerate boxes whose centre is exactly on the right or bottom border.
    sizes = level_sizes((64, 96))
    grid = build_grid(sizes)
    gt = torch.tensor([[96.0, 20.0, 96.0, 22.0], [50.0, 64.0, 52.0, 64.0], [0.0, 0.0, 2.0, 2.0]])
    cells = [[2 * 12 + 11, 96 + 1 * 6 + 5, 120 + 0 + 2], [7 * 12 + 6, 96 + 3 * 6 + 3, 120 + 3 + 1], [0, 96, 120]]
    for mask in (centre_cell_mask(gt, sizes), candidate_mask(gt, grid.centres, sizes)):
        assert [row.nonzero()[:, 0].tolist() for row in mask] == cells


def test_centre_cost_values():
    dist = torch.tensor([0.0, 0.5, 1, 3, 4, 5, 10, 12])
    want = torch.tensor([0.001, 0.003162, 0.01, 1, 10, 100, 1e7, 1e7])
    torch.testing.assert_close(centre_cost(dist), want, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "z, iou, dist, cls, reg, ctr, total, tol",
    [
        # total = cls + 3 * reg + ctr, with reg = -ln(iou) and ctr = 10^(min(dist, 10) - 3)
        (0, 0.5, 0, 0, 0.693147, 0.001, 2.080442, 1e-5),
        (0, 0.5, 3, 0, 0.693147, 1.0, 3.079442, 1e-5),
        (2, 0.5, 1, 0.163412, 0.693147, 0.01, 2.252853, 1e-5),
        (-2, 0.5, 1, 0.163412, 0.693147, 0.01, 2.252853, 1e-5),
        (0, 1.0, 0, 0.173287, 0, 0.001, 0.174287, 1e-5),
        (PRIOR, 0.0625, 0.5, 0.000819, 2.772589, 0.003162, 8.321748, 1e-5),
        (3, 0.9, 4, 0.000964, 0.105361, 10.0, 10.317045, 1e-5),
        (0, 0, 12, 0.173287, 16.118096, 1e7, 10000048.5, 1),
    ],
)
def test_cost_values(z, iou, dist, cls, reg, ctr, total, tol):
    iou = torch.tensor([[float(iou)]])
    cost_cls = classification_cost(torch.tensor([[7.0, z, -3.0]]), torch.tensor([1]), iou)
    cost_reg = regression_cost(iou)
    cost_ctr = centre_cost(torch.tensor([[float(dist)]]))
    assert cost_cls.item() == pytest.approx(cls, abs=1e-5)
    assert cost_reg.item() == pytest.approx(reg, abs=1e-5)
    assert cost_ctr.item() == pytest.approx(ctr, abs=1e-5)
    assert total_cost(cost_cls, cost_reg, cost_ctr).item() == pytest.approx(total, abs=tol)


def cls_cost_curve(logits, iou):
    logits = torch.as_tensor(logits, dtype=torch.float32)[:, None]
    return classification_cost(logits, torch.tensor([0]), torch.as_tensor(iou).float().expand(1, len(logits)))[0]


def test_classification_cost_properties():
    z = torch.linspace(-8, 8, 65)
    for y in (0.0, 0.2, 0.5, 0.9, 1.0):
        assert (cls_cost_curve(z, y) >= 0).all()
    y = torch.tensor([0.1, 0.5, 0.75])
    assert cls_cost_curve(y.logit(), y).abs().max() < 1e-9  # zero when the probability equals the IoU
    torch.testing.assert_close(cls_cost_curve(z, 0.5), cls_cost_curve(-z, 0.5))


def test_classification_cost_uses_only_the_ground_truth_class():
    gen = torch.Generator().manual_seed(0)
    logits, iou, labels = torch.randn(6, 4, generator=gen), torch.rand(2, 6, generator=gen), torch.tensor([3, 1])
    cost = classification_cost(logits, labels, iou)
    assert cost.shape == (2, 6)
    changed = logits.clone()
    changed[:, [0, 2]] = 9.0
    assert torch.equal(classification_cost(changed, labels, iou), cost)
    changed[:, 3] = 9.0  # class of ground truth 0 only
    got = classification_cost(changed, labels, iou)
    assert (got[0] != cost[0]).all() and torch.equal(got[1], cost[1])


@pytest.mark.parametrize("iou", [0.25, 0.6, 0.9, 1.0])
def test_classification_cost_direction_in_the_true_class_logit(iou):
    """A more confident true class is cheaper up to probability = IoU, dearer beyond (over-confident)."""
    z = torch.linspace(-7, 7, 141)
    cost = cls_cost_curve(z, iou)
    below, above = z.sigmoid() < iou, z.sigmoid() > iou
    assert (cost[below].diff() < 0).all()
    assert (cost[above].diff() > 0).all()


def test_total_cost_direction_in_iou_depends_on_the_class_probability():
    """Only a sufficiently confident anchor gets cheaper with every IoU gain. At the initial probability
    0.01 the soft-label term grows faster than 3 * -ln(IoU) falls once the IoU exceeds about 0.6.
    """
    iou = torch.linspace(0.05, 1, 96)

    def total(z):
        return cls_cost_curve([z] * len(iou), iou) + 3 * regression_cost(iou)

    for z in (0.0, 2.0, 5.0):
        assert (total(z).diff() < 0).all()
    at_prior = total(PRIOR)
    assert iou[at_prior.argmin()].item() == pytest.approx(0.605, abs=0.02)
    assert at_prior[-1] > at_prior[iou.sub(0.3).abs().argmin()]


def test_assign_image_equals_computation_over_all_anchors():
    raw = random_raw(8, 1, seed=3, requires_grad=False)
    tgt = make_target([[10, 10, 60, 50], [30, 20, 90, 100], [100, 100, 104, 103]], [0, 3, 1])
    result = assign_raw(raw, tgt)
    cost, iou = all_costs(raw, tgt)
    cand = candidate_mask(tgt["boxes"], grid_for_raw(raw).centres, level_sizes((128, 128)))
    fg, matched = dynamic_k_match(cost, iou, cand, DYNAMIC_K_TOPQ)
    assert torch.equal(result.fg, fg)
    assert torch.equal(result.matched_gt, matched)
    assert torch.equal(result.matched_iou[fg], iou[matched[fg], fg.nonzero()[:, 0]])
    assert (result.matched_iou[~fg] == 0).all()


@pytest.mark.parametrize(
    "box",
    [
        [65.0, 65.0, 66.5, 66.0],  # no anchor centre inside: fallback
        [0.0, 0.0, 30.0, 20.0],  # touches the corner
        [127.0, 40.0, 128.0, 60.0],  # thin, on the right border: fallback
        [96.0, 96.0, 160.0, 160.0],  # centre exactly on the image corner
        [0.0, 0.0, 128.0, 128.0],  # whole image
    ],
)
def test_every_single_object_gets_a_positive(box):
    result = assign_raw(uniform_raw(2, (128, 128)), make_target([box], [0]))
    assert result.fg.any()
    assert (result.matched_gt[result.fg] == 0).all()


def test_assignment_of_empty_and_duplicate_ground_truths():
    raw = uniform_raw(2, (128, 128))
    result = assign_raw(raw, make_target())
    assert not result.fg.any() and (result.matched_gt == -1).all() and (result.matched_iou == 0).all()
    assert result.matched_gt.dtype == torch.int64 and result.matched_iou.dtype == torch.float32
    result = assign_raw(raw, make_target([[20, 20, 60, 60]] * 2, [1, 1]))
    assert result.fg.any() and (result.matched_gt[result.fg] == 0).all()


def two_object_example():
    """Two objects; anchors 18, 69 and 80 overlap the first, anchor 45 the second."""
    raw = uniform_raw(2, (64, 64))
    set_anchor(raw, 18, (1.75, 1.0, math.log(3), math.log(3), -3.0, 2.0))
    set_anchor(raw, 45, (*CELL, -1.0, PRIOR))
    set_anchor(raw, 69, (0.5, 0.5, math.log(2), math.log(2), -2.0, 1.0))
    set_anchor(raw, 80, (*CELL, -1.0, 0.5))
    return raw, make_target([[8, 8, 40, 40], [41, 41, 43, 43]], [1, 0])


def test_two_object_example_assignment():
    raw, tgt = two_object_example()
    result = assign_raw(raw, tgt)
    assert result.fg.nonzero()[:, 0].tolist() == [18, 45, 69]
    assert result.matched_gt[result.fg].tolist() == [0, 1, 0]
    want = torch.tensor([528 / 1072, 4 / 64, 1.0])  # intersection / union
    torch.testing.assert_close(result.matched_iou[result.fg], want, atol=1e-5, rtol=0)

    cost, _ = all_costs(raw, tgt)
    want = torch.tensor([0.023658, 2.301779, 2.858659, 8.450813])
    torch.testing.assert_close(cost[0, [69, 18, 80, 9]], want, atol=1e-5, rtol=0)
    want = torch.tensor([8.336038, 12.478154, 16.637375])
    torch.testing.assert_close(cost[1, [45, 74, 83]], want, atol=1e-5, rtol=0)


def test_two_object_example_loss():
    raw, tgt = two_object_example()
    out = RtmdetCriterion(2, {})(raw, [tgt])
    assert set(out) == {"loss", "loss_cls", "loss_box", "num_pos"}
    assert out["num_pos"].item() == 3
    # Each over 3 positives: 0.612785 from the four edited anchors (values in the next test) plus 160 background
    # logits of 1.005e-6, and 2 * ((1 - 0.477831) + (1 - 0.0625) + 0) from the GIoUs.
    assert out["loss_cls"].item() == pytest.approx(0.204315, abs=1e-5)
    assert out["loss_box"].item() == pytest.approx(0.973112, abs=1e-5)
    assert out["loss"].item() == pytest.approx(1.177428, abs=1e-5)


def test_quality_focal_loss_values():
    z = torch.tensor([2.0, -3.0, -1.0, PRIOR, 1.0, -2.0, -1.0, 0.5])
    y = torch.tensor([0.492537, 0, 0.0625, 0, 1.0, 0, 0, 0])
    want = torch.tensor([0.172129, 0.000109, 0.016014, 0.000001, 0.022658, 0.001804, 0.022658, 0.377412])
    torch.testing.assert_close(quality_focal_loss(z, y), want, atol=1e-6, rtol=0)


def test_quality_focal_loss_gradient_flows_through_both_factors():
    z = torch.tensor([-1.0, 2.0, 0.3], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0.7, 0.2, 0.0], dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda z: quality_focal_loss(z, y), z)
    quality_focal_loss(z, y).sum().backward()
    p = z.detach().sigmoid()
    bce = -(y * p.log() + (1 - y) * (1 - p).log())
    # d/dz [(p - y)^2 * BCE] = 2 (p - y) p (1 - p) BCE + (p - y)^3
    torch.testing.assert_close(z.grad, 2 * (p - y) * p * (1 - p) * bce + (p - y) ** 3)


def test_empty_target_loss():
    # Every logit contributes 0.01^2 * -ln(0.99) = 1.005e-6: 8400 anchors * 80 classes, then 84 * 2.
    out = RtmdetCriterion(80, {})(uniform_raw(80, (640, 640)), [make_target()])
    assert out["loss"].item() == pytest.approx(0.675382, abs=1e-4)
    assert out["loss_box"].item() == out["num_pos"].item() == 0
    out = RtmdetCriterion(2, {})(uniform_raw(2, (64, 64)), [make_target()])
    assert out["loss"].item() == pytest.approx(0.000169, abs=1e-6)


def scalar_iou_giou(p, g):
    iw = max(0.0, min(p[2], g[2]) - max(p[0], g[0]))
    ih = max(0.0, min(p[3], g[3]) - max(p[1], g[1]))
    inter = iw * ih
    union = (p[2] - p[0]) * (p[3] - p[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter
    hull = (max(p[2], g[2]) - min(p[0], g[0])) * (max(p[3], g[3]) - min(p[1], g[1]))
    iou = inter / (union + 1e-7)
    return iou, iou - (hull - union) / (hull + 1e-7)


def scalar_qfl(z, y):
    p = 1 / (1 + math.exp(-z))
    return (y - p) ** 2 * (max(z, 0) - z * y + math.log1p(math.exp(-abs(z))))


def reference_loss(raw, targets, *, w_box=2.0, lam=3.0, alpha=10.0, beta=3.0, topq=10):
    """Decoding, assignment and loss with Python loops in double precision."""
    cls_sum = box_sum = 0.0
    num_pos = 0
    for image, tgt in enumerate(targets):
        anchors = []  # (i, j, stride, predicted box, logits)
        for out, s in zip(raw, (8, 16, 32)):
            for j in range(out.shape[2]):
                for i in range(out.shape[3]):
                    tx, ty, tw, th, *logits = out[image, :, j, i].tolist()
                    cx, cy = (i + tx) * s, (j + ty) * s
                    bw, bh = s * math.exp(min(tw, 8)), s * math.exp(min(th, 8))
                    anchors.append((i, j, s, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), logits))
        gts, labels = tgt["boxes"].tolist(), tgt["labels"].tolist()
        cost, iou, cand = [], [], []
        for g, lab in zip(gts, labels):
            gx, gy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
            row_iou = [scalar_iou_giou(box, g)[0] for *_, box, _ in anchors]
            row_cost = []
            for (i, j, s, _, logits), y in zip(anchors, row_iou):
                dist = math.hypot((i + 0.5) * s - gx, (j + 0.5) * s - gy) / s
                row_cost.append(
                    scalar_qfl(logits[lab], y) - lam * math.log(max(y, 1e-7)) + alpha ** (min(dist, 10) - beta)
                )
            cost.append(row_cost)
            iou.append(row_iou)
            cand.append(reference_candidates(g, [tuple(out.shape[2:]) for out in raw]))
        matched = reference_match(cost, iou, cand, topq) if gts else [-1] * len(anchors)
        for a, (*_, box, logits) in enumerate(anchors):
            g = matched[a]
            for c, z in enumerate(logits):
                cls_sum += scalar_qfl(z, iou[g][a] if g >= 0 and c == labels[g] else 0.0)
            if g >= 0:
                num_pos += 1
                box_sum += 1 - scalar_iou_giou(box, gts[g])[1]
    n = max(num_pos, 1)
    return {"loss_cls": cls_sum / n, "loss_box": w_box * box_sum / n, "num_pos": num_pos}


REFERENCE_TARGETS = [
    make_target([[10, 10, 60, 50], [30, 20, 90, 80], [65, 65, 66.5, 66]], [0, 2, 1]),
    make_target(),
    make_target([[70, 5, 95.5, 64], [13, 13, 19, 19]], [1, 0]),  # the second: in-box anchor on stride 32 only
]


@pytest.mark.parametrize("seed", range(4))
def test_criterion_matches_the_scalar_reference(seed):
    """With the default settings and with every setting changed."""
    raw = random_raw(7, 3, (64, 96), seed=seed, requires_grad=False)
    grid = grid_for_raw(raw)
    gen = torch.Generator().manual_seed(seed)
    for image, tgt in enumerate(REFERENCE_TARGETS):  # every anchor predicts a disturbed copy of some object
        boxes = tgt["boxes"] if len(tgt["boxes"]) else torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        chosen = boxes[torch.randint(len(boxes), (len(grid.strides),), generator=gen)]
        coded = encode_boxes(chosen, grid.corners, grid.strides) + 0.3 * torch.randn(len(chosen), 4, generator=gen)
        logits = flatten_raw(raw)[image, :, 4:]
        for a, row in enumerate(torch.cat((coded, logits), dim=1).tolist()):
            set_anchor(raw, a, row, image)
    params = {}, {"w_box": 1.5, "lam": 0.7, "alpha": 3.0, "beta": 1.5, "topq": 4}
    configs = {}, {
        "box_loss_weight": 1.5, "iou_cost_weight": 0.7, "center_cost_alpha": 3, "center_cost_beta": 1.5,
        "dynamic_k_topq": 4,
    }
    for param, cfg in zip(params, configs):
        want = reference_loss(raw, REFERENCE_TARGETS, **param)
        out = RtmdetCriterion(3, cfg)(raw, REFERENCE_TARGETS)
        assert want["num_pos"] > 6  # more than one per object
        for name, value in want.items():
            assert out[name].item() == pytest.approx(value, abs=1e-4, rel=1e-5)
        assert out["loss"].item() == pytest.approx(want["loss_cls"] + want["loss_box"], abs=1e-4, rel=1e-5)


def test_configuration_keys_and_channel_check():
    assert set(CRITERION_DEFAULTS) == {
        "box_loss_weight", "iou_cost_weight", "center_cost_alpha", "center_cost_beta", "dynamic_k_topq",
    }
    RtmdetCriterion(3, {"depth_factor": 0.33, "mosaic": "nonsense"})  # other keys are ignored
    with pytest.raises(ValueError, match="channels"):
        RtmdetCriterion(4, {})(random_raw(7), [SOME, SOME])
    with pytest.raises(ValueError, match="batch size"):
        RtmdetCriterion(3, {})(random_raw(7), [SOME])


@pytest.mark.parametrize(
    "key, values",
    [
        ("box_loss_weight", [0, -5, "5", True, math.nan, math.inf]),
        ("iou_cost_weight", [0, -3.0, "3", False]),
        ("center_cost_alpha", [1, 0.5, 0, -10.0, "10", True, math.inf]),
        ("center_cost_beta", [-1, "3", True, math.nan, [3.0]]),
        ("dynamic_k_topq", [0, -1, 2.9, 10.0, "10", True]),
    ],
)
def test_invalid_criterion_values_raise_and_name_the_key(key, values):
    for value in values:
        with pytest.raises(ValueError, match=f"^{key} must be"):
            RtmdetCriterion(3, {key: value})


@pytest.mark.parametrize(
    "targets, has_positives",
    [
        ([SOME, SOME], True),
        ([SOME, make_target()], True),
        ([make_target(), make_target()], False),
        ([TINY, make_target()], True),
        ([BORDER, TINY], True),
        ([CORNER, make_target()], True),
    ],
    ids=["full", "one-empty", "all-empty", "tiny", "border", "corner"],
)
def test_loss_is_finite_with_gradients(targets, has_positives):
    raw = random_raw(7)
    out = RtmdetCriterion(3, {})(raw, targets)
    assert out["loss"].shape == () and torch.isfinite(out["loss"])
    assert (out["num_pos"].item() > 0) == has_positives
    torch.testing.assert_close(out["loss"].detach(), out["loss_cls"] + out["loss_box"])
    assert all(not value.requires_grad for name, value in out.items() if name != "loss")
    out["loss"].backward()
    for level in raw:
        assert torch.isfinite(level.grad).all()
        assert (level.grad[:, 4:] != 0).all()  # the class logits are trained everywhere
    box_grad = sum(level.grad[:, :4].abs().sum() for level in raw)
    assert (box_grad > 0) == has_positives


def perfect_raw(box, classes, size, logits):
    """Every anchor predicts ``box``."""
    raw = uniform_raw(classes, size)
    grid = grid_for_raw(raw)
    coded = encode_boxes(torch.tensor([box]).expand(len(grid.strides), 4), grid.corners, grid.strides)
    for a, row in enumerate(coded.tolist()):
        set_anchor(raw, a, (*row, *logits))
    return raw


def test_box_gradient_only_at_positives_and_reaches_every_level():
    box = [32.0, 32.0, 96.0, 96.0]
    raw = perfect_raw(box, 3, (128, 128), (PRIOR, 0.0, PRIOR))
    for out in raw:
        out[:, 2:4] += 0.05  # slightly too large, the same IoU exp(-0.1) = 0.905 on all levels: k = 9
        centre = out.shape[2] // 2
        for j, i in ((centre - 1, centre - 1), (centre - 1, centre), (centre, centre)):
            out[0, 5, j, i] = logit(0.905)  # class cost 0: three cheapest anchors per level
        out.requires_grad_()
    result = RtmdetCriterion(3, {})(raw, [make_target([box], [1])])
    result["loss"].backward()
    for out in raw:
        assert int((out.grad[0, :4].abs().sum(0) > 0).sum()) == 3
    assert result["num_pos"].item() == 9


def test_positive_without_overlap_has_zero_class_target_but_a_box_gradient():
    raw = uniform_raw(2, (64, 64))
    for a in range(84):
        set_anchor(raw, a, (20.0, 0.5, 0.0, 0.0, -1.0, 0.5))  # far to the right of the object
    for out in raw:
        out.requires_grad_()
    out = RtmdetCriterion(2, {})(raw, [make_target([[8, 8, 40, 40]], [1])])
    assert out["num_pos"].item() == 1
    assert out["loss_box"].item() > 2.0  # GIoU < 0
    assert out["loss_cls"].item() == pytest.approx(84 * (0.022658 + 0.377412), abs=1e-3)
    out["loss"].backward()
    assert sum(level.grad[:, 0].sum() for level in raw) > 0  # descent moves the box left, to the object


def test_assignment_and_soft_target_are_detached(monkeypatch):
    seen = []
    original = loss_module.assign_image

    def spy(*args, **kwargs):
        tensors = [*args[:4], *args[4]]
        seen.append(([a.requires_grad for a in tensors], original(*args, **kwargs)))
        return seen[-1][1]

    monkeypatch.setattr(loss_module, "assign_image", spy)
    raw = random_raw(7, 1)
    criterion = RtmdetCriterion(3, {})
    criterion.box_loss_weight = 0.0
    out = criterion(raw, [SOME])
    out["loss"].backward()
    flags, assignment = seen[0]
    assert not any(flags)
    assert not any(t.requires_grad for t in assignment)
    assert out["num_pos"] > 0
    # Without the box term nothing may reach the box channels through the soft target.
    assert all((level.grad[:, :4] == 0).all() for level in raw)


def test_assign_image_itself_carries_no_gradient():
    raw = random_raw(7, 1)
    result = assign_raw(raw, SOME)
    assert result.fg.any()
    assert not any(t.requires_grad for t in result)


def test_loss_under_autocast_equals_float32():
    raw = random_raw(7)
    targets = [SOME, make_target()]
    criterion = RtmdetCriterion(3, {})
    plain = criterion(raw, targets)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mixed = criterion(raw, targets)
        low = criterion(tuple(level.to(torch.bfloat16) for level in raw), targets)
    assert mixed["loss"].dtype == low["loss"].dtype == torch.float32
    assert torch.equal(plain["loss"], mixed["loss"])
    assert torch.isfinite(low["loss"])
    low["loss"].backward()
    assert all(torch.isfinite(level.grad).all() for level in raw)


def test_autocast_is_switched_off_inside_the_criterion(monkeypatch):
    states = []

    def spy(*args):
        states.append(torch.is_autocast_enabled("cpu"))
        return quality_focal_loss(*args)

    monkeypatch.setattr(loss_module, "quality_focal_loss", spy)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        RtmdetCriterion(3, {})(random_raw(7), [SOME, make_target()])
    assert states == [False]


@pytest.mark.parametrize("value", [-1e4, 1e4])
@pytest.mark.parametrize("cfg", [{}, {"center_cost_alpha": 1e30}])
def test_extreme_values_stay_finite(value, cfg):
    raw = tuple(torch.full((1, 7, n, n), value, requires_grad=True) for n in (16, 8, 4))
    out = RtmdetCriterion(3, cfg)(raw, [SOME])
    out["loss"].backward()
    assert out["num_pos"].item() == 2
    assert torch.isfinite(out["loss"])
    assert all(torch.isfinite(level.grad).all() for level in raw)


def test_free_raw_tensors_can_be_optimised_to_the_targets():
    targets = [SOME, make_target([[20, 30, 100, 90], [4, 4, 24, 20]], [1, 0])]
    raw = random_raw(7, seed=1)
    criterion = RtmdetCriterion(3, {})
    optimiser = torch.optim.Adam(raw, lr=0.1)
    history = []
    for _ in range(200):
        optimiser.zero_grad()
        loss = criterion(raw, targets)["loss"]
        loss.backward()
        optimiser.step()
        history.append(loss.item())
    assert history[-1] < 0.1 * history[0]

    detections = rtmdet_postprocess(raw, score_thr=0.25, nms_iou=0.45, max_det=100)
    for detected, wanted in zip(detections, targets):
        assert len(detected["boxes"]) >= len(wanted["boxes"])
        best_iou, best = pairwise_iou(wanted["boxes"], detected["boxes"]).max(dim=1)
        assert (best_iou > 0.5).all()
        assert torch.equal(detected["labels"][best], wanted["labels"])

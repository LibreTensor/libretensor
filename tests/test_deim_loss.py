"""Matchability-aware loss of DEIM (arXiv 2412.04234): worked values per entry and in the criterion of D-FINE."""

from __future__ import annotations

import math

import pytest
import torch

from libretensor.boxes import xyxy_to_cxcywh
from libretensor.models.dfine.assign import iou_and_giou, match_image, to_corners
from libretensor.models.dfine.denoise import slot_layout
from libretensor.models.dfine.loss import CLASS_LOSSES, MAL_GAMMA, DfineCriterion, matchability_loss, varifocal_loss
from libretensor.models.dfine.network import decode, edge_offsets, weighting_function
from libretensor.models.registry import build

PRIOR = -4.595120  # logit of the initial class probability 0.01
TRUE, FALSE = torch.tensor(True), torch.tensor(False)


def entry(loss, logit: float, iou: float, matched: bool) -> tuple[float, float]:
    """Value of one entry and its gradient with respect to the logit, in float64."""
    z = torch.tensor(logit, dtype=torch.float64, requires_grad=True)
    value = loss(z, torch.tensor(iou, dtype=torch.float64), TRUE if matched else FALSE)
    value.backward()
    return value.item(), z.grad.item()


def mal(logit: float, iou: float = 0.0, matched: bool = True, gamma: float = MAL_GAMMA) -> tuple[float, float]:
    return entry(lambda z, t, positive: matchability_loss(z, t, positive, gamma), logit, iou, matched)


def vfl(logit: float, iou: float = 0.0, matched: bool = True) -> tuple[float, float]:
    return entry(varifocal_loss, logit, iou, matched)


def logit_of(p: float) -> float:
    return math.log(p / (1 - p))


def gradient_with_a_differentiated_weight(logit: float) -> float:
    z = torch.tensor(logit, dtype=torch.float64, requires_grad=True)
    (z.sigmoid() ** 1.5 * torch.nn.functional.softplus(z)).backward()
    return z.grad.item()


# --- one entry ----------------------------------------------------------------------------------


def test_constants():
    assert MAL_GAMMA == 1.5 and CLASS_LOSSES == ("vfl", "mal")


@pytest.mark.parametrize("logit, iou, p, target, value, gradient, d_value, d_gradient", [
    (2.0, 0.719368, 0.880797, 0.610136, 0.906656, 0.270661, 0.495063, 0.116127),
    (-1.0, 0.274554, 0.268941, 0.143861, 0.457122, 0.125081, 0.161387, -0.001541),
    (0.5, 0.9, 0.622459, 0.853815, 0.547170, -0.231356, 0.471669, -0.249787),
    (-1.0, 0.05, 0.268941, 0.011180, 0.324442, 0.257761, 0.018163, 0.010947),
    (2.0, 0.05, 0.880797, 0.011180, 2.104567, 0.869617, 0.101346, 0.041540),
    (-1.0, 0.0, 0.268941, 0.0, 0.313262, 0.268941, 0.0, 0.0),
    (0.5, 0.0, 0.622459, 0.0, 0.974077, 0.622459, 0.0, 0.0),
    (3.0, 1.0, 0.952574, 1.0, 0.048587, -0.047426, 0.048587, -0.047426),
    (PRIOR, 0.5, 0.010000, 0.353553, 1.634671, -0.343553, 1.153805, -0.245000),
])
def test_matched_entry_golden(logit, iou, p, target, value, gradient, d_value, d_gradient):
    """The target is the IoU to the power 1.5 and the weight is 1; beside it the varifocal loss of D-FINE."""
    assert torch.tensor(logit).sigmoid().item() == pytest.approx(p, abs=1e-6)
    assert iou**1.5 == pytest.approx(target, abs=1e-6)
    assert mal(logit, iou) == pytest.approx((value, gradient), abs=1e-5)
    assert mal(logit, iou)[1] == pytest.approx(p - target, abs=2e-6)
    assert vfl(logit, iou) == pytest.approx((d_value, d_gradient), abs=1e-5)
    if iou == 0:  # a match without overlap is a full negative here and silent in the varifocal loss
        assert mal(logit, iou)[0] == pytest.approx(-math.log(1 - p), abs=2e-6) and vfl(logit, iou) == (0.0, 0.0)


def test_matched_entries_at_low_and_full_overlap():
    assert mal(3.0, 1.0) == pytest.approx(vfl(3.0, 1.0), abs=1e-12)  # at IoU 1 the two losses coincide
    # The same entry is pushed up by the varifocal loss and down by this one.
    assert vfl(-1.0, 0.274554)[1] < 0 < mal(-1.0, 0.274554)[1]


@pytest.mark.parametrize("iou, score, value, varifocal", [
    (0.05, 0.05, 0.084213, 0.009926), (0.05, 0.50, 0.693147, 0.034657), (0.05, 0.95, 2.962812, 0.142426),
    (0.95, 0.05, 2.777683, 2.706085), (0.95, 0.50, 0.693147, 0.658490), (0.95, 0.95, 0.269342, 0.188589),
])
def test_illustration_cases_of_the_paper_golden(iou, score, value, varifocal):
    """Both losses as printed: ``-q^g ln p - (1 - q^g) ln(1 - p)`` and ``-q (q ln p + (1 - q) ln(1 - p))``."""
    assert mal(logit_of(score), iou)[0] == pytest.approx(value, abs=1e-5)
    assert vfl(logit_of(score), iou)[0] == pytest.approx(varifocal, abs=1e-5)
    printed = -(iou**1.5) * math.log(score) - (1 - iou**1.5) * math.log(1 - score)
    assert printed == pytest.approx(value, abs=1e-6)


@pytest.mark.parametrize("logit, p, value, gradient, differentiated, d_value, d_gradient, ratio", [
    (-1.0, 0.268941, 0.043691, 0.037510, 0.085421, 0.016994, 0.014589, 2.5710),
    (0.5, 0.622459, 0.478365, 0.305687, 0.576591, 0.283059, 0.180882, 1.6900),
    (2.0, 0.880797, 1.758193, 0.728098, 1.042470, 1.237559, 0.512494, 1.4207),
    (PRIOR, 0.010000, 1.0050e-5, 1.0000e-5, 2.4925e-5, 7.54e-7, 7.50e-7, 13.3333),
])
def test_unmatched_entry_golden(logit, p, value, gradient, differentiated, d_value, d_gradient, ratio):
    """The weight is the score to the power 1.5 and carries no gradient."""
    small = abs(logit) > 4  # these values are printed with five digits or fewer
    tolerance = {"rel": 1e-4} if small else {"abs": 1e-5}
    ours, theirs = mal(logit, matched=False), vfl(logit, matched=False)
    assert ours == pytest.approx((value, gradient), **tolerance)
    assert theirs == pytest.approx((d_value, d_gradient), **({"rel": 1e-3} if small else {"abs": 1e-5}))
    assert ours[1] == pytest.approx(p**2.5, rel=1e-5) and ours[0] / theirs[0] == pytest.approx(ratio, abs=1e-4)
    exact = torch.tensor(logit, dtype=torch.float64).sigmoid().item()
    assert ours[0] / theirs[0] == pytest.approx(exact**-0.5 / 0.75, rel=1e-9)
    # With a weight that is differentiated the gradient would be larger.
    other = gradient_with_a_differentiated_weight(logit)
    assert other == pytest.approx(differentiated, **tolerance) and other > 1.4 * ours[1]


def test_unmatched_entry_at_the_initial_bias_in_single_precision():
    single = matchability_loss(torch.tensor(logit_of(0.01)), torch.tensor(0.0), FALSE, 1.5)
    assert single.dtype == torch.float32 and single.item() == pytest.approx(1.0050336e-5, rel=1e-5)


@pytest.mark.parametrize("iou, score, logit, minimum, others", [
    (0.05, 0.011180, -4.482355, 0.061358, (0.020355, 0.004551, 0.002500)),
    (0.30, 0.164317, -1.626454, 0.446759, (0.209054, 0.114503, 0.090000)),
    (0.50, 0.353553, -0.603456, 0.649619, (0.406126, 0.287175, 0.250000)),
    (0.70, 0.585662, 0.346061, 0.678399, (0.628966, 0.526231, 0.490000)),
    (0.90, 0.853815, 1.764841, 0.416034, (0.871998, 0.827250, 0.810000)),
    (0.95, 0.925945, 2.526014, 0.264003, (0.935493, 0.911806, 0.902500)),
])
def test_stationary_score_of_a_matched_entry_golden(iou, score, logit, minimum, others):
    """A matched entry is a cross-entropy against ``iou^gamma``: minimal where the score equals that target."""
    assert iou**1.5 == pytest.approx(score, abs=1e-6) and logit_of(iou**1.5) == pytest.approx(logit, abs=1e-5)
    value, gradient = mal(logit_of(iou**1.5), iou)
    assert value == pytest.approx(minimum, abs=1e-5) and gradient == pytest.approx(0.0, abs=1e-12)
    assert mal(logit - 0.1, iou)[0] > value < mal(logit + 0.1, iou)[0]
    for gamma, other in zip((1.3, 1.8, 2.0), others):
        assert iou**gamma == pytest.approx(other, abs=1e-6)
        assert mal(logit_of(iou**gamma), iou, gamma=gamma)[1] == pytest.approx(0.0, abs=1e-12)


def test_full_overlap_has_no_stationary_score():
    assert all(mal(z, 1.0)[1] < 0 for z in (-5.0, 0.0, 5.0, 20.0))


def test_match_without_overlap_golden():
    """Logits (-2, 1), matched to an object of class 1 that the box does not touch."""
    logits = torch.tensor([-2.0, 1.0], dtype=torch.float64, requires_grad=True)
    positive = torch.tensor([False, True])
    values = matchability_loss(logits, torch.zeros(2, dtype=torch.float64), positive, 1.5)
    assert values.tolist() == pytest.approx([0.005224, 1.313262], abs=1e-6)
    assert values.sum().item() == pytest.approx(1.318486, abs=1e-6)
    values.sum().backward()
    assert logits.grad[1].item() == pytest.approx(0.731059, abs=1e-6)
    theirs = torch.tensor([-2.0, 1.0], dtype=torch.float64, requires_grad=True)
    varifocal = varifocal_loss(theirs, torch.zeros(2, dtype=torch.float64), positive)
    varifocal.sum().backward()
    assert varifocal.sum().item() == pytest.approx(0.001353, abs=1e-6) and theirs.grad[1].item() == 0


def test_class_term_at_initialisation_golden():
    """300 queries and 80 classes at the initial probability 0.01, one image."""
    logits = torch.full((300, 80), logit_of(0.01), dtype=torch.float64, requires_grad=True)
    nothing = torch.zeros(300, 80, dtype=torch.bool)
    ours = matchability_loss(logits, torch.zeros_like(logits), nothing, 1.5).sum()
    theirs = varifocal_loss(logits, torch.zeros_like(logits), nothing).sum()
    assert (ours.item(), theirs.item()) == pytest.approx((0.241208, 0.018091), abs=1e-6)
    gradients = [torch.autograd.grad(value, logits)[0].sum().item() for value in (ours, theirs)]
    assert gradients == pytest.approx([0.24, 0.018], abs=1e-6)
    for iou, value, gradient, d_value, d_gradient in (
        (0.0, 0.010050, 0.010000, 0.0, 0.0), (0.3, 0.765106, -0.154317, 0.416576, -0.087000),
        (0.7, 2.701238, -0.575662, 2.258644, -0.483000),
    ):
        assert mal(logit_of(0.01), iou) == pytest.approx((value, gradient), abs=1e-5)
        assert vfl(logit_of(0.01), iou) == pytest.approx((d_value, d_gradient), abs=1e-5)


@pytest.mark.parametrize("gamma", [1.0, 1.5, 2.0])
def test_bounds_of_every_entry(gamma):
    logits = torch.tensor([-80.0, -30.0, -5.0, -1.0, 0.0, 1.0, 5.0, 30.0, 80.0], dtype=torch.float64)
    for iou in (0.0, 1e-6, 0.3, 0.999999, 1.0):
        for matched in (True, False):
            z = logits.clone().requires_grad_(True)
            target = torch.full_like(z, iou if matched else 0.0)
            values = matchability_loss(z, target, torch.full_like(z, matched, dtype=torch.bool), gamma)
            values.sum().backward()
            assert values.isfinite().all() and (values >= 0).all() and z.grad.isfinite().all()
            p = logits.sigmoid()
            expected = p - iou**gamma if matched else p ** (gamma + 1)
            torch.testing.assert_close(z.grad, expected, atol=1e-12, rtol=1e-9)
            assert (z.grad.abs() <= 1).all() and (matched or (z.grad >= 0).all())


def test_neither_weight_nor_target_carries_gradient():
    logits = torch.tensor([[0.3, -1.2]], requires_grad=True)
    iou = torch.tensor([[0.6, 0.0]], requires_grad=True)
    matchability_loss(logits, iou, torch.tensor([[True, False]]), 1.5).sum().backward()
    assert iou.grad is None  # an IoU that is part of a graph gets nothing from this loss
    p = logits.detach().sigmoid()
    torch.testing.assert_close(logits.grad, torch.stack((p[0, 0] - 0.6**1.5, p[0, 1] ** 2.5))[None], atol=1e-6, rtol=0)
    assert logits.grad[0, 1] < 0.9 * gradient_with_a_differentiated_weight(-1.2)


# --- in the criterion -----------------------------------------------------------------------------


FDR4 = {"fdr_bins": 4}
TABLE4 = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])  # the edge offsets of the five bins of the example
TRUTH = torch.tensor([0.38, 0.28, 0.66, 0.58])  # corners


def mal_criterion(classes: int = 4, bins: int = 8, gamma: float = 1.5, **cfg) -> DfineCriterion:
    return DfineCriterion(classes, {"fdr_bins": bins, **cfg}, class_loss="mal", mal_gamma=gamma)


def criterion_for(classes: int = 4, bins: int = 8, **cfg) -> DfineCriterion:
    return DfineCriterion(classes, {"fdr_bins": bins, **cfg})


def example(requires_grad: bool = False) -> tuple[dict, list[dict]]:
    """One image, three queries, two layers, two classes, four bins, one ground truth of class 1."""
    zero = [0.0] * 5
    first = [zero, [0, 0, 1, 0, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0]]
    last = (
        [zero, [0, 0, 2, 0, 0], [0, 0, 0, 1, 2], [2, 1, 0, 0, 0]], [[0, 1, 0, 0, 0], zero, [0, 0, 0, 2, 0], zero],
        [[0, 0, 0, 0, 1]] * 4,
    )
    train = {
        "size": torch.tensor([100, 100]),
        "dec_logits": torch.tensor([[[[-2.0, -1], [-3, 2], [-4, -4]]], [[[-2.0, 1], [-3, -6], [-4, -1]]]]),
        "enc_logits": torch.tensor([[[-2.0, -2], [-1, -3], [-3, -3]]]),
        "enc_boxes": torch.tensor([[[0.5, 0.45, 0.3, 0.25], [0.6, 0.5, 0.2, 0.2], [0.25, 0.25, 0.2, 0.2]]]),
        "pre_logits": torch.tensor([[[-1.0, -2], [-3, 0.5], [-4, -4]]]),
        "pre_boxes": torch.tensor([[[0.5, 0.4, 0.2, 0.3], [0.55, 0.45, 0.3, 0.3], [0.2, 0.2, 0.1, 0.1]]]),
        "dist_logits": torch.tensor([[[first, [zero] * 4, [zero] * 4]], [list(last)]]),
    }
    if requires_grad:
        for value in train.values():
            if value.is_floating_point():
                value.requires_grad_(True)
    train["dec_boxes"] = decode(train["pre_boxes"].detach(), edge_offsets(train["dist_logits"].detach(), TABLE4))
    train["dec_boxes"].requires_grad_(requires_grad)
    train["dn_groups"] = torch.tensor(0)
    return train, [{"boxes": TRUTH[None] * 100, "labels": torch.tensor([1])}]


def random_case(counts: list[int], layers: int = 3, groups: int = 0, seed: int = 0, requires_grad: bool = False):
    """Random raw training output for images of 80 x 100 with ``counts`` objects, six queries, four classes."""
    gen = torch.Generator().manual_seed(seed)
    batch, queries, classes, bins = len(counts), 6, 4, 8
    width = 2 * max(counts, default=0) * groups + queries

    def boxes(*shape):
        centre, size = torch.rand(*shape, 2, generator=gen), torch.rand(*shape, 2, generator=gen)
        return torch.cat((0.2 + 0.6 * centre, 0.1 + 0.4 * size), -1)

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
        low = torch.rand(count, 2, generator=gen) * 0.5
        corners = torch.cat((low, low + 0.1 + 0.4 * torch.rand(count, 2, generator=gen)), -1)
        targets.append({
            "boxes": corners * torch.tensor([100.0, 80, 100, 80]),
            "labels": torch.randint(classes, (count,), generator=gen),
        })
    return train, targets


def class_terms_as_loops(train: dict, targets: list[dict], criterion: DfineCriterion, gamma: float) -> dict:
    """The class term of every output set as loops over images and pairs, in float64.

    Returns the normalised terms of the ordinary sets (the decoder layers, the initial box, the
    selection) and the normalised sum over the denoising sets.
    """
    layers, batch, width, _ = train["dec_logits"].shape
    queries = train["enc_logits"].shape[1]
    slots = width - queries
    corners = [(t["boxes"] / torch.tensor([100.0, 80, 100, 80])).double() for t in targets]
    num_gt = sum(len(c) for c in corners)

    def term(logits, boxes, pairs_of_image) -> float:
        total = 0.0
        for image in range(batch):
            target = torch.zeros_like(logits[image], dtype=torch.float64)
            positive = torch.zeros_like(target, dtype=torch.bool)
            for gt, query in pairs_of_image[image]:
                label = targets[image]["labels"][gt]
                target[query, label] = iou_and_giou(to_corners(boxes[image, query].double()), corners[image][gt])[0]
                positive[query, label] = True
            total += matchability_loss(logits[image].double(), target, positive, gamma).sum().item()
        return total

    ordinary = [(train["dec_logits"][i, :, slots:], train["dec_boxes"][i, :, slots:]) for i in range(layers)]
    ordinary.append((train["pre_logits"][:, slots:], train["pre_boxes"][:, slots:]))
    ordinary.append((train["enc_logits"], train["enc_boxes"]))
    matches = [
        match_image(
            torch.stack([s[0][image] for s in ordinary]), torch.stack([s[1][image] for s in ordinary]),
            xyxy_to_cxcywh(corners[image].float()), targets[image]["labels"], criterion.cost_weights,
        )
        for image in range(batch)
    ]
    terms = [
        term(logits, boxes, [matches[image][index] for image in range(batch)]) / max(num_gt, 1)
        for index, (logits, boxes) in enumerate(ordinary)
    ]
    denoising = 0.0
    if slots:
        groups = int(train["dn_groups"])
        layout = slot_layout([len(c) for c in corners], groups)
        positives = [
            [(int(layout.gt_index[slot]), slot) for slot in range(slots)
             if layout.real[image, slot] and not layout.negative[slot]]
            for image in range(batch)
        ]
        assert sum(len(p) for p in positives) == num_gt * groups
        sets = [(train["dec_logits"][i, :, :slots], train["dec_boxes"][i, :, :slots]) for i in range(layers)]
        sets.append((train["pre_logits"][:, :slots], train["pre_boxes"][:, :slots]))
        denoising = sum(term(logits, boxes, positives) for logits, boxes in sets) / max(num_gt * groups, 1)
    return {"sets": terms, "denoising": denoising}


def test_complete_example_golden():
    """The example of the D-FINE tests; only the four class terms change."""
    train, targets = example()
    out = mal_criterion(2, 4)({"train": train}, targets)
    base = criterion_for(classes=2, **FDR4)({"train": train}, targets)
    assert list(out) == [
        "loss", "loss_mal", "loss_l1", "loss_giou", "loss_fgl", "loss_aux", "loss_pre", "loss_enc", "loss_ddf",
        "loss_dn", "num_gt", "num_union", "num_nan", "iou_pre", "iou_last", "iou_dn_pre", "iou_dn_last"]
    assert list(base) == [key.replace("mal", "vfl") for key in out]
    values = {key: value.item() for key, value in out.items()}
    assert values["loss"] == pytest.approx(12.85970, abs=1e-5)
    changed = {"loss_mal": 1.218862, "loss_aux": 2.958177, "loss_pre": 1.936840, "loss_enc": 3.590790}
    assert {key: values[key] for key in changed} == pytest.approx(changed, abs=2e-6)
    for key in set(out) - set(changed) - {"loss"}:
        assert out[key].item() == base[key].item(), key
    assert out["loss"].item() - base["loss"].item() == pytest.approx(4.338111 - 2.478172, abs=1e-5)
    assert all(v.ndim == 0 and v.dtype == torch.float32 for v in out.values())


def test_class_terms_of_the_example_golden():
    """Entry by entry: query 0 class 0, query 0 class 1, query 1 class 0, ..."""
    train, _ = example()
    dec_logits, dec_boxes = train["dec_logits"][:, 0], train["dec_boxes"][:, 0]
    sets = {  # logits, boxes, the matched query, its IoU and the power of it, the matched entry, the others, the sum
        "dec_1": (dec_logits[0], dec_boxes[0], 1, 0.719368, 0.610136, 0.906657, 0.049504, 0.956161),
        "dec_2": (dec_logits[1], dec_boxes[1], 0, 0.274554, 0.143860, 1.169401, 0.049461, 1.218862),
        "pre": (train["pre_logits"][0], train["pre_boxes"][0], 1, 0.719368, 0.610136, 0.669009, 0.049504, 0.718514),
        "enc": (train["enc_logits"][0], train["enc_boxes"][0], 0, 0.737705, 0.633613, 1.394154, 0.050420, 1.444574),
    }
    entries = {
        "dec_1": [0.005224, 0.043691, 0.000502, 0.906657, 0.000044, 0.000044],
        "dec_2": [0.005224, 1.169401, 0.000502, 0.000000, 0.000044, 0.043691],
        "pre": [0.043691, 0.005224, 0.000502, 0.669009, 0.000044, 0.000044],
        "enc": [0.005224, 1.394154, 0.043691, 0.000502, 0.000502, 0.000502],
    }
    total = 0.0
    for name, (logits, boxes, query, iou, power, matched, others, expected) in sets.items():
        overlap, _ = iou_and_giou(to_corners(boxes[query].double()), TRUTH.double())
        assert overlap.item() == pytest.approx(iou, abs=1e-6)
        assert overlap.item() ** 1.5 == pytest.approx(power, abs=1e-6)
        positive = torch.zeros(3, 2, dtype=torch.bool)
        positive[query, 1] = True
        target = torch.zeros(3, 2, dtype=torch.float64)
        target[query, 1] = overlap
        values = matchability_loss(logits.double(), target, positive, 1.5)
        assert values.flatten().tolist() == pytest.approx(entries[name], abs=1e-6), name
        assert values[query, 1].item() == pytest.approx(matched, abs=1e-6)
        assert values.sum().item() - values[query, 1].item() == pytest.approx(others, abs=1e-6)
        assert values.sum().item() == pytest.approx(expected, abs=1e-6)
        total += values.sum().item()
    assert total == pytest.approx(4.338111, abs=2e-6)


@pytest.mark.parametrize("class_loss, expected", [
    ("mal", (0.270662, 0.587198, 0.012324, -0.514410)), ("vfl", (0.116127, 0.125335, -0.069713, -0.456272)),
])
def test_gradients_of_the_matched_logits_of_the_example_golden(class_loss, expected):
    train, targets = example(requires_grad=True)
    DfineCriterion(2, FDR4, class_loss=class_loss)({"train": train}, targets)["loss"].backward()
    gradients = (
        train["dec_logits"].grad[0, 0, 1, 1], train["dec_logits"].grad[1, 0, 0, 1], train["pre_logits"].grad[0, 1, 1],
        train["enc_logits"].grad[0, 0, 1],
    )
    assert [g.item() for g in gradients] == pytest.approx(expected, abs=2e-6)


@pytest.mark.parametrize("gamma", [1.5, 2.0])
@pytest.mark.parametrize(
    ("counts", "groups", "layers"), [([2, 3], 0, 3), ([2, 3], 2, 3), ([3, 0, 1], 1, 2), ([0, 0], 0, 3)]
)
def test_class_terms_equal_their_definition_as_loops(counts, groups, layers, gamma):
    """Every class term is this loss: all decoder layers, the initial box, the selection and the denoising sets.

    A class weight of 2 adds each class term once more, which isolates it from the other terms of its entry.
    """
    train, targets = random_case(counts, layers=layers, groups=groups, seed=11)
    out = mal_criterion(gamma=gamma)({"train": train}, targets)
    doubled = mal_criterion(gamma=gamma, loss_class=2.0)({"train": train}, targets)
    theirs = criterion_for()({"train": train}, targets)
    expected = class_terms_as_loops(train, targets, mal_criterion(), gamma)
    sets = expected["sets"]
    close = {"rel": 2e-5, "abs": 2e-5}
    assert out["loss_mal"].item() == pytest.approx(sets[layers - 1], **close)
    assert doubled["loss_mal"].item() == pytest.approx(2 * sets[layers - 1], **close)
    assert doubled["loss_aux"].item() - out["loss_aux"].item() == pytest.approx(sum(sets[: layers - 1]), **close)
    assert doubled["loss_pre"].item() - out["loss_pre"].item() == pytest.approx(sets[layers], **close)
    assert doubled["loss_enc"].item() - out["loss_enc"].item() == pytest.approx(sets[layers + 1], **close)
    assert doubled["loss_dn"].item() - out["loss_dn"].item() == pytest.approx(expected["denoising"], **close)
    assert doubled["loss"].item() - out["loss"].item() == pytest.approx(sum(sets) + expected["denoising"], **close)
    assert (expected["denoising"] > 0) == (groups > 0 and sum(counts) > 0)
    box_keys = ("loss_l1", "loss_giou", "loss_fgl", "loss_ddf", "num_gt", "num_union", "iou_pre", "iou_last",
                "iou_dn_pre", "iou_dn_last")
    for key in box_keys:  # the matching and the box terms do not read the class loss
        assert out[key].item() == theirs[key].item() == doubled[key].item(), key
    assert out["loss_mal"].item() != theirs["loss_vfl"].item()
    if groups and sum(counts):
        assert out["loss_dn"].item() != theirs["loss_dn"].item()


def test_gamma_reaches_target_and_weight():
    train, targets = random_case([2, 1], seed=2)
    values = [mal_criterion(gamma=gamma)({"train": train}, targets)["loss_mal"].item() for gamma in (1.0, 1.5, 2.0)]
    assert len(set(values)) == 3
    default = DfineCriterion(4, {"fdr_bins": 8}, class_loss="mal")
    assert default.mal_gamma == 1.5 and default.class_loss == "mal"
    assert default({"train": train}, targets)["loss_mal"].item() == values[1]


def test_batch_without_objects():
    """Every entry is unmatched: the sum of ``p^1.5 * -ln(1 - p)`` over all queries and classes of every set."""
    train, targets = random_case([0, 0], groups=0, seed=3, requires_grad=True)
    out = mal_criterion()({"train": train}, targets)
    logits = torch.cat((train["dec_logits"], train["pre_logits"][None], train["enc_logits"][None])).detach().double()
    p = logits.sigmoid()
    per_set = (p**1.5 * -(1 - p).log()).sum(dim=(1, 2, 3))
    assert out["loss_mal"].item() == pytest.approx(per_set[2].item(), rel=1e-5)
    assert out["loss_pre"].item() == pytest.approx(per_set[3].item(), rel=1e-5)
    assert out["loss_enc"].item() == pytest.approx(per_set[4].item(), rel=1e-5)
    assert out["loss"].isfinite() and out["num_gt"] == 0 and out["num_nan"] == 0
    out["loss"].backward()
    assert train["dec_logits"].grad.isfinite().all() and (train["dec_logits"].grad > 0).all()


def test_criterion_has_no_state_and_no_hooks():
    for criterion in (mal_criterion(), build("deim", {}, 3).criterion):
        assert type(criterion) is DfineCriterion and criterion.class_loss == "mal"
        assert list(criterion.parameters()) == [] and criterion.state_dict() == {}
        assert not hasattr(criterion, "on_epoch_start") and not hasattr(criterion, "on_step")


def test_defaults_of_the_criterion_are_those_of_dfine():
    train, targets = random_case([2, 0, 3], groups=2, seed=1)
    plain = DfineCriterion(4, {"fdr_bins": 8})
    assert (plain.class_loss, plain.mal_gamma) == ("vfl", 1.5)
    explicit = DfineCriterion(4, {"fdr_bins": 8}, class_loss="vfl", mal_gamma=3.0)  # the exponent is not read
    a, b = plain({"train": train}, targets), explicit({"train": train}, targets)
    assert list(a) == list(b) and "loss_vfl" in a and all(torch.equal(a[key], b[key]) for key in a)

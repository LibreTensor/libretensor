"""Matching cost, assignment solver and criterion of the RT-DETRv2 family."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from helpers import make_target
from libretensor.boxes import cxcywh_to_xyxy
from libretensor.models.rtdetrv2 import loss as loss_module
from libretensor.models.rtdetrv2.assign import (
    CostWeights,
    assign,
    classification_cost,
    iou_and_giou,
    match_image,
    matching_cost,
)
from libretensor.models.rtdetrv2.loss import (
    CRITERION_DEFAULTS,
    Rtdetrv2Criterion,
    denoising_positives,
    varifocal_loss,
)

pytestmark = pytest.mark.usefixtures("one_thread")

PRIOR = -4.595120  # logit of the initial class probability 0.01
NAN, INF = math.nan, math.inf
COMPONENTS = {"loss_vfl", "loss_l1", "loss_giou", "loss_aux", "loss_enc", "loss_dn"}


def close(got, want, atol=1e-5):
    torch.testing.assert_close(torch.as_tensor(got), torch.as_tensor(want), atol=atol, rtol=0, check_dtype=False)


# --- cost and loss terms ---------------------------------------------------------------------------------------


def test_class_cost_values():
    z = torch.tensor([PRIOR, -2, -1, 0, 1, 2, 4])
    close(classification_cost(z), [1.128381, 0.411167, 0.158474, -0.086643, -0.520737, -1.237108, -2.906179])


VFL_ROWS = [
    # logit, target, matched, value, gradient with respect to the logit
    (PRIOR, 0, False, 7.5377e-7, 7.5000e-7),
    (-2, 0, False, 0.001353, 0.001270),
    (-1, 0, False, 0.016994, 0.014589),
    (0, 0, False, 0.129965, 0.093750),
    (0.5, 0, False, 0.283059, 0.180882),
    (2, 0, False, 1.237559, 0.512494),
    (0, 0.5, True, 0.346574, 0.0),
    (2, 0.8, True, 0.421542, 0.064638),
    (1, 1.0, True, 0.313262, -0.268941),
    (-1, 0.3, True, 0.183979, -0.009318),
    (3, 0.142857, True, 0.374288, 0.115674),
    (-1, 0, True, 0.0, 0.0),  # matched without overlap: no loss and no gradient
    (0.5, 0, True, 0.0, 0.0),
    (3, 0, True, 0.0, 0.0),
]


def test_varifocal_loss_values_and_gradients():
    z, t, matched, value, gradient = (torch.tensor(column) for column in zip(*VFL_ROWS))
    z = z.requires_grad_()
    loss = varifocal_loss(z, t.float(), matched)
    close(loss.detach(), value, atol=1e-6)
    loss.sum().backward()
    close(z.grad, gradient, atol=1e-6)
    assert (loss[-3:] == 0).all() and (z.grad[-3:] == 0).all()  # exactly


def test_varifocal_weight_carries_no_gradient():
    """The gradient is weight * (p - t): the focal factor of an unmatched element is a constant."""
    z = torch.tensor([-1.0, 2.0, 0.3, 0.7], dtype=torch.float64, requires_grad=True)
    t = torch.tensor([0.7, 0.0, 0.0, 0.0], dtype=torch.float64)
    matched = torch.tensor([True, False, False, True])
    varifocal_loss(z, t, matched).sum().backward()
    p = z.detach().sigmoid()
    torch.testing.assert_close(z.grad, torch.where(matched, t * (p - t), 0.75 * p**3))
    # Differentiating the factor as well would add this to the unmatched elements.
    extra = -2 * 0.75 * p**2 * (1 - p) * (1 - p).log()
    assert ((0.75 * p**3 + extra - z.grad)[1:3] > 0.1).all()


def test_matched_elements_are_told_by_position_not_by_their_target():
    z = torch.tensor([0.5, 0.5])
    value = varifocal_loss(z, torch.zeros(2), torch.tensor([True, False]))
    close(value, [0.0, 0.283059], atol=1e-6)


def test_iou_and_giou_values():
    p = torch.tensor([[0.1, 0.1, 0.5, 0.5], [0, 0, 0.2, 0.2], [0.2, 0.2, 0.6, 0.4], [0.25, 0.25, 0.75, 0.75]])
    g = torch.tensor([[0.3, 0.3, 0.7, 0.7], [0.3, 0.3, 0.5, 0.5], [0.2, 0.2, 0.6, 0.4], [0.4, 0.3, 0.6, 0.5]])
    iou, giou = iou_and_giou(p, g)
    close(iou, [0.142857, 0, 1, 0.16])
    close(giou, [-0.079365, -0.68, 1, 0.16])


def test_iou_has_no_epsilon():
    """A tiny box has the IoU 1 with itself, exactly; two empty boxes have none."""
    side = torch.tensor([1e-5, 1e-4, 1e-3, 1 / 640])
    box = torch.stack((torch.zeros(4), torch.zeros(4), side, side), dim=1)
    iou, giou = iou_and_giou(box, box)
    assert (iou == 1).all() and (giou == 1).all()
    empty = torch.zeros(1, 4)
    iou, giou = iou_and_giou(empty, empty)
    assert iou.isnan().all() and giou.isnan().all()
    # An empty box against a real one: both divisions are defined.
    iou, giou = iou_and_giou(torch.tensor([[0.5, 0.5, 0.5, 0.5]]), torch.tensor([[0.0, 0.0, 0.5, 0.5]]))
    assert iou.item() == 0 and giou.item() == 0


def test_giou_has_no_epsilon_in_the_hull():
    """Two tiny squares that touch at a corner: union 2 s^2 and hull 4 s^2, so the GIoU is -1/2 at every scale."""
    for side in (1e-5, 1e-4, 1e-3):
        a = torch.tensor([[0.0, 0.0, side, side]])
        b = torch.tensor([[side, side, 2 * side, 2 * side]])
        iou, giou = iou_and_giou(a, b)
        assert iou.item() == 0 and giou.item() == pytest.approx(-0.5, abs=1e-6)


# --- solver ----------------------------------------------------------------------------------------------------


def sanitise(matrix):
    return np.clip(np.where(np.isnan(matrix), 1e8, matrix), -1e8, 1e8)


def total(matrix, pairs):
    return sum(matrix[r, c] for r, c in pairs)


def brute_force(matrix):
    """Smallest total over every assignment."""
    if matrix.shape[0] > matrix.shape[1]:
        matrix = matrix.T
    rows, columns = matrix.shape
    choices = np.array(list(itertools.permutations(range(columns), rows)))
    return matrix[np.arange(rows), choices].sum(axis=1).min()


def scalar_solver(cost):
    """Shortest augmenting paths with Python loops, ``rows <= columns``."""
    n, m = cost.shape
    u, v, owner = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1)
    for r in range(1, n + 1):
        owner[0], current = r, 0
        slack, back, visited = [INF] * (m + 1), [0] * (m + 1), [False] * (m + 1)
        while True:
            visited[current] = True
            i = owner[current]
            free = [j for j in range(1, m + 1) if not visited[j]]
            for j in free:
                reduced = cost[i - 1, j - 1] - u[i] - v[j]
                if reduced < slack[j]:
                    slack[j], back[j] = reduced, current
            following = min(free, key=lambda j: (slack[j], j))
            delta = slack[following]
            for j in range(m + 1):
                if visited[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            current = following
            if owner[current] == 0:
                break
        while current != 0:
            owner[current] = owner[back[current]]
            current = back[current]
    return sorted((owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j])


@pytest.mark.parametrize(
    ("matrix", "pairs", "want"),
    [
        ([[4, 1, 3], [2, 0, 5], [3, 2, 2]], [(0, 1), (1, 0), (2, 2)], 5),
        ([[10, 19, 8, 15], [10, 18, 7, 17]], [(0, 0), (1, 2)], 17),
        ([[5, 9], [1, 6], [7, 2], [3, 3]], [(1, 0), (2, 1)], 3),
        ([[1, 2, 1], [1, 2, 2]], [(0, 2), (1, 0)], 2),
        ([[NAN, 1, INF], [2, -INF, 3]], [(0, 0), (1, 1)], 0),  # column 0 or 2 for row 0: the first
        ([[3, 1, 1, 2]], [(0, 1)], 1),  # column 1 or 2: the first
        ([[-1.5, 0.2, 0.3, -0.1], [-1.4, -1.0, 0.5, 0.0], [0.1, -0.9, -0.2, 0.4]], [(0, 0), (1, 1), (2, 2)], -2.7),
    ],
)
def test_solver_examples(matrix, pairs, want):
    matrix = torch.tensor(matrix, dtype=torch.float64)
    assert assign(matrix) == pairs
    clean = sanitise(matrix.numpy())
    assert total(clean, pairs) == pytest.approx(want, abs=1e-9)
    assert brute_force(clean) == pytest.approx(want, abs=1e-9)


def test_solver_with_equal_costs_returns_a_permutation():
    pairs = assign(torch.ones(3, 3))
    assert [r for r, _ in pairs] == [0, 1, 2] and sorted(c for _, c in pairs) == [0, 1, 2]


@pytest.mark.parametrize(
    ("row", "column"),
    [
        ([1.0, 1.0 - 1e-12], 1),  # equal in float32
        ([1e8, 0.999e8], 1),  # below the limit: compared as they are
        ([1.001e8, 1e8], 0),  # both clamped to the limit: the first
        ([-1e8, -1.001e8], 0),
        ([-0.999e8, -1e8], 1),
    ],
)
def test_solver_precision_and_cost_limit(row, column):
    assert assign(torch.tensor([row], dtype=torch.float64)) == [(0, column)]


@pytest.mark.parametrize("shape", [(0, 5), (3, 0), (0, 0)])
def test_solver_with_an_empty_matrix(shape):
    assert assign(torch.zeros(shape)) == []


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_solver_accepts_any_float_dtype_and_leaves_the_input_alone(dtype):
    cost = torch.tensor([[4, NAN, 3], [2, 0, 5]], dtype=dtype, requires_grad=True)
    before = cost.detach().clone()
    assert assign(cost) == [(0, 2), (1, 1)]
    torch.testing.assert_close(cost.detach(), before, equal_nan=True)


@pytest.mark.parametrize("kind", ["real", "ties", "non-finite"])
def test_solver_is_optimal_and_follows_the_scalar_procedure(kind):
    rng = np.random.default_rng(0)
    for _ in range(400):
        rows, columns = rng.integers(1, 7, size=2)
        if kind == "ties":
            matrix = rng.integers(-1, 3, size=(rows, columns)).astype(float)
        else:
            matrix = rng.normal(size=(rows, columns)) * 10
        if kind == "non-finite":
            special = rng.choice([NAN, INF, -INF], size=matrix.shape)
            matrix = np.where(rng.random(matrix.shape) < 0.3, special, matrix)
        pairs = assign(torch.from_numpy(matrix))
        assert len(pairs) == min(rows, columns)
        assert pairs == sorted(pairs)
        assert len({r for r, _ in pairs}) == len({c for _, c in pairs}) == len(pairs)
        clean = sanitise(matrix)
        assert total(clean, pairs) == pytest.approx(brute_force(clean), rel=1e-12, abs=1e-5)
        want = scalar_solver(clean) if rows <= columns else sorted((r, c) for c, r in scalar_solver(clean.T))
        assert pairs == want


def test_solver_when_every_row_prefers_the_same_columns():
    """The longest augmenting paths: every inserted row displaces all earlier ones."""
    rows, columns = np.arange(1, 41.0), np.arange(1, 61.0)
    matrix = rows[:, None] * columns[None]  # the largest row takes the smallest column
    assert assign(torch.from_numpy(matrix)) == [(r, 39 - r) for r in range(40)]


# --- complete matching and loss example ------------------------------------------------------------------------

LOGITS = [[2.0, -3.0, -2.0], [-1.0, 1.5, -4.0], [-2.0, -2.0, 0.5], [0.0, 1.0, -1.0], [-3.0, -3.0, -3.0]]
BOXES = [
    [0.30, 0.30, 0.20, 0.20],
    [0.62, 0.58, 0.30, 0.40],
    [0.80, 0.20, 0.10, 0.30],
    [0.55, 0.55, 0.50, 0.50],
    [0.10, 0.90, 0.10, 0.10],
]
GT_BOXES = [[0.28, 0.32, 0.24, 0.20], [0.60, 0.60, 0.40, 0.40], [0.82, 0.25, 0.08, 0.20]]
GT_LABELS = [0, 1, 2]
SIZE = (320, 640)  # (height, width)


def target_from(boxes=(), labels=(), size=SIZE):
    """Target dict with pixel boxes from normalised ``(cx, cy, w, h)``."""
    boxes = torch.tensor(boxes, dtype=torch.float64).reshape(-1, 4)
    pixels = cxcywh_to_xyxy(boxes) * torch.tensor([size[1], size[0], size[1], size[0]])
    return make_target(pixels.tolist(), labels, size)


def make_raw(dec_logits, dec_boxes, enc_logits, enc_boxes, dn_groups=0, size=SIZE):
    """Training output as the criterion reads it; the queries before the selected ones are denoising slots."""
    return {
        "train": {
            "size": torch.tensor(size, dtype=torch.float32),
            "dec_logits": dec_logits, "dec_boxes": dec_boxes, "enc_logits": enc_logits, "enc_boxes": enc_boxes,
            "dn_groups": torch.tensor(dn_groups, dtype=torch.int64),
        }
    }


def example_raw():
    """One decoder layer and the selection, both with the outputs of the example."""
    logits, boxes = torch.tensor([LOGITS]), torch.tensor([BOXES])
    return make_raw(logits[None], boxes[None], logits, boxes)


def test_example_cost_and_matching():
    logits, boxes = torch.tensor(LOGITS), torch.tensor(BOXES)
    gt_boxes, gt_labels = torch.tensor(GT_BOXES), torch.tensor(GT_LABELS)
    cost = matching_cost(logits, boxes, gt_boxes, gt_labels)
    want = [
        [-3.428528, 5.633340, 6.611288, 5.501849, 7.928964],
        [7.271865, -2.352241, 6.696408, -0.821473, 9.558734],
        [5.593546, 7.580403, -0.396725, 7.303356, 10.752729],
    ]
    close(cost, want, atol=1e-4)
    parts = [matching_cost(logits, boxes, gt_boxes, gt_labels, CostWeights(*w)) for w in np.eye(3)]
    for g, q, cost_cls, cost_l1, giou in [
        (0, 0, -1.237108, 0.08, 0.677156),
        (1, 1, -0.851278, 0.14, 0.674842),
        (1, 3, -0.520737, 0.30, 0.64),
        (2, 2, -0.266165, 0.19, 0.407197),
        (0, 4, 0.691488, 1.0, -0.772994),
    ]:
        close(torch.stack([part[g, q] for part in parts]), [cost_cls, cost_l1, -giou])
    assert assign(cost) == [(0, 0), (1, 1), (2, 2)]
    assert total(cost.double().numpy(), assign(cost)) == pytest.approx(-6.177494, abs=1e-4)


def test_example_with_a_changed_matching():
    logits, boxes = torch.tensor(LOGITS), torch.tensor(BOXES)
    logits[3, 1] = 4.0
    boxes[3] = torch.tensor([0.60, 0.61, 0.42, 0.38])
    cost = matching_cost(logits, boxes, torch.tensor(GT_BOXES), torch.tensor(GT_LABELS))
    close(cost[:, 3], [5.575387, -7.371438, 6.667356], atol=1e-4)
    assert assign(cost) == [(0, 0), (1, 3), (2, 2)]
    assert total(cost.double().numpy(), assign(cost)) == pytest.approx(-11.196690, abs=1e-4)


def test_example_varifocal_values():
    target = torch.zeros(5, 3)
    target[0, 0], target[1, 1], target[2, 2] = 0.692308, 0.686747, 0.4375
    iou, _ = iou_and_giou(cxcywh_to_xyxy(torch.tensor(BOXES[:3])), cxcywh_to_xyxy(torch.tensor(GT_BOXES)))
    close(iou, target.diagonal())
    want = [
        [0.513909, 0.000082, 0.001353],
        [0.016994, 0.461008, 0.000004],
        [0.001353, 0.001353, 0.330456],
        [0.129965, 0.526401, 0.016994],
        [0.000082, 0.000082, 0.000082],
    ]
    close(varifocal_loss(torch.tensor(LOGITS), target, target > 0), want)


def test_example_loss():
    out = Rtdetrv2Criterion(3, {})(example_raw(), [target_from(GT_BOXES, GT_LABELS)])
    assert set(out) == COMPONENTS | {"loss", "num_gt"}
    close(out["loss_vfl"], 0.666705)
    close(out["loss_l1"], 5 * 0.136667)
    close(out["loss_giou"], 2 * 0.413602)
    close(out["loss_enc"], 2.177242)
    close(out["loss"], 2 * 2.177242, atol=2e-5)
    assert out["loss_aux"] == out["loss_dn"] == 0
    assert out["num_gt"] == 3


def test_example_with_a_matched_pair_without_overlap():
    """The pair stays matched: its class element has the weight 0, so no value and no gradient."""
    logits, boxes = torch.tensor([LOGITS]), torch.tensor([BOXES])
    boxes[0, 2] = torch.tensor([0.50, 0.80, 0.10, 0.10])
    gt_boxes = torch.tensor(GT_BOXES)
    iou, giou = iou_and_giou(cxcywh_to_xyxy(boxes[0, 2]), cxcywh_to_xyxy(gt_boxes[2]))
    assert iou.item() == 0
    close(giou, -0.909408)
    # The cheapest assignment is the one of the example.
    assert match_image(logits, boxes, gt_boxes, torch.tensor(GT_LABELS))[0] == [(0, 0), (1, 1), (2, 2)]

    raw = make_raw(logits[None].clone().requires_grad_(), boxes[None], logits, boxes)
    out = Rtdetrv2Criterion(3, {})(raw, [target_from(GT_BOXES, GT_LABELS)])
    close(out["loss_vfl"], 0.556554)  # sum 1.669661 over three objects
    close(out["loss_l1"], 5 * 0.403333)
    close(out["loss_giou"], 2 * 0.852470)
    close(out["loss_enc"], 4.278160, atol=2e-5)
    close(out["loss_vfl"] * 3, 1.669661, atol=2e-5)
    out["loss"].backward()
    grad = raw["train"]["dec_logits"].grad[0, 0]
    assert grad[2, 2] == 0 and (grad[2, :2] > 0).all() and (grad[[0, 1], [0, 1]] != 0).all()


def test_image_without_objects():
    """Logits at the class prior: 24000 * 7.5377e-7 per output set."""
    logits, boxes = torch.full((2, 1, 300, 80), PRIOR), torch.rand(2, 1, 300, 4)
    out = Rtdetrv2Criterion(80, {})(make_raw(logits, boxes, logits[0], boxes[0]), [target_from()])
    close(torch.stack([out["loss_vfl"], out["loss_aux"], out["loss_enc"]]), [0.018091] * 3)
    close(out["loss"], 3 * 0.018091, atol=3e-5)
    assert out["loss_l1"] == out["loss_giou"] == out["loss_dn"] == out["num_gt"] == 0


# --- denoising slots -------------------------------------------------------------------------------------------

# Two groups of two positive and two negative slots; the first image has one object, hence padding slots.
DN_LOGITS = [
    [[-2, 2], [-3, -3], [-3, 0], [3, 3], [-1, 0.5], [-4, -4], [-4, -4], [0, -1]],
    [[1, -2], [-1, 0], [-2, -2], [-1, -5], [0.5, -3], [-2, 3], [0, -1], [2, -2]],
]
DN_BOXES = [
    [[0.50, 0.50, 0.20, 0.20], [0.10, 0.10, 0.10, 0.10], [0.70, 0.50, 0.20, 0.20], [0.10, 0.10, 0.10, 0.10],
     [0.52, 0.50, 0.20, 0.24], [0.10, 0.10, 0.10, 0.10], [0.30, 0.30, 0.10, 0.10], [0.10, 0.10, 0.10, 0.10]],
    [[0.30, 0.30, 0.20, 0.20], [0.72, 0.60, 0.20, 0.36], [0.30, 0.30, 0.40, 0.40], [0.70, 0.60, 0.10, 0.10],
     [0.90, 0.20, 0.10, 0.10], [0.70, 0.60, 0.20, 0.40], [0.50, 0.50, 0.90, 0.90], [0.72, 0.62, 0.20, 0.40]],
]
DN_VFL = [
    [[0.001353, 0.126928], [0.000082, 0.000082], [0.000082, 0.129965], [2.074710, 2.074710],
     [0.016994, 0.434716], [0.000004, 0.000004], [0.000004, 0.000004], [0.129965, 0.016994]],
    [[0.313262, 0.001353], [0.016994, 0.515091], [0.001353, 0.001353], [0.016994, 0.000000],
     [0.0, 0.000082], [0.001353, 0.048587], [0.129965, 0.016994], [1.237559, 0.001353]],
]
DN_TARGETS = [
    target_from([[0.5, 0.5, 0.2, 0.2]], [1]),
    target_from([[0.3, 0.3, 0.2, 0.2], [0.7, 0.6, 0.2, 0.4]], [0, 1]),
]
PADDING = [(0, 1), (0, 3), (0, 5), (0, 7)]  # (image, slot)
NEGATIVE = [(0, 2), (0, 6), (1, 2), (1, 3), (1, 6), (1, 7)]


def dn_raw(images=slice(None), layers=1, dn_groups=2):
    """The denoising example followed by four ordinary queries of an arbitrary content."""
    gen = torch.Generator().manual_seed(0)
    logits, boxes = torch.tensor(DN_LOGITS)[images], torch.tensor(DN_BOXES)[images]
    batch = logits.shape[0]
    enc_logits, enc_boxes = torch.randn(batch, 4, 2, generator=gen), torch.rand(batch, 4, 4, generator=gen)
    return make_raw(
        torch.cat((logits, enc_logits), dim=1).expand(layers, -1, -1, -1).clone(),
        torch.cat((boxes, enc_boxes), dim=1).expand(layers, -1, -1, -1).clone(),
        enc_logits, enc_boxes, dn_groups,
    )


DN_CASES = {
    # images, groups -> sum of the class term, then class, L1 and GIoU term and their weighted total
    "both images": (slice(None), 2, 7.308888, 1.218148, 0.17, 0.387025, 2.842198),
    "second image alone": (slice(1, 2), 2, 2.302290, 0.575572, 0.24, 0.499826, 2.775225),
    # One object: the eight slots are four groups of one positive and one negative slot.
    "first image alone": (slice(0, 1), 4, 4.876629, 1.219157, 0.215, 0.728670, 3.751497),
}


@pytest.mark.parametrize("case", DN_CASES)
def test_denoising_example(case):
    images, groups, _, _, _, _, want = DN_CASES[case]
    out = Rtdetrv2Criterion(2, {})(dn_raw(images, dn_groups=groups), DN_TARGETS[images])
    close(out["loss_dn"], want)
    out = Rtdetrv2Criterion(2, {})(dn_raw(images, layers=3, dn_groups=groups), DN_TARGETS[images])
    close(out["loss_dn"], 3 * want, atol=3e-5)


@pytest.mark.parametrize("case", DN_CASES)
def test_denoising_example_terms(case):
    """Separate terms: weights are positive, so each term follows from a change of its weight."""
    images, groups, vfl_sum, vfl, l1, giou, _ = DN_CASES[case]

    def loss_dn(**cfg):
        return Rtdetrv2Criterion(2, cfg)(dn_raw(images, dn_groups=groups), DN_TARGETS[images])["loss_dn"]

    base = loss_dn()
    close(loss_dn(loss_class=2.0) - base, vfl)
    close(loss_dn(loss_l1=6.0) - base, l1)
    close(loss_dn(loss_giou=3.0) - base, giou)
    normaliser = sum(len(t["labels"]) for t in DN_TARGETS[images]) * groups  # objects times groups
    close((loss_dn(loss_class=2.0) - base) * normaliser, vfl_sum, atol=3e-5)


def test_denoising_example_value_of_every_logit():
    """Every logit is in the class term: the gradient of each one is weight * (p - target) / 6."""
    raw = dn_raw()
    logits = raw["train"]["dec_logits"].requires_grad_()
    Rtdetrv2Criterion(2, {})(raw, DN_TARGETS)["loss"].backward()
    z = torch.tensor(DN_LOGITS, dtype=torch.float32)
    target, matched = torch.zeros(2, 8, 2), torch.zeros(2, 8, 2, dtype=torch.bool)
    ious = {(0, 0, 1): 1.0, (0, 4, 1): 0.692308, (1, 0, 0): 1.0, (1, 1, 1): 0.743119, (1, 4, 0): 0.0, (1, 5, 1): 1.0}
    for element, iou in ious.items():
        target[element], matched[element] = iou, True
    close(varifocal_loss(z, target, matched), DN_VFL, atol=2e-6)
    close(varifocal_loss(z, target, matched).sum(), 7.308888, atol=2e-5)
    padding = sum(sum(DN_VFL[image][slot]) for image, slot in PADDING)
    assert padding == pytest.approx(4.296552, abs=1e-5)
    p = z.sigmoid()
    weight = torch.where(matched, target, 0.75 * p**2)
    close(logits.grad[0, :, :8], weight * (p - target) / 6, atol=1e-6)
    # The positive without overlap: matched by position, so its element is not a negative worth 0.283059.
    assert logits.grad[0, 1, 4, 0] == 0
    assert (logits.grad[0, :, :8] != 0).sum() == 32 - 1  # every other logit, those of the padding slots too


def test_padding_and_negative_slots_are_trained_as_background():
    """Their logits are in the loss with the target zero; their boxes are in nothing."""
    def run(change=None):
        raw = dn_raw(layers=2)
        train = raw["train"]
        if change is not None:
            change(train)
        leaves = [train[key].requires_grad_() for key in ("dec_logits", "dec_boxes", "enc_logits", "enc_boxes")]
        out = Rtdetrv2Criterion(2, {})(raw, DN_TARGETS)
        out["loss"].backward()
        return out["loss_dn"], [leaf.grad for leaf in leaves]

    loss, grads = run()
    for image, slot in PADDING + NEGATIVE:
        assert (grads[0][:, image, slot] > 0).all() and (grads[1][:, image, slot] == 0).all()

    def other_boxes(train):
        for image, slot in PADDING + NEGATIVE:
            train["dec_boxes"][:, image, slot] = torch.tensor([0.4, 0.6, 0.3, 0.2])

    def quiet_padding(train):
        for image, slot in PADDING:
            train["dec_logits"][:, image, slot] = -30.0

    same, same_grads = run(other_boxes)
    assert torch.equal(loss, same) and all(torch.equal(a, b) for a, b in zip(grads, same_grads))
    # Without the padding slots the class sum of a layer is smaller by their 4.296552.
    quiet, _ = run(quiet_padding)
    close(loss - quiet, 2 * 4.296552 / 6, atol=2e-5)


def test_class_target_of_a_positive_slot_is_the_class_of_its_ground_truth():
    """Not the class the slot entered the decoder with, which the criterion never sees."""
    targets = [DN_TARGETS[0], target_from([[0.3, 0.3, 0.2, 0.2], [0.7, 0.6, 0.2, 0.4]], [1, 1])]
    raw = dn_raw()
    logits = raw["train"]["dec_logits"].requires_grad_()
    Rtdetrv2Criterion(2, {})(raw, targets)["loss"].backward()
    # Slot 0 of the second image has the IoU 1 with its object: the logit of class 1 is now pulled up.
    assert logits.grad[0, 1, 0, 1] < 0 < logits.grad[0, 1, 0, 0]


def test_batch_without_objects_has_two_padding_slots_per_image():
    logits = torch.tensor([[[-1.0, 0.5], [0.0, -2.0], [-9.0, -9.0]]])
    boxes = torch.rand(1, 3, 4)
    raw = make_raw(logits[None], boxes[None], logits[:, 2:], boxes[:, 2:], dn_groups=1)
    out = Rtdetrv2Criterion(2, {})(raw, [target_from()])
    close(out["loss_dn"], 0.431370, atol=2e-6)  # 0.016994 + 0.283059 + 0.129965 + 0.001353, divided by 1
    assert out["loss_l1"] == out["loss_giou"] == out["num_gt"] == 0

    logits = torch.full((3, 2, 2 + 300, 80), PRIOR)
    boxes = torch.rand(3, 2, 302, 4)
    out = Rtdetrv2Criterion(80, {})(make_raw(logits, boxes, logits[0, :, 2:], boxes[0, :, 2:], 1), [target_from()] * 2)
    close(out["loss_dn"], 3 * 2 * 160 * 7.5377e-7, atol=1e-6)  # 0.000121 per image and layer


@pytest.mark.parametrize(
    ("num_gt", "groups", "width", "positives"),
    [
        ((3, 7, 0, 12), 8, 192, 176),
        ((1,), 100, 200, 100),
        ((33,), 3, 198, 99),
        ((100,), 1, 200, 100),
        ((101,), 1, 202, 101),
        ((150, 2), 1, 300, 152),
        ((1, 100), 1, 200, 101),
        ((2, 3), 33, 198, 165),
        ((7,), 7, 98, 49),
        ((2, 1, 0), 2, 8, 6),
        ((2, 3, 0), 1, 6, 5),
        ((1, 3), 1, 6, 4),
        ((1, 2), 2, 8, 6),
        ((0, 0), 1, 2, 0),
    ],
)
def test_denoising_positives_counts(num_gt, groups, width, positives):
    """The normaliser, objects times groups, is the number of positive slots that have a ground truth."""
    table, found = denoising_positives(num_gt, torch.tensor(groups), width)
    assert found == groups and table.shape == (positives, 3) and table.dtype == torch.int64
    assert positives == sum(num_gt) * groups
    assert max(sum(num_gt), 1) * groups == (positives or 1)
    assert len({(image, slot) for image, slot, _ in table.tolist()}) == positives
    if positives:
        assert torch.bincount(table[:, 2], minlength=sum(num_gt)).tolist() == [groups] * sum(num_gt)


def test_denoising_positives_order():
    """p0 p1 n0 n1 | p0 p1 n0 n1, then p0 -- n0 -- | p0 -- n0 --, then padding only."""
    table, groups = denoising_positives((2, 1, 0), torch.tensor(2), 8)
    want = [(0, 0, 0), (0, 1, 1), (0, 4, 0), (0, 5, 1), (1, 0, 2), (1, 4, 2)]
    assert [tuple(row) for row in table.tolist()] == want and groups == 2
    table, _ = denoising_positives((1, 2), torch.tensor(2), 8)
    assert [tuple(row) for row in table.tolist()] == [(0, 0, 0), (0, 4, 0), (1, 0, 1), (1, 1, 2), (1, 4, 1), (1, 5, 2)]
    # One object: every second slot is a positive one.
    table, _ = denoising_positives((1,), torch.tensor(4), 8)
    assert table[:, 1].tolist() == [0, 2, 4, 6]


@pytest.mark.parametrize(
    ("dn_groups", "targets"),
    [
        (3, DN_TARGETS),  # 8 slots are not 3 groups of pairs
        (0, DN_TARGETS),
        (-2, DN_TARGETS),
        (8, DN_TARGETS),
        (4, DN_TARGETS),  # groups of one positive slot, but an image has two objects
        (2, [DN_TARGETS[0], target_from([[0.3, 0.3, 0.2, 0.2]] * 3, [0, 1, 0])]),  # three objects, two positive slots
    ],
    ids=["3", "0", "negative", "8", "4", "three objects"],
)
def test_dn_groups_must_fit_the_slots_and_the_targets(dn_groups, targets):
    with pytest.raises(ValueError, match="denoising"):
        Rtdetrv2Criterion(2, {})(dn_raw(dn_groups=dn_groups), targets)


@pytest.mark.parametrize(
    "dn_groups",
    [None, torch.tensor(2.0), torch.tensor(True), torch.tensor([2]), torch.tensor([2, 2])],
    ids=["missing", "float", "bool", "one element", "per image"],
)
def test_dn_groups_must_be_an_integer_scalar(dn_groups):
    raw = dn_raw()
    raw["train"]["dn_groups"] = dn_groups
    if dn_groups is None:
        del raw["train"]["dn_groups"]
    with pytest.raises(ValueError, match="dn_groups must be an integer scalar tensor"):
        Rtdetrv2Criterion(2, {})(raw, DN_TARGETS)


@pytest.mark.parametrize("dn_groups", [None, torch.tensor(2.5), torch.tensor(-3), torch.tensor([7, 7])], ids=str)
def test_dn_groups_is_not_read_without_denoising_slots(dn_groups):
    raw = example_raw()
    raw["train"]["dn_groups"] = dn_groups
    if dn_groups is None:
        del raw["train"]["dn_groups"]
    out = Rtdetrv2Criterion(3, {})(raw, [target_from(GT_BOXES, GT_LABELS)])
    assert out["loss_dn"] == 0 and out["loss_dn"].dtype == torch.float32
    close(out["loss"], 2 * 2.177242, atol=2e-5)


# --- criterion -------------------------------------------------------------------------------------------------


def scalar_box_terms(p, g):
    """L1 distance, IoU and GIoU of two ``(cx, cy, w, h)`` boxes."""
    l1 = sum(abs(a - b) for a, b in zip(p, g))
    px1, py1, px2, py2 = p[0] - p[2] / 2, p[1] - p[3] / 2, p[0] + p[2] / 2, p[1] + p[3] / 2
    gx1, gy1, gx2, gy2 = g[0] - g[2] / 2, g[1] - g[3] / 2, g[0] + g[2] / 2, g[1] + g[3] / 2
    inter = max(0.0, min(px2, gx2) - max(px1, gx1)) * max(0.0, min(py2, gy2) - max(py1, gy1))
    union = p[2] * p[3] + g[2] * g[3] - inter
    hull = (max(px2, gx2) - min(px1, gx1)) * (max(py2, gy2) - min(py1, gy1))
    iou = inter / union
    return l1, iou, iou - (hull - union) / hull


def scalar_vfl(z, t, matched):
    weight = t if matched else 0.75 / (1 + math.exp(-z)) ** 2
    return weight * (max(z, 0) - z * t + math.log1p(math.exp(-abs(z))))


def scalar_class_cost(z):
    p = 1 / (1 + math.exp(-z))
    return -0.25 * (1 - p) ** 2 * math.log(p + 1e-8) + 0.75 * p**2 * math.log(1 - p + 1e-8)


def scalar_set_loss(logits, boxes, gts, labels, pairs, norm):
    """The three unweighted terms; nested lists, ``pairs`` of each image is a dict query -> ground truth."""
    vfl = l1 = giou = 0.0
    for b, image in enumerate(logits):
        for q, row in enumerate(image):
            g = pairs[b].get(q)
            terms = None if g is None else scalar_box_terms(boxes[b][q], gts[b][g])
            if terms:
                l1, giou = l1 + terms[0], giou + 1 - terms[2]
            for c, z in enumerate(row):
                matched = terms is not None and c == labels[b][g]
                vfl += scalar_vfl(z, terms[1] if matched else 0.0, matched)
    return vfl / norm, l1 / norm, giou / norm


def scalar_match(logits, boxes, gts, labels, weights):
    """Cheapest assignment of one image by exhaustive search: dict query -> ground truth."""
    if not gts:
        return {}
    cost = np.empty((len(gts), len(logits)))
    for (g, gt), (q, box) in itertools.product(enumerate(gts), enumerate(boxes)):
        l1, _, giou = scalar_box_terms(box, gt)
        cost[g, q] = weights[0] * scalar_class_cost(logits[q][labels[g]]) + weights[1] * l1 - weights[2] * giou
    if len(gts) <= len(logits):
        choices = [list(enumerate(c)) for c in itertools.permutations(range(len(logits)), len(gts))]
    else:
        choices = [[(g, q) for q, g in enumerate(c)] for c in itertools.permutations(range(len(gts)), len(logits))]
    return {q: g for g, q in min(choices, key=lambda pairs: total(cost, pairs))}


DN_GROUPS, DN_PER_KIND = 2, 6  # of the random cases: the largest image has six objects


def random_case(seed):
    """Three layers, five queries, four classes; images with 1, 0, 3 and 6 (more than queries) objects.

    Two groups of six positive and six negative slots; some predicted boxes do not touch their object.
    """
    gen = torch.Generator().manual_seed(seed)
    num_gt = (1, 0, 3, 6)
    width = 2 * DN_GROUPS * DN_PER_KIND
    gts = [(torch.rand(g, 4, generator=gen) * 0.3 + 0.3).tolist() for g in num_gt]
    labels = [torch.randint(4, (g,), generator=gen).tolist() for g in num_gt]
    dec_boxes = torch.rand(3, 4, width + 5, 4, generator=gen) * 0.4 + 0.2
    dec_boxes[:, 2, 0] = torch.tensor([0.05, 0.05, 0.02, 0.02])  # a positive slot without overlap
    raw = make_raw(
        torch.randn(3, 4, width + 5, 4, generator=gen) * 2,
        dec_boxes,
        torch.randn(4, 5, 4, generator=gen) * 2,
        torch.rand(4, 5, 4, generator=gen) * 0.4 + 0.2,
        DN_GROUPS,
    )
    return raw, gts, labels


CHANGED = {"cost_class": 0.5, "cost_l1": 0.0, "cost_giou": 3, "loss_class": 2, "loss_l1": 0.7, "loss_giou": 1.3}


@pytest.mark.parametrize("cfg", [{}, CHANGED], ids=["default", "changed"])
@pytest.mark.parametrize("seed", range(3))
def test_criterion_matches_the_scalar_reference(seed, cfg):
    raw, gts, labels = random_case(seed)
    out = Rtdetrv2Criterion(4, cfg)(raw, [target_from(g, lab) for g, lab in zip(gts, labels)])

    options = {**CRITERION_DEFAULTS, **cfg}
    cost_weights = [options[key] for key in ("cost_class", "cost_l1", "cost_giou")]
    loss_weights = [options[key] for key in ("loss_class", "loss_l1", "loss_giou")]
    train = raw["train"]
    width = 2 * DN_GROUPS * DN_PER_KIND
    num_gt = sum(map(len, gts))

    def weighted(*args):
        return [w * term for w, term in zip(loss_weights, scalar_set_loss(*args))]

    def ordinary(logits, boxes):
        logits, boxes = logits.double().tolist(), boxes.double().tolist()
        pairs = [scalar_match(*image, cost_weights) for image in zip(logits, boxes, gts, labels)]
        return weighted(logits, boxes, gts, labels, pairs, num_gt)

    def denoising(layer):
        pairs = []
        for image in gts:
            slots = (s for s in range(width) if s % (2 * DN_PER_KIND) < DN_PER_KIND)  # the positive halves
            pairs.append({s: s % DN_PER_KIND for s in slots if s % DN_PER_KIND < len(image)})
        assert sum(map(len, pairs)) == num_gt * DN_GROUPS
        logits, boxes = (train[key][layer, :, :width].double().tolist() for key in ("dec_logits", "dec_boxes"))
        return sum(weighted(logits, boxes, gts, labels, pairs, num_gt * DN_GROUPS))

    *earlier, last = (ordinary(train["dec_logits"][i, :, width:], train["dec_boxes"][i, :, width:]) for i in range(3))
    want = {
        "loss_vfl": last[0], "loss_l1": last[1], "loss_giou": last[2], "loss_aux": sum(map(sum, earlier)),
        "loss_enc": sum(ordinary(train["enc_logits"], train["enc_boxes"])), "loss_dn": sum(map(denoising, range(3))),
    }
    want["loss"] = sum(want.values())
    want["num_gt"] = num_gt
    assert {key: value.item() for key, value in out.items()} == pytest.approx(want, rel=1e-5)


def with_gradients(raw):
    return [raw["train"][key].requires_grad_() for key in ("dec_logits", "dec_boxes", "enc_logits", "enc_boxes")]


def test_returned_dict():
    raw, gts, labels = random_case(0)
    with_gradients(raw)
    out = Rtdetrv2Criterion(4, {})(raw, [target_from(g, lab) for g, lab in zip(gts, labels)])
    assert all(value.shape == () and value.dtype == torch.float32 for value in out.values())
    assert [key for key, value in out.items() if value.requires_grad] == ["loss"]
    close(out["loss"].detach(), sum(out[key] for key in COMPONENTS), atol=1e-4)


def test_logged_terms_are_those_of_the_last_decoder_layer():
    """Three layers that differ: the earlier ones are the auxiliary term, whichever of them is evaluated."""
    logits, boxes = torch.tensor([LOGITS]), torch.tensor([BOXES])
    moved = boxes.clone()
    moved[0, 2] = torch.tensor([0.50, 0.80, 0.10, 0.10])
    targets = [target_from(GT_BOXES, GT_LABELS)]
    layers = torch.stack([logits] * 3)
    first = Rtdetrv2Criterion(3, {})(make_raw(layers, torch.stack([moved, moved, boxes]), logits, boxes), targets)
    close(torch.stack([first["loss_vfl"], first["loss_l1"], first["loss_giou"]]), [0.666705, 0.683333, 0.827204])
    close(first["loss_aux"], 2 * 4.278160, atol=3e-5)
    close(first["loss_enc"], 2.177242)
    other = Rtdetrv2Criterion(3, {})(make_raw(layers, torch.stack([boxes, boxes, moved]), logits, boxes), targets)
    close(torch.stack([other["loss_vfl"], other["loss_l1"], other["loss_giou"]]), [0.556554, 2.016667, 1.704940])
    close(other["loss_aux"], 2 * 2.177242, atol=3e-5)


@pytest.mark.parametrize("num_gt", [(0, 0), (2, 0), (0, 7), (3, 9)])
def test_loss_is_finite_with_gradient_for_any_number_of_objects(num_gt):
    gen = torch.Generator().manual_seed(1)
    raw = make_raw(
        torch.randn(2, 2, 5, 3, generator=gen), torch.rand(2, 2, 5, 4, generator=gen),
        torch.randn(2, 5, 3, generator=gen), torch.rand(2, 5, 4, generator=gen),
    )
    leaves = with_gradients(raw)
    targets = [target_from(torch.rand(n, 4, generator=gen).tolist(), [0] * n) for n in num_gt]
    out = Rtdetrv2Criterion(3, {})(raw, targets)
    assert all(value.isfinite() for value in out.values())
    assert out["num_gt"] == sum(num_gt) and out["loss_dn"] == 0
    out["loss"].backward()
    assert all(leaf.grad.isfinite().all() for leaf in leaves)
    # Every logit is trained, except that of a matched pair without overlap.
    pairs = sum(min(n, 5) for n in num_gt)
    assert (leaves[0].grad == 0).sum() <= 2 * pairs and (leaves[2].grad == 0).sum() <= pairs
    # Every set has min(G, K) queries with a box term.
    matched = (leaves[1].grad != 0).any(dim=-1).sum(dim=-1)
    assert matched.tolist() == [[min(n, 5) for n in num_gt]] * 2
    assert (leaves[3].grad != 0).any(dim=-1).sum(dim=-1).tolist() == [min(n, 5) for n in num_gt]


def test_boxes_receive_no_gradient_from_the_class_term():
    """The soft target is a constant: the weight of the class term must not change the box gradient."""
    grads = []
    for weight in (1.0, 50.0):
        raw, gts, labels = random_case(2)
        leaves = with_gradients(raw)
        targets = [target_from(g, lab) for g, lab in zip(gts, labels)]
        Rtdetrv2Criterion(4, {"loss_class": weight})(raw, targets)["loss"].backward()
        grads.append((leaves[1].grad, leaves[3].grad))
    assert torch.equal(grads[0][0], grads[1][0]) and torch.equal(grads[0][1], grads[1][1])
    assert grads[0][0].abs().sum() > 0


def test_every_output_set_has_its_own_matching():
    """The best query of each set sits at another index; any shared matching would leave box terms."""
    gt = [0.5, 0.5, 0.2, 0.3]
    logits, boxes = torch.full((3, 1, 3, 1), -9.0), torch.full((3, 1, 3, 4), 0.9)
    for index, query in enumerate((2, 0, 1)):
        logits[index, 0, query] = 9.0
        boxes[index, 0, query] = torch.tensor(gt)
    out = Rtdetrv2Criterion(1, {})(make_raw(logits[:2], boxes[:2], logits[2], boxes[2]), [target_from([gt], [0])])
    close(out["loss"], 0.0, atol=1e-3)


def test_duplicate_ground_truths_take_two_queries():
    gt = torch.tensor([GT_BOXES[0]] * 2)
    pairs = match_image(torch.tensor([LOGITS]), torch.tensor([BOXES]), gt, torch.tensor([0, 0]))[0]
    assert [g for g, _ in pairs] == [0, 1] and len({q for _, q in pairs}) == 2


def test_matching_survives_non_finite_outputs():
    logits, boxes = torch.tensor([LOGITS]), torch.tensor([BOXES])
    logits[0, 0], logits[0, 1, 0] = NAN, INF
    boxes[0, 2], boxes[0, 3, 0] = NAN, -INF
    pairs = match_image(logits, boxes, torch.tensor(GT_BOXES), torch.tensor(GT_LABELS))[0]
    assert len(pairs) == len({q for _, q in pairs}) == 3


def test_criterion_ignores_autocast_and_casts_half_precision(monkeypatch):
    seen = []

    def spy(logits, target, matched):
        seen.append((torch.is_autocast_enabled("cpu"), logits.dtype, target.dtype))
        return varifocal_loss(logits, target, matched)

    monkeypatch.setattr(loss_module, "varifocal_loss", spy)
    raw, gts, labels = random_case(0)
    targets = [target_from(g, lab) for g, lab in zip(gts, labels)]
    train = raw["train"]
    for key in ("dec_logits", "enc_logits"):
        train[key] = train[key].bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        half = Rtdetrv2Criterion(4, {})(raw, targets)
    assert seen == [(False, torch.float32, torch.float32)] * 2
    for key in ("dec_logits", "enc_logits"):
        train[key] = train[key].float()
    full = Rtdetrv2Criterion(4, {})(raw, targets)
    assert all(torch.equal(half[key], full[key]) for key in full)


@pytest.mark.parametrize("raw", [{}, {"logits": torch.zeros(1, 5, 3), "boxes": torch.zeros(1, 5, 4)}])
def test_evaluation_output_is_rejected(raw):
    with pytest.raises(ValueError, match="train"):
        Rtdetrv2Criterion(3, {})(raw, [target_from()])


def test_inconsistent_inputs_are_rejected():
    with pytest.raises(ValueError, match="classes"):
        Rtdetrv2Criterion(4, {})(example_raw(), [target_from()])
    with pytest.raises(ValueError, match="batch size"):
        Rtdetrv2Criterion(3, {})(example_raw(), [target_from()] * 2)
    raw = example_raw()
    raw["train"]["dec_logits"] = raw["train"]["dec_logits"][:, :, :4]
    with pytest.raises(ValueError, match="queries"):
        Rtdetrv2Criterion(3, {})(raw, [target_from()])


def test_settings():
    assert CRITERION_DEFAULTS == {
        "cost_class": 2.0, "cost_l1": 5.0, "cost_giou": 2.0, "loss_class": 1.0, "loss_l1": 5.0, "loss_giou": 2.0,
    }
    criterion = Rtdetrv2Criterion(3, {"cost_class": 0, "cost_l1": 0, "hidden_dim": 256})
    assert criterion.cost_weights == (0.0, 0.0, 2.0)
    assert not list(criterion.parameters()) and not criterion.state_dict()


@pytest.mark.parametrize(
    "cfg",
    [{key: value} for key in CRITERION_DEFAULTS for value in (-1.0, True, "2", NAN, INF)]
    + [{key: 0.0} for key in ("loss_class", "loss_l1", "loss_giou")]
    + [{"cost_class": 0, "cost_l1": 0, "cost_giou": 0}],
)
def test_invalid_settings(cfg):
    with pytest.raises(ValueError, match=next(iter(cfg))):
        Rtdetrv2Criterion(3, cfg)

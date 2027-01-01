"""RT-DETRv2 denoising queries: slot layout, label and box noise, attention mask."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from libretensor.boxes import cxcywh_to_xyxy, elementwise_iou
from libretensor.models.rtdetrv2.denoise import (
    attention_mask,
    build_denoising,
    group_count,
    noise_boxes,
    noise_labels,
    slot_layout,
)
from libretensor.models.rtdetrv2.network import MultiHeadAttention

SIZE = (64, 96)  # (H, W)


def target(boxes: list, labels: list[int]) -> dict:
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


def build(targets: list[dict], dn_queries: int = 200, num_classes: int = 5, label: float = 0.5, box: float = 1.0):
    return build_denoising(targets, SIZE, num_classes, dn_queries, label, box)


def random_targets(num_gt: list[int], num_classes: int = 5) -> list[dict]:
    """Boxes of at least 8 px, some of them touching the border."""
    targets = []
    for n in num_gt:
        low = torch.rand(n, 2) * torch.tensor([60.0, 40.0]) * (torch.rand(n, 2) > 0.2)
        high = low + 8 + torch.rand(n, 2) * (torch.tensor([96.0, 64.0]) - low - 8)
        targets.append({"boxes": torch.cat((low, high), 1), "labels": torch.randint(num_classes, (n,))})
    return targets


COUNTS = [
    # ground truths, dn_queries, groups, valid slots, width, padding slots, valid positives
    ([3, 7, 0, 12], 200, [33, 14, 0, 8], [198, 196, 0, 192], 198, [0, 2, 198, 6], 293),
    ([1], 200, [100], [200], 200, [0], 100),
    ([33], 200, [3], [198], 198, [0], 99),
    ([100], 200, [1], [200], 200, [0], 100),
    ([101], 200, [1], [202], 202, [0], 101),
    ([150, 2], 200, [1, 50], [300, 200], 300, [0, 100], 250),
    ([1, 100], 200, [100, 1], [200, 200], 200, [0, 0], 200),
    ([7], 100, [7], [98], 98, [0], 49),
    ([2, 3, 0], 8, [2, 1, 0], [8, 6, 0], 8, [0, 2, 8], 7),
    ([1, 3], 4, [2, 1], [4, 6], 6, [2, 0], 5),
    ([0, 0], 200, [0, 0], [0, 0], 0, [0, 0], 0),
    ([5], 0, [0], [0], 0, [0], 0),
]


@pytest.mark.parametrize(("num_gt", "dn_queries", "groups", "slots", "width", "padding", "positives"), COUNTS)
def test_slot_counts(num_gt, dn_queries, groups, slots, width, padding, positives):
    assert [group_count(n, dn_queries) for n in num_gt] == groups
    layout = slot_layout(num_gt, dn_queries)
    assert layout.slots.dtype == torch.int64
    assert layout.slots.tolist() == slots
    assert all(field.shape == (len(num_gt), width) for field in layout[1:])
    assert (~layout.valid).sum(1).tolist() == padding
    assert int((layout.valid & ~layout.negative).sum()) == positives
    assert int((layout.valid & layout.negative).sum()) == positives
    assert (layout.group.amax(1) + 1).tolist() == groups if width else True


def kinds(layout, image: int) -> str:
    out, previous = [], 0
    for valid, group, negative, gt in zip(*(f[image].tolist() for f in layout[1:]), strict=True):
        if valid and group != previous:
            out.append("|")
            previous = group
        out.append(("n" if negative else "p") + str(gt) if valid else ".")
    return " ".join(out)


def test_slot_layout():
    layout = slot_layout([2, 3, 0], 8)
    assert kinds(layout, 0) == "p0 p1 n0 n1 | p0 p1 n0 n1"
    assert kinds(layout, 1) == "p0 p1 p2 n0 n1 n2 . ."
    assert kinds(layout, 2) == ". . . . . . . ."


MASKS = [
    """11110000111 11110000111 11110000111 11110000111 00001111111 00001111111 00001111111 00001111111
       00000000111 00000000111 00000000111""",
    """11111100111 11111100111 11111100111 11111100111 11111100111 11111100111 00000010111 00000001111
       00000000111 00000000111 00000000111""",
    """10000000111 01000000111 00100000111 00010000111 00001000111 00000100111 00000010111 00000001111
       00000000111 00000000111 00000000111""",
]


def test_attention_mask():
    allowed = attention_mask(slot_layout([2, 3, 0], 8), num_queries=3)
    assert allowed.dtype == torch.bool
    expected = torch.tensor([[[int(v) for v in row] for row in mask.split()] for mask in MASKS], dtype=torch.bool)
    assert torch.equal(allowed, expected)


@pytest.mark.parametrize("num_gt", [[3, 7, 0, 12], [1], [5, 9]])
def test_attention_mask_follows_the_rules(num_gt):
    layout = slot_layout(num_gt, 24)
    queries, width = 4, layout.valid.shape[1]
    allowed = attention_mask(layout, queries)
    for b, n in enumerate(num_gt):
        valid = int(layout.slots[b])
        for u in range(width + queries):
            for v in range(width + queries):
                same = u < valid and v < valid and u // (2 * n) == v // (2 * n)
                assert bool(allowed[b, u, v]) == (u == v or v >= width or same), (b, u, v)


class AttentionStack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(MultiHeadAttention(16, 4) for _ in range(3))

    def forward(self, x: Tensor, allowed: Tensor) -> Tensor:
        for layer in self.layers:
            x = x + layer(x, x, x, allowed)
        return x


def test_mask_isolates_queries_groups_and_padding():
    torch.manual_seed(0)
    stack = AttentionStack().double()
    num_gt, width, queries = [2, 3, 0], 8, 3
    allowed = attention_mask(slot_layout(num_gt, 8), queries)
    x = torch.randn(3, width + queries, 16, dtype=torch.float64)
    with torch.no_grad():
        base = stack(x, allowed)
        assert base.isfinite().all()

        changed = x.clone()
        changed[:, :width] = torch.randn(3, width, 16, dtype=torch.float64)
        out = stack(changed, allowed)
        assert torch.equal(out[:, width:], base[:, width:])
        assert not torch.equal(out[:, :width], base[:, :width])

        changed = x.clone()
        changed[0, 4:8] += 1
        assert torch.equal(stack(changed, allowed)[0, :4], base[0, :4])

        changed = x.clone()
        changed[1, 6:8] += 1
        changed[2, :8] += 1
        out = stack(changed, allowed)
        assert torch.equal(out[0], base[0])
        assert torch.equal(out[1, :6], base[1, :6]) and torch.equal(out[:, width:], base[:, width:])

        for b, n in enumerate(num_gt):
            layout = slot_layout([n], 8)
            keep = list(range(int(layout.slots[0]))) + [8, 9, 10]
            alone = stack(x[b : b + 1, keep], attention_mask(layout, queries))
            assert len(keep) == (11, 9, 3)[b]
            torch.testing.assert_close(alone[0], base[b, keep], atol=1e-12, rtol=0)


SMALL, CORNER = (0.5, 0.4, 0.2, 0.1), (0.05, 0.95, 0.1, 0.1)
LARGE, FULL, HALF = (0.5, 0.5, 0.8, 0.8), (0.5, 0.5, 1.0, 1.0), (0.5, 0.5, 0.5, 0.5)
NOISED = [
    # ground truth, negative, signs and draws of (x1, y1, x2, y2), noised box, ignored
    (SMALL, False, "+--+", (0.5, 0.2, 0.9, 0.0), (0.48, 0.395, 0.06, 0.11), False),
    (SMALL, True, "-+-+", (0.5, 0.2, 0.9, 0.0), (0.33, 0.455, 0.16, 0.09), False),
    (SMALL, True, "++-+", (0.5, 0.2, 0.9, 0.0), (0.52, 0.455, 0.54, 0.09), False),  # x crosses
    (SMALL, True, "+---", (0.8, 0.5, 0.8, 0.5), (0.50, 0.325, 0.56, 0.10), False),  # x crosses
    (SMALL, True, "++--", (0.0, 0.3, 0.6, 0.1), (0.53, 0.395, 0.46, 0.22), False),  # x and y cross
    (CORNER, True, "-+++", (0.9, 0.9, 0.5, 0.5), (0.0875, 0.9975, 0.175, 0.005), False),  # clamped
    (LARGE, True, "--++", (0, 0, 0, 0), FULL, True),
    (LARGE, True, "+--+", (0.2, 0, 0.2, 0), FULL, True),
    (LARGE, True, "--+-", (0, 0, 0, 0.25), (0.5, 0.2, 1.0, 0.4), False),
    (LARGE, False, "--++", (0.5, 0.5, 0.5, 0.5), FULL, False),
    (FULL, True, "--++", (0.3, 0, 0.5, 0.9), FULL, True),
    (FULL, True, "+--+", (0.2, 0, 0.2, 0), FULL, True),
    (FULL, True, "+-++", (0.2, 0, 0, 0), (0.8, 0.5, 0.4, 1.0), False),
    (HALF, True, "--++", (0.6, 0.6, 0.6, 0.6), FULL, False),  # exactly on the limit
]


def test_box_noise_with_given_draws():
    gt, negative, signs, draws, expected, ignored = zip(*NOISED, strict=True)
    boxes, ignore = noise_boxes(
        cxcywh_to_xyxy(torch.tensor(gt)),
        torch.tensor(negative),
        torch.tensor([[1 if s == "+" else -1 for s in row] for row in signs]),
        torch.tensor(draws),
        box_noise=1.0,
    )
    assert boxes.dtype == torch.float32
    torch.testing.assert_close(boxes, torch.tensor(expected), atol=1e-5, rtol=0)
    assert ignore.tolist() == list(ignored)


def test_smallest_noised_box():
    """Corners that meet in the centre leave a box of the minimum size."""
    gt = torch.tensor([[0.25, 0.25, 0.75, 0.75]])
    sign = torch.tensor([[1, 1, -1, -1]])
    boxes, _ = noise_boxes(gt, torch.tensor([False]), sign, torch.ones(1, 4), box_noise=1.0)
    torch.testing.assert_close(boxes, torch.tensor([[0.5, 0.5, 1e-4, 1e-4]]), atol=1e-7, rtol=0)


def draw_noise(corners: tuple[float, ...], count: int, negative: bool, box_noise: float = 1.0) -> tuple[Tensor, ...]:
    gt = torch.tensor(corners).expand(count, 4)
    sign = torch.randint(2, gt.shape) * 2 - 1
    return gt, *noise_boxes(gt, torch.full((count,), negative), sign, torch.rand(gt.shape), box_noise)


@pytest.mark.parametrize(
    ("corners", "share"),
    [
        ((0.1, 0.1, 0.9, 0.9), 0.25),
        ((0.0, 0.0, 1.0, 1.0), 0.25),
        ((0.2, 0.15, 0.85, 0.9), 0.25),
        ((0.25, 0.25, 0.75, 0.75), 0.0),
        ((0.3, 0.3, 0.7, 0.7), 0.0),
        ((0.0, 0.3, 0.3, 0.6), 0.0),
        ((0.4, 0.35, 0.6, 0.45), 0.0),
    ],
)
def test_share_of_ignored_negatives(corners, share):
    torch.manual_seed(0)
    gt, boxes, ignore = draw_noise(corners, 40_000, negative=True)
    assert ignore.float().mean().item() == pytest.approx(share, abs=0.01 if share else 0)
    unit = (gt[:, 2:] - gt[:, :2]).repeat(1, 2) / 2
    farthest = ((cxcywh_to_xyxy(boxes) - gt).abs() / unit).amax(1)
    assert (farthest[ignore] < 1 + 1e-5).all() and (farthest[~ignore] > 1 - 1e-5).all()

    gt, boxes, ignore = draw_noise(corners, 40_000, negative=False)
    assert not ignore.any()
    # The minimum size can push a sliver slightly outside.
    assert ((cxcywh_to_xyxy(boxes) - gt).abs() / unit).max() < 1 + 1e-3


@pytest.mark.parametrize("box_noise", [0.4, 1.0])
def test_box_noise_ranges(box_noise):
    torch.manual_seed(0)
    corners = (0.4, 0.42, 0.6, 0.52)  # far from the border: nothing is clamped
    gt, boxes, _ = draw_noise(corners, 40_000, False, box_noise)
    size = (gt[:, 2:] - gt[:, :2]).repeat(1, 2)
    moved = cxcywh_to_xyxy(boxes)
    shift = (moved - gt) / size
    # The minimum size of 1e-4 changes a corner by up to 5e-4 of this box.
    assert shift.abs().max() < box_noise / 2 + 1e-3
    assert shift.amax(0).min() > 0.49 * box_noise and shift.amin(0).max() < -0.49 * box_noise
    centre = (gt[:, :2] + gt[:, 2:]) / 2
    assert (moved[:, :2] < centre + 1e-4).all() and (moved[:, 2:] > centre - 1e-4).all()
    if box_noise == 1.0:
        assert elementwise_iou(moved, gt).mean().item() == pytest.approx(0.385, abs=0.01)

    gt, boxes, _ = draw_noise(corners, 40_000, True, box_noise)
    moved = cxcywh_to_xyxy(boxes)
    shift = (moved - gt) / size
    assert shift.abs().min() > box_noise / 2 - 1e-5 and shift.abs().max() < box_noise + 1e-5
    assert (moved[:, :2] < moved[:, 2:]).all()
    if box_noise == 1.0:
        assert elementwise_iou(moved, gt).max() < 0.25 + 1e-4
        outwards = (shift[:, 0] < 0) & (shift[:, 2] > 0)
        assert outwards.float().mean().item() == pytest.approx(0.5, abs=0.01)  # half of them mirrored


def test_label_noise():
    torch.manual_seed(0)
    labels = torch.randint(4, (40_000,))
    noised = noise_labels(labels, 4, 0.5)
    flipped = noised != labels
    assert flipped.float().mean().item() == pytest.approx(0.5, abs=0.01)
    shift = (noised - labels)[flipped] % 4
    assert torch.bincount(shift, minlength=4).tolist()[0] == 0
    assert all(abs(int(n) / len(shift) - 1 / 3) < 0.02 for n in torch.bincount(shift)[1:])
    assert noised.min() == 0 and noised.max() == 3
    assert torch.equal(noise_labels(labels, 4, 0.0), labels)
    assert (noise_labels(labels, 4, 1.0) != labels).all()
    zeros = torch.zeros(10, dtype=torch.int64)
    assert torch.equal(noise_labels(zeros, 1, 1.0), zeros)


def test_build_assigns_every_slot_to_its_ground_truth():
    """Nearly noise-free slots show which box and label each of them was made from."""
    targets = [
        target([[24, 16, 48, 32], [48, 32, 72, 48]], [3, 1]),
        target([], []),
        target([[24, 32, 36, 48], [36, 16, 60, 40], [60, 24, 72, 32]], [2, 4, 0]),
    ]
    queries = build(targets, dn_queries=8, label=0.0, box=1e-4)
    assert queries.labels.dtype == torch.int64 and queries.boxes.dtype == torch.float32
    assert queries.ignore.dtype == torch.bool and not queries.ignore.any()
    assert queries.layout.slots.tolist() == [8, 0, 6]
    assert queries.labels.tolist() == [[3, 1] * 4, [0] * 8, [2, 4, 0] * 2 + [0, 0]]
    first = [[0.375, 0.375, 0.25, 0.25], [0.625, 0.625, 0.25, 0.25]]
    third = [[0.3125, 0.625, 0.125, 0.25], [0.5, 0.4375, 0.25, 0.375], [0.6875, 0.4375, 0.125, 0.125]]
    padding = [[0.5, 0.5, 0.5, 0.5]]
    expected = torch.tensor([first * 4, padding * 8, third * 2 + padding * 2])
    torch.testing.assert_close(queries.boxes, expected, atol=1e-4, rtol=0)


def test_build_invariants():
    torch.manual_seed(0)
    for _ in range(20):
        targets = random_targets([3, 0, 7, 1])
        before = [{k: v.clone() for k, v in t.items()} for t in targets]
        queries = build(targets, dn_queries=40)
        layout = queries.layout
        assert all(torch.equal(t[k], b[k]) for t, b in zip(targets, before, strict=True) for k in t)
        centre, size = queries.boxes[..., :2], queries.boxes[..., 2:]
        assert ((centre >= 0) & (centre <= 1)).all() and (size >= 1e-4).all()
        assert not queries.ignore[~layout.negative].any()
        assert (queries.labels >= 0).all() and (queries.labels < 5).all()
        assert (queries.labels[~layout.valid] == 0).all()
        assert (queries.boxes[~layout.valid] == 0.5).all()
        assert not queries.boxes.requires_grad


def test_slots_get_independent_noise():
    torch.manual_seed(0)
    queries = build([target([[40, 20, 60, 40]], [2])], dn_queries=100)
    assert len(queries.boxes[0].unique(dim=0)) == 100
    positives = cxcywh_to_xyxy(queries.boxes[0][~queries.layout.negative[0]])
    smaller = positives < torch.tensor([40 / 96, 20 / 64, 60 / 96, 40 / 64])
    assert (smaller.float().mean(0) - 0.5).abs().max() < 0.25  # every corner moves both ways
    assert len(queries.labels[0].unique()) == 5


def test_corners_of_a_slot_move_by_independent_amounts():
    torch.manual_seed(0)
    queries = build([target([[40, 24, 56, 40]], [2])], dn_queries=4000)  # far from the border: nothing is clamped
    gt = torch.tensor([40 / 96, 24 / 64, 56 / 96, 40 / 64])
    unit = torch.tensor([8 / 96, 8 / 64, 8 / 96, 8 / 64])
    amount = (cxcywh_to_xyxy(queries.boxes[0]) - gt).abs() / unit
    for negative in (False, True):
        correlation = torch.corrcoef(amount[queries.layout.negative[0] == negative].T)
        assert (correlation - torch.eye(4)).abs().max() < 0.12  # standard deviation 0.022


def test_label_noise_covers_positives_and_negatives():
    torch.manual_seed(0)
    queries = build([target([[40, 24, 56, 40]], [2])], dn_queries=4000, label=0.3)
    flipped = queries.labels[0] != 2
    for negative in (False, True):
        share = flipped[queries.layout.negative[0] == negative].float().mean().item()
        assert share == pytest.approx(0.3, abs=0.05)  # standard deviation 0.010


def test_trainer_check_box_has_no_ignored_slot():
    for _ in range(5):
        assert not build([target([[24, 16, 72, 48]], [0])]).ignore.any()
    assert build([target([[0, 0, 96, 64]], [0])]).ignore.any()


def test_noise_comes_from_the_global_generator_and_skips_padding():
    targets = random_targets([2, 3])
    torch.manual_seed(5)
    first = build(targets, dn_queries=12)
    after_first = torch.rand(1)
    torch.manual_seed(5)
    second = build([*targets, target([], [])], dn_queries=12)
    assert torch.equal(after_first, torch.rand(1))  # the additional padding slots draw nothing
    assert torch.equal(first.boxes, second.boxes[:2]) and torch.equal(first.labels, second.labels[:2])
    assert not torch.equal(first.boxes, build(targets, dn_queries=12).boxes)


@pytest.mark.parametrize(("num_gt", "dn_queries"), [([0, 0], 200), ([2, 1], 0)])
def test_no_denoising_queries(num_gt, dn_queries):
    queries = build(random_targets(num_gt), dn_queries=dn_queries)
    assert queries.labels.shape == (2, 0) and queries.boxes.shape == (2, 0, 4) and queries.ignore.shape == (2, 0)
    assert queries.ignore.dtype == torch.bool and queries.layout.slots.tolist() == [0, 0]

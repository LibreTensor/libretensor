"""RT-DETRv2 denoising queries: slot layout, label and box noise, attention mask."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from libretensor.boxes import cxcywh_to_xyxy, elementwise_iou
from libretensor.models.detr import MultiHeadAttention, logit
from libretensor.models.rtdetrv2.denoise import (
    DenoisingQueries,
    attention_mask,
    build_denoising,
    layout_counts,
    noise_boxes,
    noise_labels,
    slot_layout,
)

SIZE = (64, 96)  # (H, W)
FLOOR = 0.0000099999  # sigmoid of the clamped logit of zero and of everything below
CEILING = 0.9999900001


def target(boxes: list, labels: list[int]) -> dict:
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


def build(targets: list[dict], dn_queries: int = 200, num_classes: int = 5, label: float = 0.5, box: float = 1.0):
    return build_denoising(targets, SIZE, num_classes, dn_queries, label, box)


def layout_of(num_gt: list[int], dn_queries: int):
    return slot_layout(num_gt, *layout_counts(num_gt, dn_queries))


def random_targets(num_gt: list[int], num_classes: int = 5) -> list[dict]:
    """Boxes of at least 8 px, some of them touching the border."""
    targets = []
    for n in num_gt:
        low = torch.rand(n, 2) * torch.tensor([60.0, 40.0]) * (torch.rand(n, 2) > 0.2)
        high = low + 8 + torch.rand(n, 2) * (torch.tensor([96.0, 64.0]) - low - 8)
        targets.append({"boxes": torch.cat((low, high), 1), "labels": torch.randint(num_classes, (n,))})
    return targets


COUNTS = [
    # ground truths, dn_queries, positives of a group, groups, width, padding slots, positives with a ground truth
    ([3, 7, 0, 12], 200, 12, 8, 192, [144, 80, 192, 0], 176),
    ([1], 200, 1, 100, 200, [0], 100),
    ([33], 200, 33, 3, 198, [0], 99),
    ([100], 200, 100, 1, 200, [0], 100),
    ([101], 200, 101, 1, 202, [0], 101),
    ([150, 2], 200, 150, 1, 300, [0, 296], 152),
    ([1, 100], 200, 100, 1, 200, [198, 0], 101),
    ([2, 3], 200, 3, 33, 198, [66, 0], 165),
    ([7], 100, 7, 7, 98, [0], 49),
    ([2, 1, 0], 8, 2, 2, 8, [0, 4, 8], 6),
    ([2, 3, 0], 8, 3, 1, 6, [2, 0, 6], 5),
    ([1, 3], 4, 3, 1, 6, [4, 0], 4),
    ([1, 2], 8, 2, 2, 8, [4, 0], 6),
    ([0, 0], 200, 1, 1, 2, [2, 2], 0),  # no ground truth at all: one positive and one negative slot, both padding
    ([5], 0, 0, 0, 0, [0], 0),
]


@pytest.mark.parametrize(("num_gt", "dn_queries", "per_kind", "groups", "width", "padding", "positives"), COUNTS)
def test_slot_counts(num_gt, dn_queries, per_kind, groups, width, padding, positives):
    assert layout_counts(num_gt, dn_queries) == (groups, per_kind)
    layout = layout_of(num_gt, dn_queries)
    assert (layout.groups, layout.per_kind) == (groups, per_kind)
    assert layout.real.shape == (len(num_gt), width) and layout.real.dtype == torch.bool
    assert all(field.shape == (width,) for field in (layout.group, layout.negative, layout.gt_index))
    assert layout.group.dtype == layout.gt_index.dtype == torch.int64 and layout.negative.dtype == torch.bool
    assert (~layout.real).sum(1).tolist() == padding
    assert int((layout.real & ~layout.negative).sum()) == positives == groups * sum(num_gt)
    assert int((layout.real & layout.negative).sum()) == positives
    assert int(layout.negative.sum()) * 2 == width
    if width:
        assert layout.group.max() + 1 == groups and torch.bincount(layout.group).tolist() == [2 * per_kind] * groups


def test_the_largest_image_sets_the_groups_of_every_image():
    assert layout_counts([1], 200) == (100, 1)
    assert layout_counts([1, 100], 200) == (1, 100)  # the first image is left with one positive slot
    assert layout_of([1, 100], 200).real[0].sum() == 2
    assert layout_counts([], 200) == (0, 0)
    # Beyond the budget one group is still built.
    assert layout_counts([150], 200) == (1, 150) and layout_counts([150], 2) == (1, 150)


@pytest.mark.parametrize(("num_gt", "dn_queries"), [([3, 7, 0, 12], 200), ([2, 1, 0], 8), ([1, 3], 4), ([0], 50)])
def test_slot_layout_follows_the_index_rule(num_gt, dn_queries):
    layout = layout_of(num_gt, dn_queries)
    g = layout.per_kind
    for s in range(layout.real.shape[1]):
        assert int(layout.group[s]) == s // (2 * g)
        assert bool(layout.negative[s]) == bool((s % (2 * g)) // g)
        assert int(layout.gt_index[s]) == s % g
        assert layout.real[:, s].tolist() == [s % g < n for n in num_gt]


def kinds(layout, image: int) -> str:
    out, previous = [], 0
    fields = (layout.real[image], layout.group, layout.negative, layout.gt_index)
    for real, group, negative, gt in zip(*(f.tolist() for f in fields), strict=True):
        if group != previous:
            out.append("|")
            previous = group
        out.append(("n" if negative else "p") + str(gt) if real else "--")
    return " ".join(out)


def test_slot_layout():
    """Padding slots lie inside both halves of every group, not at the end."""
    layout = layout_of([2, 1, 0], 8)
    assert kinds(layout, 0) == "p0 p1 n0 n1 | p0 p1 n0 n1"
    assert kinds(layout, 1) == "p0 -- n0 -- | p0 -- n0 --"
    assert kinds(layout, 2) == "-- -- -- -- | -- -- -- --"
    layout = layout_of([1, 2], 8)
    assert kinds(layout, 0) == "p0 -- n0 -- | p0 -- n0 --"
    assert kinds(layout, 1) == "p0 p1 n0 n1 | p0 p1 n0 n1"
    layout = layout_of([2, 3, 0], 8)
    assert kinds(layout, 0) == "p0 p1 -- n0 n1 --"
    assert kinds(layout_of([1], 8), 0) == "p0 n0 | p0 n0 | p0 n0 | p0 n0"
    assert kinds(layout_of([0, 0], 8), 1) == "-- --"


MASK = """11110000111 11110000111 11110000111 11110000111 00001111111 00001111111 00001111111 00001111111
          00000000111 00000000111 00000000111"""


def test_attention_mask():
    """One matrix for the whole batch: it does not depend on the image."""
    allowed = attention_mask(layout_of([2, 1, 0], 8), num_queries=3)
    assert allowed.dtype == torch.bool and allowed.shape == (11, 11)
    expected = torch.tensor([[int(v) for v in row] for row in MASK.split()], dtype=torch.bool)
    assert torch.equal(allowed, expected)
    assert torch.equal(attention_mask(layout_of([0, 2, 2, 1], 8), num_queries=3), expected)


def test_attention_mask_of_a_batch_without_ground_truths():
    allowed = attention_mask(layout_of([0, 0], 200), num_queries=3)
    assert allowed.int().tolist() == [[1] * 5, [1] * 5, [0, 0, 1, 1, 1], [0, 0, 1, 1, 1], [0, 0, 1, 1, 1]]


@pytest.mark.parametrize("num_gt", [[3, 7, 0, 12], [1], [5, 9], [0, 0]])
def test_attention_mask_follows_the_rules(num_gt):
    layout = layout_of(num_gt, 24)
    queries, width, per_group = 4, layout.real.shape[1], 2 * layout.per_kind
    allowed = attention_mask(layout, queries)
    assert allowed.shape == (width + queries, width + queries)
    for u in range(width + queries):
        for v in range(width + queries):
            same = u < width and v < width and u // per_group == v // per_group
            assert bool(allowed[u, v]) == (v >= width or same), (u, v)
    assert allowed.diagonal().all()  # every softmax row has a finite entry


class AttentionStack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(MultiHeadAttention(16, 4) for _ in range(3))

    def forward(self, x: Tensor, allowed: Tensor) -> Tensor:
        for layer in self.layers:
            x = x + layer(x, x, x, allowed)
        return x


def test_mask_isolates_queries_and_groups_but_not_padding():
    torch.manual_seed(0)
    stack = AttentionStack().double()
    layout, width, queries = layout_of([2, 1, 0], 8), 8, 3
    allowed = attention_mask(layout, queries)[None]
    x = torch.randn(3, width + queries, 16, dtype=torch.float64)
    with torch.no_grad():
        base = stack(x, allowed)
        assert base.isfinite().all()

        # The ordinary queries see no denoising slot.
        changed = x.clone()
        changed[:, :width] = torch.randn(3, width, 16, dtype=torch.float64)
        out = stack(changed, allowed)
        assert torch.equal(out[:, width:], base[:, width:])
        assert not torch.equal(out[:, :width], base[:, :width])

        # A group sees no other group.
        changed = x.clone()
        changed[:, 4:8] += 1
        out = stack(changed, allowed)
        assert torch.equal(out[:, :4], base[:, :4]) and not torch.equal(out[:, 4:8], base[:, 4:8])

        # A padding slot is a member of its group: the other slots of the group read it, no one else does.
        assert not layout.real[1, 1]
        changed = x.clone()
        changed[1, 1] += 1
        out = stack(changed, allowed)
        assert (out[1, :4] != base[1, :4]).any(dim=-1).all()
        assert torch.equal(out[1, 4:], base[1, 4:]) and torch.equal(out[[0, 2]], base[[0, 2]])

        # Padding slots that start alike stay alike.
        same = x.clone()
        same[2, :width] = 0.0
        out = stack(same, allowed)
        assert torch.equal(out[2, 0], out[2, 3]) and torch.equal(out[2, 4], out[2, 7])


SMALL, CORNER, SIDE = (0.5, 0.4, 0.2, 0.1), (0.05, 0.95, 0.1, 0.1), (0.95, 0.5, 0.1, 0.2)
LARGE, EMPTY_BATCH = (0.5, 0.5, 0.8, 0.8), (0.5, 0.5, 0.1, 0.1)
NOISED = [
    # box (cx, cy, w, h), negative, signs and draws of (x1, y1, x2, y2), noised box, reference box
    (SMALL, False, "+--+", (0.5, 0.2, 0.9, 0.0), (0.48, 0.395, 0.06, 0.11), None),
    (SMALL, True, "-+-+", (0.5, 0.2, 0.9, 0.0), (0.33, 0.455, 0.16, 0.09), None),
    (SMALL, True, "++-+", (0.5, 0.2, 0.9, 0.0), (0.48, 0.455, -0.14, 0.09), (0.48, 0.455, FLOOR, 0.09)),  # x crosses
    (SMALL, True, "+---", (0.8, 0.5, 0.8, 0.5), (0.50, 0.325, -0.16, 0.10), (0.50, 0.325, FLOOR, 0.10)),
    (SMALL, True, "++--", (0.0, 0.3, 0.6, 0.1), (0.47, 0.405, -0.06, -0.02), (0.47, 0.405, FLOOR, FLOOR)),  # both
    (CORNER, True, "-+++", (0.9, 0.9, 0.5, 0.5), (0.0875, 0.9975, 0.175, 0.005), None),  # clamped
    (SIDE, True, "+-++", (0.5, 0.0, 0.2, 0.0), (0.9875, 0.5, 0.025, 0.4), None),  # clamped
    (LARGE, True, "--++", (0.0, 0.0, 0.0, 0.0), (0.5, 0.5, 1.0, 1.0), (0.5, 0.5, CEILING, CEILING)),
    ((0.0, 0.0, 0.0, 0.0), True, "+-+-", (0.3, 0.9, 0.1, 0.5), (0.0, 0.0, 0.0, 0.0), (FLOOR,) * 4),  # padding slot
    ((0.0, 0.0, 0.0, 0.0), False, "-++-", (0.3, 0.9, 0.1, 0.5), (0.0, 0.0, 0.0, 0.0), (FLOOR,) * 4),
    (EMPTY_BATCH, False, "+--+", (0.5, 0.2, 0.9, 0.0), (0.49, 0.495, 0.03, 0.11), None),
    (EMPTY_BATCH, True, "++-+", (0.5, 0.2, 0.9, 0.0), (0.49, 0.555, -0.07, 0.09), (0.49, 0.555, FLOOR, 0.09)),
]


def signs_of(rows) -> Tensor:
    return torch.tensor([[1 if s == "+" else -1 for s in row] for row in rows])


def assert_reference(got: Tensor, want: Tensor) -> None:
    """Absolute tolerance 1e-6 in general, a relative one of 1e-3 for the smallest value."""
    torch.testing.assert_close(got, want, atol=1e-6, rtol=0)
    small = want < 1e-4
    torch.testing.assert_close(got[small], want[small], atol=0, rtol=1e-3)


def test_box_noise_with_given_draws():
    """Crossed corners are not put back in order: the size is negative and becomes the floor of the logit."""
    gt, negative, signs, draws, noised, reference = zip(*NOISED, strict=True)
    boxes = noise_boxes(
        cxcywh_to_xyxy(torch.tensor(gt)), torch.tensor(negative), signs_of(signs), torch.tensor(draws), box_noise=1.0
    )
    assert boxes.dtype == torch.float32
    torch.testing.assert_close(boxes, torch.tensor(noised), atol=1e-6, rtol=0)
    want = torch.tensor([b if r is None else r for b, r in zip(noised, reference, strict=True)])
    assert_reference(logit(boxes).sigmoid(), want)


def test_corners_after_noise_and_clamp():
    gt = torch.tensor([SMALL, SMALL, SMALL, CORNER, SIDE, LARGE])
    negative = torch.tensor([False, True, True, True, True, True])
    sign = signs_of(["+--+", "-+-+", "++-+", "-+++", "+-++", "--++"])
    draw = torch.tensor([(0.5, 0.2, 0.9, 0.0)] * 3 + [(0.9, 0.9, 0.5, 0.5), (0.5, 0.0, 0.2, 0.0), (0.0,) * 4])
    corners = cxcywh_to_xyxy(noise_boxes(cxcywh_to_xyxy(gt), negative, sign, draw, box_noise=1.0))
    want = [
        (0.45, 0.34, 0.51, 0.45), (0.25, 0.41, 0.41, 0.50), (0.55, 0.41, 0.41, 0.50),
        (0.0, 0.995, 0.175, 1.0), (0.975, 0.3, 1.0, 0.7), (0.0, 0.0, 1.0, 1.0),
    ]
    torch.testing.assert_close(corners, torch.tensor(want), atol=1e-6, rtol=0)


def test_box_noise_scales_with_its_setting():
    gt = cxcywh_to_xyxy(torch.tensor([SMALL, SMALL]))
    negative, sign = torch.tensor([False, True]), signs_of(["+--+", "+--+"])
    boxes = noise_boxes(gt, negative, sign, torch.tensor([(0.5, 0.2, 0.9, 0.0)] * 2), box_noise=0.4)
    want = [(0.4 + 0.02, 0.35 - 0.004, 0.6 - 0.036, 0.45), (0.4 + 0.06, 0.35 - 0.024, 0.6 - 0.076, 0.45 + 0.02)]
    torch.testing.assert_close(cxcywh_to_xyxy(boxes), torch.tensor(want), atol=1e-6, rtol=0)


def draw_noise(corners: tuple[float, ...], count: int, negative: bool, box_noise: float = 1.0) -> tuple[Tensor, ...]:
    gt = torch.tensor(corners).expand(count, 4)
    sign = torch.randint(2, gt.shape) * 2 - 1
    return gt, noise_boxes(gt, torch.full((count,), negative), sign, torch.rand(gt.shape), box_noise)


def test_share_of_collapsed_negatives():
    """Away from the border a quarter of the negatives cross on an axis, 7 / 16 on at least one."""
    torch.manual_seed(0)
    gt, boxes = draw_noise((0.4, 0.42, 0.6, 0.52), 40_000, negative=True)
    crossed = boxes[:, 2:] <= 0
    assert crossed[:, 0].float().mean().item() == pytest.approx(0.25, abs=0.01)
    assert crossed[:, 1].float().mean().item() == pytest.approx(0.25, abs=0.01)
    assert crossed.any(dim=1).float().mean().item() == pytest.approx(7 / 16, abs=0.01)
    reference = logit(boxes).sigmoid()
    assert_reference(reference[:, 2:][crossed], torch.full((int(crossed.sum()),), FLOOR))
    # The centre is the midpoint of the two corners, crossed or not.
    whole = ~crossed.any(dim=1)
    assert elementwise_iou(cxcywh_to_xyxy(boxes[whole]), gt[whole]).max() < 0.25
    assert (boxes[~whole, :2] > 0.3).all() and (boxes[~whole, :2] < 0.7).all()

    gt, boxes = draw_noise((0.4, 0.42, 0.6, 0.52), 40_000, negative=False)
    assert (boxes[:, 2:] > 0).all()  # the corners of a positive cannot cross


@pytest.mark.parametrize("box_noise", [0.4, 1.0])
def test_box_noise_ranges(box_noise):
    torch.manual_seed(0)
    corners = (0.4, 0.42, 0.6, 0.52)  # far from the border: nothing is clamped
    gt, boxes = draw_noise(corners, 40_000, False, box_noise)
    size = (gt[:, 2:] - gt[:, :2]).repeat(1, 2)
    moved = cxcywh_to_xyxy(boxes)
    shift = (moved - gt) / size
    assert shift.abs().max() < box_noise / 2 + 1e-5
    assert shift.amax(0).min() > 0.49 * box_noise and shift.amin(0).max() < -0.49 * box_noise
    assert (moved[:, :2] < moved[:, 2:]).all()
    if box_noise == 1.0:
        assert elementwise_iou(moved, gt).mean().item() == pytest.approx(0.385, abs=0.01)

    gt, boxes = draw_noise(corners, 40_000, True, box_noise)
    low = boxes[:, :2] - boxes[:, 2:] / 2  # the first corner, also where the size is negative
    high = boxes[:, :2] + boxes[:, 2:] / 2
    shift = (torch.cat((low, high), dim=1) - gt) / size
    assert shift.abs().min() > box_noise / 2 - 1e-5 and shift.abs().max() < box_noise + 1e-5
    inwards = (shift[:, 0] > 0) & (shift[:, 2] < 0)
    assert inwards.float().mean().item() == pytest.approx(0.25, abs=0.01)
    assert torch.equal(inwards & (box_noise == 1.0), (boxes[:, 2] <= 0) & (box_noise == 1.0))


def test_reference_boxes_stay_inside_the_range_of_the_clamped_logit():
    torch.manual_seed(0)
    for corners in ((0.0, 0.0, 1.0, 1.0), (0.0, 0.3, 0.3, 0.6), (0.9, 0.9, 1.0, 1.0)):
        for negative in (False, True):
            _, boxes = draw_noise(corners, 10_000, negative)
            reference = logit(boxes).sigmoid()
            assert reference.min() >= FLOOR * (1 - 1e-3) and reference.max() <= CEILING + 1e-6


def test_label_noise():
    """A label is redrawn with half the ratio as probability, from all classes, its own included."""
    torch.manual_seed(0)
    labels = torch.randint(4, (40_000,))
    noised = noise_labels(labels, 4, 0.5)
    changed = noised != labels
    assert changed.float().mean().item() == pytest.approx(0.25 * 3 / 4, abs=0.01)
    shift = (noised - labels)[changed] % 4
    assert all(abs(int(n) / len(shift) - 1 / 3) < 0.02 for n in torch.bincount(shift, minlength=4)[1:])
    assert noised.min() == 0 and noised.max() == 3
    assert torch.equal(noise_labels(labels, 4, 0.0), labels)
    assert (noise_labels(labels, 4, 1.0) != labels).float().mean().item() == pytest.approx(0.5 * 3 / 4, abs=0.01)
    # A redrawn label is uniform over the classes whatever it was before.
    zeros = torch.zeros(40_000, dtype=torch.int64)
    counts = torch.bincount(noise_labels(zeros, 4, 2.0), minlength=4) / 40_000
    assert (counts - 0.25).abs().max() < 0.01
    assert torch.equal(noise_labels(zeros[:10], 1, 1.0), zeros[:10])


@pytest.mark.parametrize(("num_classes", "share"), [(80, 0.246875), (2, 0.125), (1, 0.0)])
def test_share_of_changed_labels(num_classes, share):
    torch.manual_seed(0)
    labels = torch.randint(num_classes, (80_000,))
    changed = (noise_labels(labels, num_classes, 0.5) != labels).float().mean().item()
    assert changed == pytest.approx(share, abs=0.006 if share else 0)


def test_build_assigns_every_slot_to_its_ground_truth():
    """Nearly noise-free slots show which box and label each of them was made from."""
    targets = [
        target([[24, 16, 48, 32], [48, 32, 72, 48]], [3, 1]),
        target([], []),
        target([[24, 32, 36, 48], [36, 16, 60, 40], [60, 24, 72, 32]], [2, 4, 0]),
    ]
    queries = build(targets, dn_queries=12, label=0.0, box=1e-4)
    assert isinstance(queries, DenoisingQueries) and queries._fields == ("layout", "labels", "boxes")
    assert queries.labels.dtype == torch.int64 and queries.boxes.dtype == torch.float32
    assert (queries.layout.groups, queries.layout.per_kind) == (2, 3)
    assert queries.labels.shape == (3, 12) and queries.boxes.shape == (3, 12, 4)
    # Padding slots have the index after the last class.
    assert queries.labels.tolist() == [[3, 1, 5] * 4, [5] * 12, [2, 4, 0] * 4]
    padding = [[0.0, 0.0, 0.0, 0.0]]
    first = [[0.375, 0.375, 0.25, 0.25], [0.625, 0.625, 0.25, 0.25]] + padding
    third = [[0.3125, 0.625, 0.125, 0.25], [0.5, 0.4375, 0.25, 0.375], [0.6875, 0.4375, 0.125, 0.125]]
    expected = torch.tensor([first * 4, padding * 12, third * 4])
    torch.testing.assert_close(queries.boxes, expected, atol=1e-4, rtol=0)
    assert_reference(queries.boxes[~queries.layout.real], torch.full((16, 4), FLOOR))


def test_padding_slots_keep_their_label_and_box_under_any_noise():
    torch.manual_seed(0)
    for _ in range(5):
        queries = build(random_targets([1, 0, 4]), dn_queries=400, label=2.0, box=1.0)
        padding = ~queries.layout.real
        assert padding.sum(dim=1).tolist() == [300, 400, 0]
        assert (queries.labels[padding] == 5).all() and (queries.labels[~padding] < 5).all()
        assert_reference(queries.boxes[padding], torch.full((700, 4), FLOOR))
        assert len(queries.labels[~padding].unique()) == 5  # every real label was redrawn


def test_batch_without_ground_truths(monkeypatch):
    """One positive and one negative padding slot per image, noised from a fixed box that is not empty."""
    torch.manual_seed(0)
    queries = build([target([], []), target([], [])])
    layout = queries.layout
    assert (layout.groups, layout.per_kind) == (1, 1) and not layout.real.any()
    assert layout.negative.tolist() == [False, True] and layout.group.tolist() == [0, 0]
    assert queries.labels.tolist() == [[5, 5], [5, 5]] and queries.boxes.shape == (2, 2, 4)
    positive, negative = cxcywh_to_xyxy(queries.boxes[:, 0]), queries.boxes[:, 1]
    start = torch.tensor([0.45, 0.45, 0.55, 0.55])
    assert ((positive - start).abs() < 0.05 + 1e-6).all() and (queries.boxes[:, 0, 2:] > 0).all()
    assert ((negative[:, :2] - 0.5).abs() < 0.1 + 1e-6).all() and (negative[:, 2:] < 0.3 + 1e-6).all()

    # The slots with given draws.
    sign = signs_of(["+--+", "++-+"])[None]
    draw = torch.tensor([(0.5, 0.2, 0.9, 0.0)] * 2)[None]
    monkeypatch.setattr(torch, "randint", lambda high, shape, **kwargs: (sign + 1) // 2)
    monkeypatch.setattr(torch, "rand", lambda shape, **kwargs: draw)
    queries = build([target([], [])])
    assert_reference(queries.boxes, torch.tensor([[(0.49, 0.495, 0.03, 0.11), (0.49, 0.555, FLOOR, 0.09)]]))


def test_build_invariants():
    torch.manual_seed(0)
    for _ in range(20):
        targets = random_targets([3, 0, 7, 1])
        before = [{k: v.clone() for k, v in t.items()} for t in targets]
        queries = build(targets, dn_queries=40)
        layout = queries.layout
        assert (layout.groups, layout.per_kind) == (2, 7) and queries.boxes.shape == (4, 28, 4)
        assert all(torch.equal(t[k], b[k]) for t, b in zip(targets, before, strict=True) for k in t)
        assert (queries.boxes >= FLOOR * (1 - 1e-3)).all() and (queries.boxes <= CEILING + 1e-6).all()
        assert (queries.labels[layout.real] >= 0).all() and (queries.labels[layout.real] < 5).all()
        assert (queries.labels[~layout.real] == 5).all()
        assert (queries.boxes[~layout.real] < 1.1e-5).all()
        positive = layout.real & ~layout.negative
        assert (queries.boxes[positive][:, 2:] > 1e-3).all()  # the corners of a positive do not cross
        assert not queries.boxes.requires_grad and not queries.labels.requires_grad


def test_slots_get_independent_noise():
    torch.manual_seed(0)
    queries = build([target([[40, 20, 60, 40]], [2])], dn_queries=100)
    assert len(queries.boxes[0].unique(dim=0)) == 100
    positives = cxcywh_to_xyxy(queries.boxes[0][~queries.layout.negative])
    smaller = positives < torch.tensor([40 / 96, 20 / 64, 60 / 96, 40 / 64])
    assert (smaller.float().mean(0) - 0.5).abs().max() < 0.25  # every corner moves both ways
    assert len(queries.labels[0].unique()) == 5


def test_corners_of_a_slot_move_by_independent_amounts():
    torch.manual_seed(0)
    queries = build([target([[40, 24, 56, 40]], [2])], dn_queries=4000)  # far from the border: nothing is clamped
    gt = torch.tensor([40 / 96, 24 / 64, 56 / 96, 40 / 64])
    unit = torch.tensor([8 / 96, 8 / 64, 8 / 96, 8 / 64])
    positive = queries.boxes[0][~queries.layout.negative]
    amount = (cxcywh_to_xyxy(positive) - gt).abs() / unit
    assert amount.max() < 1 + 1e-4
    assert (torch.corrcoef(amount.T) - torch.eye(4)).abs().max() < 0.12  # standard deviation 0.022
    # A negative whose corners did not cross has moved each of them by more.
    negative = queries.boxes[0][queries.layout.negative]
    whole = (negative[:, 2:] > 1e-4).all(dim=1)
    assert whole.float().mean().item() == pytest.approx(9 / 16, abs=0.04)
    amount = (cxcywh_to_xyxy(negative[whole]) - gt).abs() / unit
    assert amount.min() > 1 - 1e-4 and amount.max() < 2 + 1e-4


def test_label_noise_covers_positives_and_negatives():
    torch.manual_seed(0)
    queries = build([target([[40, 24, 56, 40]], [2])], dn_queries=4000, label=0.6)
    changed = queries.labels[0] != 2
    for negative in (False, True):
        share = changed[queries.layout.negative == negative].float().mean().item()
        assert share == pytest.approx(0.3 * 4 / 5, abs=0.05)  # standard deviation 0.010


def test_negative_of_a_box_at_the_border_is_not_set_apart():
    """The clamp can bring a negative back onto its ground truth; there is no flag for such a slot."""
    torch.manual_seed(0)
    queries = build([target([[0, 0, 96, 64]], [0])], dn_queries=400)
    negative = queries.boxes[0][queries.layout.negative]
    full = (negative - torch.tensor([0.5, 0.5, 1.0, 1.0])).abs().amax(dim=1) < 1e-4
    assert full.float().mean().item() == pytest.approx(1 / 16, abs=0.05)  # all four corners moved outwards
    assert full.any() and not hasattr(queries, "ignore")


def test_noise_comes_from_the_global_generator():
    targets = random_targets([2, 3])
    torch.manual_seed(5)
    first = build(targets, dn_queries=12)
    torch.manual_seed(5)
    second = build(targets, dn_queries=12)
    assert torch.equal(first.boxes, second.boxes) and torch.equal(first.labels, second.labels)
    third = build(targets, dn_queries=12)
    assert not torch.equal(first.boxes, third.boxes)


def test_layout_of_an_image_depends_on_its_batch():
    alone = build(random_targets([2]), dn_queries=12)
    together = build(random_targets([2, 3]), dn_queries=12)
    assert (alone.layout.groups, alone.boxes.shape[1]) == (3, 12)
    assert (together.layout.groups, together.boxes.shape[1]) == (2, 12)
    assert kinds(alone.layout, 0) == "p0 p1 n0 n1 | p0 p1 n0 n1 | p0 p1 n0 n1"
    assert kinds(together.layout, 0) == "p0 p1 -- n0 n1 -- | p0 p1 -- n0 n1 --"


@pytest.mark.parametrize("num_gt", [[2, 1], [0, 0]])
def test_no_denoising_queries(num_gt):
    queries = build(random_targets(num_gt), dn_queries=0)
    assert queries.labels.shape == (2, 0) and queries.boxes.shape == (2, 0, 4)
    assert queries.layout.groups == 0 and queries.layout.real.shape == (2, 0)
    assert attention_mask(queries.layout, 3).all()

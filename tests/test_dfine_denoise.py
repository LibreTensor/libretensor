"""D-FINE denoising queries: number of groups, slot layout, padding, noise and the attention mask."""

from __future__ import annotations

import pytest
import torch

from libretensor.models.dfine.denoise import (
    attention_mask,
    build_denoising,
    group_count,
    noise_boxes,
    noise_labels,
    slot_layout,
)

LOW, HIGH = 1e-5 / (1 + 1e-5), 1 / (1 + 1e-5)  # sigmoid of the clamped logit of 0 and of 1


def targets_for(
    counts: list[int], num_classes: int = 5, size: tuple[int, int] = (80, 100), seed: int = 0
) -> list[dict]:
    gen = torch.Generator().manual_seed(seed)
    height, width = size
    out = []
    for count in counts:
        low = torch.rand(count, 2, generator=gen) * 0.5
        high = low + 0.1 + torch.rand(count, 2, generator=gen) * 0.4
        boxes = torch.cat((low, high), -1) * torch.tensor([width, height, width, height])
        out.append({"boxes": boxes, "labels": torch.randint(num_classes, (count,), generator=gen)})
    return out


@pytest.mark.parametrize(
    ("max_gt", "dn_queries", "expected"),
    [(2, 8, 2), (7, 200, 14), (100, 200, 1), (150, 200, 1), (1, 200, 100), (0, 200, 0), (3, 0, 0), (3, 5, 1),
     (3, 6, 1), (3, 12, 2), (1, 1, 1), (1, 3, 1), (7, 100, 7)],
)
def test_group_count(max_gt, dn_queries, expected):
    assert group_count(max_gt, dn_queries) == expected


def test_layout_golden():
    """Two and one ground truth, two groups: positives, then negatives, padding inside both halves."""
    layout = slot_layout([2, 1], group_count(2, 8))
    assert (layout.groups, layout.per_kind) == (2, 2)
    assert layout.group.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert layout.negative.tolist() == [False, False, True, True] * 2
    assert layout.gt_index.tolist() == [0, 1, 0, 1] * 2
    assert layout.real.tolist() == [[True] * 8, [True, False] * 4]
    positives = layout.real & ~layout.negative
    assert int(positives.sum()) == 6 == 3 * 2 and int((~layout.real[1]).sum()) == 4
    assert layout.real.dtype == layout.negative.dtype == torch.bool
    assert layout.group.dtype == layout.gt_index.dtype == torch.int64


def test_mask_golden():
    layout = slot_layout([2, 1], 2)
    mask = attention_mask(layout, 3)
    assert mask.shape == (11, 11) and mask.dtype == torch.bool
    block = ["11110000"] * 4 + ["00001111"] * 4
    assert ["".join(str(int(v)) for v in row) for row in mask[:8, :8]] == block
    assert mask[:, 8:].all() and not mask[8:, :8].any()
    assert torch.equal(mask[:8, :8], mask[:8, :8].T) and mask.diagonal().all()
    # Without denoising slots everything is allowed.
    assert attention_mask(slot_layout([0, 0], 0), 4).all()


@pytest.mark.parametrize(
    ("counts", "dn_queries", "groups", "slots", "positives", "padding"),
    [
        ([3, 7], 200, 14, 196, 140, [112, 0]),
        ([1, 100], 200, 1, 200, 101, [198, 0]),
        ([150, 2], 200, 1, 300, 152, [0, 296]),
        ([1], 200, 100, 200, 100, [0]),
        ([0, 0], 200, 0, 0, 0, [0, 0]),
        ([2, 0], 8, 2, 8, 4, [0, 8]),
        ([2, 1], 8, 2, 8, 6, [0, 4]),
        ([4, 4, 1], 0, 0, 0, 0, [0, 0, 0]),
    ],
)
def test_layouts(counts, dn_queries, groups, slots, positives, padding):
    queries = build_denoising(targets_for(counts), (80, 100), 5, dn_queries, 0.5, 1.0)
    layout = queries.layout
    assert layout.groups == groups and layout.real.shape == (len(counts), slots) and slots % 2 == 0
    assert slots == 2 * max(counts) * groups
    assert int((layout.real & ~layout.negative).sum()) == positives == sum(counts) * groups
    assert (~layout.real).sum(dim=1).tolist() == padding == [2 * groups * (max(counts) - c) for c in counts]
    assert queries.labels.shape == (len(counts), slots) and queries.boxes.shape == (len(counts), slots, 4)
    assert queries.labels.dtype == torch.int64 and queries.boxes.dtype == torch.float32
    # A padding slot has the label of the zero row and the reference of an all-zero box.
    assert (queries.labels[~layout.real] == 5).all() and (queries.labels[layout.real] < 5).all()
    if any(padding):
        assert (queries.boxes[~layout.real] - LOW).abs().max() < 1e-10
    assert LOW == pytest.approx(0.0000099999, abs=1e-10)
    if slots:
        assert queries.boxes.min() > LOW - 1e-10 and queries.boxes.max() < HIGH + 1e-7
        same_group = layout.group[:, None] == layout.group[None]
        assert torch.equal(attention_mask(layout, 7)[:slots, :slots], same_group)
        assert (same_group.sum(dim=1) == 2 * max(counts)).all()


def test_noised_boxes_golden():
    corners = torch.tensor([[0.2, 0.3, 0.6, 0.5]]).expand(3, 4)
    negative = torch.tensor([False, True, True])
    sign = torch.tensor([[1, -1, -1, 1], [1, -1, -1, 1], [-1, -1, 1, 1]])
    draw = torch.tensor([[0.5, 0.2, 0.9, 0.4], [0.5, 0.2, 0.5, 0.4], [0.5, 0.9, 0.0, 0.9]])
    expected = [
        [0.36, 0.41, 0.12, 0.26],
        [0.4, 0.41, 0.2, 0.46],  # the x corners cross: the width is the absolute difference
        [0.4, 0.4, 0.8, 0.58],  # x1 clipped from -0.1 to the border
    ]
    boxes = noise_boxes(corners, negative, sign, draw, 1.0)
    torch.testing.assert_close(boxes, torch.tensor(expected), atol=1e-6, rtol=0)
    # Half the noise: half the displacement.
    half = noise_boxes(corners[:1], negative[:1], sign[:1], draw[:1], 0.5)
    torch.testing.assert_close(half, torch.tensor([[0.38, 0.405, 0.26, 0.23]]), atol=1e-6, rtol=0)


def test_crossing_corners_may_give_a_zero_size():
    corners = torch.tensor([[0.2, 0.3, 0.6, 0.5]])
    sign = torch.tensor([[1, 1, -1, -1]])
    box = noise_boxes(corners, torch.tensor([True]), sign, torch.zeros(1, 4), 1.0)
    torch.testing.assert_close(box, torch.tensor([[0.4, 0.4, 0.0, 0.0]]), atol=1e-7, rtol=0)


def test_positive_and_negative_noise_ranges():
    torch.manual_seed(0)
    targets = targets_for([6, 3], size=(80, 100))
    queries = build_denoising(targets, (80, 100), 5, 240, 0.0, 1.0)
    layout = queries.layout
    assert layout.groups == 20
    scale = torch.tensor([100.0, 80, 100, 80])
    for image, target in enumerate(targets):
        truth = (target["boxes"] / scale)[layout.gt_index.clamp(max=len(target["boxes"]) - 1)]  # [D, 4]
        half = (truth[:, 2:] - truth[:, :2]).repeat(1, 2) / 2
        cx, cy, w, h = queries.boxes[image].unbind(-1)
        low, high = torch.stack((cx - w / 2, cy - h / 2), -1), torch.stack((cx + w / 2, cy + h / 2), -1)
        real = layout.real[image]
        positive, negative = real & ~layout.negative, real & layout.negative
        # A positive corner moves by less than half the box size, so the box contains the object's centre.
        centre = (truth[:, :2] + truth[:, 2:]) / 2
        assert ((low[positive] <= centre[positive] + 1e-6) & (centre[positive] <= high[positive] + 1e-6)).all()
        moved = (torch.cat((low, high), -1) - truth).abs() / half
        assert moved[positive].max() < 1 + 1e-4 and moved[positive].max() > 0.9 and moved[positive].min() < 0.1
        # A negative corner moves by at most twice that; the corners may cross, and the box stays in the image.
        assert (w[real] >= 0).all() and (h[real] >= 0).all()
        assert low[real].min() > -1e-6 and high[real].max() < 1 + 1e-6
        assert (queries.boxes[image][negative] - queries.boxes[image][positive]).abs().max() > 0.1
    # The labels are untouched without label noise.
    for image, target in enumerate(targets):
        real = layout.real[image]
        assert torch.equal(queries.labels[image][real], target["labels"][layout.gt_index[real]])


def test_negative_corners_move_by_one_to_two_units():
    gen = torch.Generator().manual_seed(0)
    corners = torch.tensor([[0.4, 0.4, 0.6, 0.6]]).expand(2000, 4)
    sign = torch.randint(2, (2000, 4), generator=gen) * 2 - 1
    draw = torch.rand(2000, 4, generator=gen)
    for flag, low, high in ((False, 0.0, 1.0), (True, 1.0, 2.0)):
        negative = torch.full((2000,), flag)
        box = noise_boxes(corners, negative, torch.ones_like(sign), draw, 1.0)
        # All corners move right and down: the centre moves by the mean displacement, in units of 0.1.
        shift = (box[:, :2] - 0.5) / 0.1
        assert shift.min() >= low - 1e-5 and shift.max() <= high + 1e-5 and shift.max() - shift.min() > 0.9
    box = noise_boxes(corners, torch.zeros(2000, dtype=torch.bool), sign, draw, 0.4)
    assert (box - torch.tensor([0.5, 0.5, 0.2, 0.2])).abs().max() <= 0.4 * 0.2 + 1e-6


def test_label_noise():
    gen = torch.Generator().manual_seed(0)
    labels = torch.randint(10, (40_000,), generator=gen)
    torch.manual_seed(0)
    noised = noise_labels(labels, 10, 0.5)
    # A quarter is redrawn from all ten classes, a tenth of those draws returns the old class.
    assert (noised != labels).float().mean().item() == pytest.approx(0.25 * 0.9, abs=0.01)
    assert noised.min() == 0 and noised.max() == 9 and noised.dtype == torch.int64
    counts = torch.bincount(noised[noised != labels], minlength=10).float()
    assert counts.min() / counts.max() > 0.85
    assert torch.equal(noise_labels(labels, 10, 0.0), labels)
    assert (noise_labels(labels, 10, 1.0) != labels).float().mean().item() == pytest.approx(0.45, abs=0.01)
    assert torch.equal(noise_labels(torch.zeros(100, dtype=torch.int64), 1, 1.0), torch.zeros(100, dtype=torch.int64))


def test_random_numbers_change_the_noise_but_not_the_layout():
    targets = targets_for([3, 1, 0])
    results = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        results.append(build_denoising(targets, (80, 100), 5, 24, 0.5, 1.0))
    first, second = results
    assert all(torch.equal(a, b) for a, b in zip(first.layout[2:], second.layout[2:]))
    assert first.layout[:2] == second.layout[:2] == (4, 3)
    real = first.layout.real
    assert not torch.equal(first.boxes[real], second.boxes[real])
    assert torch.equal(first.boxes[~real], second.boxes[~real])
    torch.manual_seed(0)
    again = build_denoising(targets, (80, 100), 5, 24, 0.5, 1.0)
    assert torch.equal(again.boxes, first.boxes) and torch.equal(again.labels, first.labels)
    # The slots of an image depend on the largest number of objects in its batch.
    alone = build_denoising(targets[1:], (80, 100), 5, 24, 0.5, 1.0)
    assert alone.layout.real.shape == (2, 24) and alone.layout.groups == 12


def test_nothing_is_drawn_without_slots():
    for targets, dn_queries in ((targets_for([0, 0]), 100), (targets_for([2, 1]), 0), ([], 100)):
        torch.manual_seed(0)
        expected = torch.rand(3)
        torch.manual_seed(0)
        queries = build_denoising(targets, (80, 100), 5, dn_queries, 0.5, 1.0)
        assert torch.equal(torch.rand(3), expected)
        assert queries.boxes.shape == (len(targets), 0, 4) and queries.layout.groups == 0


def test_reference_of_a_box_on_the_border():
    """A noised box that touches the border keeps a reference strictly inside the open unit interval."""
    target = {"boxes": torch.tensor([[0.0, 0.0, 100.0, 80.0]]), "labels": torch.tensor([2])}
    torch.manual_seed(0)
    queries = build_denoising([target], (80, 100), 5, 64, 0.5, 1.0)
    assert queries.layout.groups == 32
    assert queries.boxes.min() > LOW - 1e-10 and abs(queries.boxes.max().item() - HIGH) < 1e-7 and HIGH < 1
    assert queries.boxes.max() < 1 and queries.boxes.min() > 0
    assert not queries.boxes.requires_grad


def test_targets_as_float64_or_empty_rows():
    targets = [
        {"boxes": torch.tensor([[10.0, 10, 50, 40]], dtype=torch.float64),
         "labels": torch.tensor([1], dtype=torch.int32)},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)},
    ]
    queries = build_denoising(targets, (80, 100), 5, 4, 0.5, 1.0)
    assert queries.boxes.dtype == torch.float32 and queries.layout.real.tolist() == [[True] * 4, [False] * 4]
    assert (queries.labels[1] == 5).all() and (queries.boxes[1] - LOW).abs().max() < 1e-10

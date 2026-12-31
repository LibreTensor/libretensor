"""Dynamic-k matching of anchors to ground truths."""

from __future__ import annotations

import pytest
import torch

from helpers import reference_match
from libretensor.models.matching import dynamic_k_match


CAND = [[1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]]
IOU = [[0.90, 0.80, 0.60, 0.30, 0.10, 0.00], [0.00, 0.10, 0.70, 0.70, 0.65, 0.20]]
COST = [[0.5, 1.2, 0.9, 2.0, 3.0, 9.0], [9.0, 4.0, 0.7, 1.5, 0.8, 3.0]]


# k = floor(0.9 + 0.8 + 0.6) = 2 for the first row of IOU and floor(0.7 + 0.7 + 0.65) = 2 for the second.
@pytest.mark.parametrize(
    "cost, iou, matched, matched_iou",
    [
        (COST, IOU, [0, -1, 1, -1, 1, -1], [0.9, 0, 0.7, 0, 0.65, 0]),
        ([[0.5, 1.2, 0.7, 2.0, 3.0, 9.0], COST[1]], IOU, [0, -1, 0, -1, 1, -1], [0.9, 0, 0.6, 0, 0.65, 0]),
        (COST, [IOU[0], [0, 0.1, 0.3, 0.2, 0.1, 0.0]], [0, -1, 1, -1, -1, -1], [0.9, 0, 0.3, 0, 0, 0]),
        (
            [COST[0], [9.0, 4.0, 0.95, 1.5, 0.99, 3.0]],
            [IOU[0], [0, 0.1, 0.5, 0.3, 0.3, 0.1]],
            [0, -1, 0, -1, -1, -1],
            [0.9, 0, 0.6, 0, 0, 0],
        ),
    ],
    ids=["shared anchor", "shared anchor, other winner", "at least one", "loses its only anchor"],
)
def test_small_cases(cost, iou, matched, matched_iou):
    iou = torch.tensor(iou)
    fg, gt = dynamic_k_match(torch.tensor(cost), iou, torch.tensor(CAND, dtype=torch.bool), topq=3)
    assert gt.tolist() == matched
    assert gt.dtype == torch.int64
    assert fg.tolist() == [m >= 0 for m in matched]
    got = torch.where(fg, iou.gather(0, gt.clamp(min=0)[None])[0], 0.0)
    torch.testing.assert_close(got, torch.tensor(matched_iou, dtype=torch.float32))


@pytest.mark.parametrize("seed", range(20))
def test_matches_the_scalar_reference_with_many_ties(seed):
    gen = torch.Generator().manual_seed(seed)
    cost = torch.randint(0, 6, (5, 40), generator=gen).float()  # few distinct values: many ties
    iou = torch.randint(0, 9, (5, 40), generator=gen) / 8.0  # exact in binary
    cand = torch.rand(5, 40, generator=gen) < 0.4
    cand[seed % 5] = False
    cand[(seed + 1) % 5, 3:] = False
    fg, matched = dynamic_k_match(cost, iou, cand, topq=10)
    assert matched.tolist() == reference_match(cost.tolist(), iou.tolist(), cand.tolist(), 10)
    assert torch.equal(fg, matched >= 0)


def test_without_candidates():
    for shape in ((0, 6), (2, 0), (2, 6)):
        fg, matched = dynamic_k_match(torch.zeros(shape), torch.zeros(shape), torch.zeros(shape, dtype=torch.bool), 10)
        assert fg.shape == matched.shape == (shape[1],)
        assert not fg.any()
        assert (matched == -1).all()


def test_candidates_with_infinite_cost_rank_before_all_other_anchors():
    cand = torch.tensor([[False, False, True]])
    _, matched = dynamic_k_match(torch.full((1, 3), torch.inf), torch.zeros(1, 3), cand, topq=10)
    assert matched.tolist() == [-1, -1, 0]

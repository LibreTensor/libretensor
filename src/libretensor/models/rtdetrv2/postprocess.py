"""RT-DETRv2 raw outputs -> detections in the input frame; comparison of raw outputs."""

from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def rtdetrv2_postprocess(
    raw: dict[str, Tensor], score_thr: float, nms_iou: float, max_det: int
) -> list[dict[str, Tensor]]:
    """Per image ``{"boxes": [K, 4] xyxy, "scores": [K], "labels": [K] int64}``.

    Sorted by descending score, ``K <= max_det``. One query may yield several classes. The
    model is trained to emit one box per object, so there is no NMS and ``nms_iou`` is ignored.
    """
    results = []
    for logits, boxes in zip(raw["logits"].float(), raw["boxes"].float()):
        scores = logits.sigmoid()
        visible = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        candidate = (scores > score_thr) & visible[:, None]
        query, labels = candidate.nonzero(as_tuple=True)  # ascending (query, class)
        kept_scores = scores[query, labels]
        order = kept_scores.argsort(descending=True, stable=True)[:max_det]
        results.append({"boxes": boxes[query[order]], "scores": kept_scores[order], "labels": labels[order]})
    return results


def align_queries(reference: list[Tensor], other: list[Tensor]) -> tuple[list[Tensor], int]:
    """Bring the queries of ``other`` into the order of ``reference`` -> ``(aligned, queries moved)``.

    Both are ``[logits [B, K, C], boxes [B, K, 4]]``. The order of the queries carries no meaning,
    and two whose selection scores are closer than the rounding noise may change places between
    runtimes. Sorting by any value would have the same weakness, so every reference query takes the
    other query with the smallest maximum absolute difference. If that is not one-to-one, the
    outputs really differ and come back unchanged.

    The distance is the one the parity check reports, in the units of the outputs, hence aligning
    never increases the reported difference.
    """
    distance = torch.cdist(torch.cat(reference, dim=-1), torch.cat(other, dim=-1), p=float("inf"))  # [B, K, K]
    nearest = distance.argmin(dim=-1)
    identity = torch.arange(nearest.shape[1]).expand_as(nearest)
    if not torch.equal(nearest.sort(dim=-1).values, identity):
        return other, 0
    image = torch.arange(nearest.shape[0])[:, None]
    return [values[image, nearest] for values in other], int((nearest != identity).sum())

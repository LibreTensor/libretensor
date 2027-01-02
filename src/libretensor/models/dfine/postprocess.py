"""D-FINE raw outputs -> detections in the input frame; comparison of raw outputs."""

from __future__ import annotations

import torch
from torch import Tensor

from libretensor.models.rtdetrv2.postprocess import rtdetrv2_postprocess

# Scores are the sigmoids of the logits, boxes without positive width and height are dropped, no NMS.
dfine_postprocess = rtdetrv2_postprocess


def align_queries(reference: list[Tensor], other: list[Tensor]) -> tuple[list[Tensor], int]:
    """Bring the queries of ``other`` into the order of ``reference`` -> ``(aligned, queries moved)``.

    Both are ``[logits [B, K, C], boxes [B, K, 4]]``. The order of the queries carries no meaning,
    and two whose selection scores are closer than the rounding noise may change places between
    runtimes. Several queries of an image may also be equal: encoder tokens on the border of a
    large input share one feature, and all of them that are selected give the same output. So the
    reference queries take, one after the other, the nearest query of ``other`` that is still
    free, by the maximum absolute difference. Equal queries are thereby interchangeable.

    The distance is the one the parity check reports, in the units of the outputs. If the new
    order does not lower that difference, ``other`` comes back unchanged.
    """
    distance = torch.cdist(torch.cat(reference, dim=-1), torch.cat(other, dim=-1), p=float("inf"))  # [B, K, K]
    distance = torch.nan_to_num(distance, nan=torch.inf).clamp(max=torch.finfo(distance.dtype).max)
    identity = torch.arange(distance.shape[1])
    order = torch.empty(distance.shape[:2], dtype=torch.int64)
    for image, rows in enumerate(distance):
        taken = torch.zeros(len(rows), dtype=torch.bool)
        for query, row in enumerate(rows):
            order[image, query] = row.masked_fill(taken, torch.inf).argmin()
            taken[order[image, query]] = True
    image = torch.arange(distance.shape[0])[:, None]
    if not distance[image, identity, order].max() < distance[:, identity, identity].max():
        return other, 0
    return [values[image, order] for values in other], int((order != identity).sum())

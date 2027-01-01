"""ONNX export of RT-DETRv2: matching of the queries and parity of untrained models."""

from __future__ import annotations

import pytest
import torch

from libretensor.data.coco import ClassMap
from libretensor.export import export_onnx
from libretensor.models.registry import build
from libretensor.models.rtdetrv2.postprocess import align_queries
from libretensor.training.checkpoint import save_checkpoint

SMALL = {
    "backbone_width": 16, "hidden_dim": 64, "ffn_dim": 128, "num_heads": 4, "fusion_blocks": 1, "num_queries": 30,
}


def _outputs(seed=0, batch=2, queries=20, classes=5):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(batch, queries, classes, generator=gen), torch.rand(batch, queries, 4, generator=gen) * 640]


def _max_diff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))


# --- alignment ----------------------------------------------------------------------------------


def test_alignment_undoes_a_permutation():
    reference = _outputs()
    gen = torch.Generator().manual_seed(1)
    order = torch.stack([torch.arange(20), torch.arange(20)])
    order[0, [3, 4]] = order[0, [4, 3]]
    order[1, [0, 7, 19]] = order[1, [7, 19, 0]]
    noise = [1e-5, 1e-4]  # boxes are in pixels
    other = [
        t[torch.arange(2)[:, None], order] + scale * (torch.rand(t.shape, generator=gen) - 0.5)
        for t, scale in zip(reference, noise)
    ]
    assert _max_diff(reference, other) > 1
    aligned, moved = align_queries(reference, other)
    assert moved == 5
    assert _max_diff(reference, aligned) < 1e-4


@pytest.mark.parametrize("output", [0, 1], ids=["logits", "boxes"])
def test_alignment_uses_both_outputs(output):
    """Queries that agree in one of the outputs are told apart by the other."""
    reference = _outputs()
    reference[output] = reference[output][:, :1].expand(-1, 20, -1).clone()
    aligned, moved = align_queries(reference, [t.flip(1) for t in reference])
    assert moved == 40 and all(map(torch.equal, aligned, reference))


def test_alignment_leaves_outputs_in_order_alone():
    reference = _outputs()
    other = [t + 1e-5 for t in reference]
    aligned, moved = align_queries(reference, other)
    assert moved == 0 and all(map(torch.equal, aligned, other))


@pytest.mark.parametrize("output, size", [(0, 0.01), (1, 0.01), (1, 3.0)])
def test_alignment_does_not_hide_a_changed_value(output, size):
    reference = _outputs()
    other = [t.flip(1) for t in reference]
    other[output][1, 6, 2] += size
    aligned, moved = align_queries(reference, other)
    assert moved == 40
    assert _max_diff(reference, aligned) == pytest.approx(size, abs=1e-4)


def test_outputs_without_a_one_to_one_match_are_returned_unchanged():
    """One query is another one, as after a near-tie at the selection limit; the rest is swapped."""
    reference = _outputs()
    other = [t.flip(1) for t in reference]
    for values, replacement in zip(other, _outputs(seed=9)):
        values[0, 5] = replacement[0, 5]
    aligned, moved = align_queries(reference, other)
    assert moved == 0 and all(map(torch.equal, aligned, other))
    assert _max_diff(reference, aligned) > 1


def test_alignment_keeps_non_finite_values():
    reference = _outputs()
    for value in (float("nan"), float("inf")):
        other = [t.clone() for t in reference]
        other[0][0, 2, 1] = value
        aligned, _ = align_queries(reference, other)
        assert not aligned[0].isfinite().all()


# --- export -------------------------------------------------------------------------------------


def _export(tmp_path, family, params, num_classes, size):
    """Write the model as a checkpoint and export it."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    save_checkpoint(
        tmp_path / "model.pt", family="rtdetrv2", model_cfg=params,
        class_map=ClassMap(tuple(range(1, num_classes + 1)), tuple(f"class {i}" for i in range(num_classes))),
        model=family.model, ema_model=None, optimizer=None, step=0, epoch=0,
        meta={"config": {"data": {"input_size": [size, size]}, "model": {"family": "rtdetrv2", "params": params}}},
    )
    return export_onnx(tmp_path / "model.pt", tmp_path / "model.onnx")


def test_export_at_the_reference_size(tmp_path):
    """Two queries whose selection scores differ by less than the rounding noise may change places.

    With this seed they did where the test was written; on other machines the order may agree.
    """
    torch.manual_seed(0)
    report = _export(tmp_path, build("rtdetrv2", {}, 80), {}, 80, 640)
    assert report["output_shapes"] == [[1, 300, 80], [1, 300, 4]]
    assert report["max_abs_diff"] <= 1e-3, report


def test_export_with_discrete_sampling(tmp_path):
    """The weights are perturbed on purpose.

    With the initial ones many sampling points of this input size lie exactly on cell borders, where rounding
    decides which cell is read, so the two runtimes may differ although both are right.
    """
    onnx = pytest.importorskip("onnx")
    torch.manual_seed(0)
    params = {**SMALL, "sampling": "discrete"}
    family = build("rtdetrv2", params, 3)
    with torch.no_grad():
        for parameter in family.model.parameters():
            parameter += 0.05 * torch.randn_like(parameter)
    report = _export(tmp_path, family, params, 3, 320)
    assert report["max_abs_diff"] <= 1e-3, report
    operators = {node.op_type for node in onnx.load(str(tmp_path / "model.onnx")).graph.node}
    assert "TopK" in operators and "GridSample" not in operators

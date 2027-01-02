"""ONNX export of RT-DETRv2: matching of the queries and parity of untrained models."""

from __future__ import annotations

import pytest
import torch

from libretensor.data.coco import ClassMap
from libretensor.export import export_onnx, parity_failures
from libretensor.models import detr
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


def test_alignment_is_the_one_shared_function():
    assert align_queries is detr.align_queries
    assert build("rtdetrv2", SMALL, 3).align_raw is detr.align_queries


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


def _rows(tensors, image=0):
    return sorted(map(tuple, torch.cat(tensors, dim=-1)[image].tolist()))


def test_a_query_without_a_counterpart_does_not_stop_the_alignment_of_the_others():
    """One query is another one, as after a near-tie at the selection limit; the rest is swapped.

    Every query takes the nearest one that is still free, so the result is a permutation in any case.
    """
    reference = _outputs()
    other = [t.flip(1) for t in reference]
    for values, replacement in zip(other, _outputs(seed=9)):
        values[0, 5] = replacement[0, 5]
    aligned, moved = align_queries(reference, other)
    assert moved == 40 and all(_rows(a, image) == _rows(o, image) for a, o in [(aligned, other)] for image in (0, 1))
    difference = torch.cat([(a - r).abs() for a, r in zip(aligned, reference)], dim=-1).amax(dim=-1)
    assert (difference > 1).sum() == 1 and difference[0, 14] > 1  # the one query that cannot be repaired
    assert (difference < 1e-6).sum() == 39


def test_equal_queries_are_interchangeable_and_a_swap_among_the_others_is_repaired():
    """Selected tokens on the border of a large input all give the same output.

    A rule that lets every query take its nearest one, free or not, sends all the equal queries to the first
    of them and repairs nothing.
    """
    reference = _outputs()
    for values in reference:
        values[0, 5:13] = values[0, 5]
        values[1, :] = values[1, 0]  # a whole image of equal queries
    other = [t + 1e-5 for t in reference]
    for values in other:
        values[0, [2, 17]] = values[0, [17, 2]]
    assert _max_diff(reference, other) > 1
    aligned, moved = align_queries(reference, other)
    assert moved == 2
    assert _max_diff(reference, aligned) < 1e-4 and _rows(aligned) == _rows(other)
    # Also when the exchanged rows lie on both sides of the block and inside it.
    for values in other:
        values[0, [0, 7]] = values[0, [7, 0]]
    aligned, moved = align_queries(reference, other)
    assert _max_diff(reference, aligned) < 1e-4 and _rows(aligned) == _rows(other)
    # The query at 0 comes back; the copies take the free copy of the lowest index, so those at 5, 6 and 7
    # take the ones at 0, 5 and 6.
    assert moved == 2 + 4


def test_equally_near_queries_go_to_the_lowest_index():
    reference = [torch.zeros(1, 4, 2), torch.tensor([[[0.0, 0, 1, 1], [5, 5, 6, 6], [5, 5, 6, 6], [9, 9, 10, 10]]])]
    other = [reference[0].clone(), reference[1][:, [3, 1, 2, 0]].clone()]
    aligned, moved = align_queries(reference, other)
    assert moved == 2 and all(map(torch.equal, aligned, reference))


def test_alignment_that_does_not_help_returns_the_outputs_unchanged():
    reference = _outputs()
    other = _outputs(seed=5)  # unrelated outputs: no order is better than the given one
    other[1][0, 0] = reference[1][0, 0] + 2000.0  # the largest difference stays whatever the order
    aligned, moved = align_queries(reference, other)
    assert moved == 0 and all(a is o for a, o in zip(aligned, other))


def test_alignment_with_an_equal_largest_difference_returns_the_outputs_unchanged():
    """The first two queries changed places, but the third differs by as much: the new order is not better."""
    reference = [torch.zeros(1, 3, 1), torch.tensor([[[0.0, 0, 1, 1], [10, 10, 11, 11], [100, 100, 101, 101]]])]
    other = [torch.zeros(1, 3, 1), torch.tensor([[[10.0, 10, 11, 11], [0, 0, 1, 1], [110, 110, 111, 111]]])]
    aligned, moved = align_queries(reference, other)
    assert moved == 0 and all(a is o for a, o in zip(aligned, other))
    other[1][0, 2] -= 1.0  # now the exchange lowers the largest difference from 10 to 9
    aligned, moved = align_queries(reference, other)
    assert moved == 2 and torch.equal(aligned[1][0, :2], reference[1][0, :2])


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


def _perturbed(params, num_classes, scale=0.05):
    """A model away from its initial state; the zero row of the label table keeps its value."""
    torch.manual_seed(0)
    family = build("rtdetrv2", params, num_classes)
    with torch.no_grad():
        for name, parameter in family.model.named_parameters():
            if name != "label_table.weight":
                parameter += scale * torch.randn_like(parameter)
    return family


def _graph(tmp_path):
    import onnx

    return onnx.load(str(tmp_path / "model.onnx")).graph


def test_export_at_the_reference_size(tmp_path):
    """Size S as built, 640 x 640: 316 tokens on the border of the finest level are not valid.

    Two queries whose selection scores differ by less than the rounding noise may change places, and all
    selected invalid tokens give the same output; the comparison aligns the queries first.
    """
    torch.manual_seed(0)
    report = _export(tmp_path, build("rtdetrv2", {}, 80), {}, 80, 640)
    assert report["output_shapes"] == [[1, 300, 80], [1, 300, 4]]
    assert report["max_abs_diff"] <= 1e-3, report
    assert parity_failures(report, 1e-3) == []


def test_export_of_a_small_model_holds_no_value_that_is_not_finite(tmp_path):
    from onnx import numpy_helper

    report = _export(tmp_path, _perturbed(SMALL, 3), SMALL, 3, 128)
    assert report["input_shape"] == [1, 3, 128, 128] and report["output_shapes"] == [[1, 30, 3], [1, 30, 4]]
    assert report["max_abs_diff"] <= 1e-4, report
    graph = _graph(tmp_path)
    assert {"TopK", "GridSample"} <= {node.op_type for node in graph.node}
    constants = [numpy_helper.to_array(tensor) for tensor in graph.initializer]
    constants += [numpy_helper.to_array(a.t) for n in graph.node if n.op_type == "Constant" for a in n.attribute
                  if a.name == "value"]
    floats = [c for c in constants if c.dtype.kind == "f"]
    assert len(floats) > 50 and all(torch.from_numpy(c.copy()).isfinite().all() for c in floats)


def test_exported_graph_ends_at_the_evaluation_layer(tmp_path):
    """Trained with three decoder layers and evaluated after the first: the other two are not in the graph."""
    samplers = {}
    for layers in (0, 1):
        params = {**SMALL, "num_decoder_layers": 3, "eval_decoder_layers": layers}
        report = _export(tmp_path, _perturbed(params, 3), params, 3, 128)
        assert report["max_abs_diff"] <= 1e-4, report
        samplers[layers] = sum(node.op_type == "GridSample" for node in _graph(tmp_path).node)
    assert samplers[1] > 0 and samplers[0] == 3 * samplers[1]


def test_export_with_discrete_sampling(tmp_path):
    """The weights are perturbed on purpose.

    With the initial ones many sampling points lie exactly half way between two cells, where rounding decides
    which cell is read, so the two runtimes may differ although both are right.
    """
    params = {**SMALL, "sampling": "discrete"}
    report = _export(tmp_path, _perturbed(params, 3), params, 3, 320)
    assert report["max_abs_diff"] <= 1e-3, report
    operators = {node.op_type for node in _graph(tmp_path).node}
    assert "TopK" in operators and "GridSample" not in operators


def test_export_of_a_model_whose_queries_are_all_the_same_invalid_token(tmp_path):
    """416 x 416 has 204 tokens on the border of the finest level that are not valid; 100 of them are selected.

    An invalid token enters the selection as zeros, so all of them share one feature. The class head is set
    to score that feature highest: features have the same length after the normalisation, so the product with
    the shared one is largest for itself.
    """
    params = {**SMALL, "num_queries": 100}
    family = _perturbed(params, 3)
    model = family.model.eval()
    selection = model.selection
    with torch.no_grad():
        selection.norm.reset_parameters()
        shared = selection.norm(selection.project.bias)
        selection.cls_head.weight.zero_()
        selection.cls_head.weight[1] = shared
        selection.cls_head.bias.copy_(torch.tensor([-100.0, 0.0, -100.0]))
        seen = []
        hook = selection.register_forward_hook(lambda module, args, output: seen.append(output))
        raw = model(torch.randn(1, 3, 416, 416, generator=torch.Generator().manual_seed(1)))
        hook.remove()
    # The construction worked: every selected box is that of an invalid token, and all queries are equal.
    assert seen[0].boxes.shape == (1, 100, 4) and (seen[0].boxes == 1).all()
    assert (seen[0].content == seen[0].content[:, :1]).all()
    for values in raw.values():
        torch.testing.assert_close(values, values[:, :1].expand_as(values), atol=1e-5, rtol=0)
    assert len(family.postprocess(raw, 0.0, 0.5, 300)) == 1

    report = _export(tmp_path, family, params, 3, 416)
    assert report["output_shapes"] == [[1, 100, 3], [1, 100, 4]]
    assert parity_failures(report, 1e-3) == [], report

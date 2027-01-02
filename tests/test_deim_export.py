"""ONNX export of DEIM: parity of untrained models, SiLU on the decoder side, with the exported graph."""

from __future__ import annotations

import pytest
import torch

from libretensor.data.coco import ClassMap
from libretensor.export import export_onnx, parity_failures
from libretensor.models.registry import build
from libretensor.training.checkpoint import save_checkpoint

pytestmark = pytest.mark.usefixtures("one_thread")

SMALL = {
    "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4, "gelan_dim": 16,
    "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8, "num_queries": 30,
}


def _perturbed(params, num_classes, scale=0.05):
    """A model away from its initial state; the two stored constants and the zero row of the label table stay."""
    torch.manual_seed(0)
    family = build("deim", params, num_classes)
    with torch.no_grad():
        for name, parameter in family.model.named_parameters():
            if parameter.requires_grad and name != "label_table.weight":
                parameter += scale * torch.randn_like(parameter)
    return family


def _export(tmp_path, family, params, num_classes, size):
    """Write the model as a checkpoint and export it."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    save_checkpoint(
        tmp_path / "model.pt", family="deim", model_cfg=params,
        class_map=ClassMap(tuple(range(1, num_classes + 1)), tuple(f"class {i}" for i in range(num_classes))),
        model=family.model, ema_model=None, optimizer=None, step=0, epoch=0,
        meta={"config": {"data": {"input_size": list(size)}, "model": {"family": "deim", "params": params}}},
    )
    return export_onnx(tmp_path / "model.pt", tmp_path / "model.onnx")


def _operators(tmp_path) -> list[str]:
    import onnx

    return [node.op_type for node in onnx.load(str(tmp_path / "model.onnx")).graph.node]


@pytest.mark.parametrize("levels", [3, 2])
def test_export_of_a_small_model(tmp_path, levels):
    params = {**SMALL, **({} if levels == 3 else {"feature_levels": 2, "sampling_points": [6, 6]})}
    report = _export(tmp_path, _perturbed(params, 3), params, 3, (128, 160))
    assert report["input_shape"] == [1, 3, 128, 160]
    assert report["output_shapes"] == [[1, 30, 3], [1, 30, 4]]
    assert report["max_abs_diff"] <= 1e-4, report
    assert {"TopK", "GridSample", "Softmax"} <= set(_operators(tmp_path))


def test_exported_graph_has_the_activation_of_the_decoder(tmp_path):
    """SiLU is exported as a sigmoid and a product; with ReLU on the decoder side the graph has fewer of them."""
    counts = {}
    for activation in ("silu", "relu"):
        params = {**SMALL, "decoder_activation": activation}
        report = _export(tmp_path, _perturbed(params, 3), params, 3, (64, 64))
        assert report["max_abs_diff"] <= 1e-4, report
        operators = _operators(tmp_path)
        counts[activation] = (operators.count("Sigmoid"), operators.count("Relu"))
    assert counts["silu"][0] > counts["relu"][0] and counts["silu"][1] < counts["relu"][1]


def test_export_at_the_reference_size(tmp_path):
    """Size S as built, 640 x 640; the comparison aligns the queries first, as for D-FINE."""
    torch.manual_seed(0)
    report = _export(tmp_path, build("deim", {}, 80), {}, 80, (640, 640))
    assert report["output_shapes"] == [[1, 300, 80], [1, 300, 4]]
    assert report["max_abs_diff"] <= 1e-3, report
    logits, boxes = report["output_max_abs"]
    assert logits < 20 and 320 < boxes <= 640
    assert parity_failures(report, 1e-3) == []


def test_export_with_discrete_sampling(tmp_path):
    params = {**SMALL, "sampling": "discrete"}
    report = _export(tmp_path, _perturbed(params, 3), params, 3, (320, 320))
    assert report["max_abs_diff"] <= 1e-3, report
    operators = _operators(tmp_path)
    assert "TopK" in operators and "GridSample" not in operators

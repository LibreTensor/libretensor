"""ONNX export of the raw outputs of a model in evaluation mode; ``postprocess`` is not part of the graph."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from libretensor.inference import checkpoint_config
from libretensor.training.checkpoint import load_checkpoint


def flatten_outputs(raw: Any) -> list[Tensor]:
    """Flatten a raw output (tensor, or nested list/tuple/dict of tensors) depth-first into a list."""
    if isinstance(raw, Tensor):
        return [raw]
    if isinstance(raw, dict):
        return [t for value in raw.values() for t in flatten_outputs(value)]
    if isinstance(raw, (list, tuple)):
        return [t for value in raw for t in flatten_outputs(value)]
    raise TypeError(f"unsupported raw output type {type(raw).__name__}")


class _FlatOutputs(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        return tuple(flatten_outputs(self.model(images)))


def export_onnx(checkpoint_path: str | Path, out_path: str | Path) -> dict[str, Any]:
    """Export with batch size 1 and compare onnxruntime against PyTorch on one random input.

    Returns ``{"path", "input_shape", "output_shapes", "max_abs_diff"}``; judging
    the difference is left to the caller. For a family with ``align_raw`` the
    outputs are aligned first and ``"reordered_rows"`` holds the number of
    entries that changed place. Needs the ``onnx`` extra.
    """
    import onnx  # noqa: F401  (torch.onnx.export needs it)
    import onnxruntime

    family, _, checkpoint = load_checkpoint(checkpoint_path, "cpu")
    height, width = checkpoint_config(checkpoint).data.input_size
    model = _FlatOutputs(family.model).eval()
    example = torch.randn(1, 3, height, width, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        expected = model(example)
    names = [f"output_{i}" for i in range(len(expected))]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (example,), str(out_path), input_names=["images"], output_names=names,
        opset_version=17, dynamo=False,
    )
    session = onnxruntime.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    actual = [torch.from_numpy(a) for a in session.run(None, {"images": example.numpy()})]
    alignment = {}
    if family.align_raw is not None:
        actual, alignment["reordered_rows"] = family.align_raw(list(expected), actual)
    differences = [(a.double() - e.double()).abs().flatten() for a, e in zip(actual, expected, strict=True)]
    max_abs_diff = float(torch.cat(differences).max())  # torch's max propagates NaN, Python's does not
    return {
        "path": str(out_path),
        "input_shape": list(example.shape),
        "output_shapes": [list(e.shape) for e in expected],
        "max_abs_diff": max_abs_diff,
        **alignment,
    }

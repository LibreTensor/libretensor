"""ONNX export of the raw outputs of a model in evaluation mode; ``postprocess`` is not part of the graph."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from libretensor.inference import checkpoint_config
from libretensor.training.checkpoint import load_checkpoint

# Of the largest absolute value of an output: float32 rounding grows with the values. Boxes of a briefly
# trained detector at 640 pixels differed by up to 0.02 between float32 and float64 in PyTorch itself.
RELATIVE_TOLERANCE = 5e-5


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

    Returns ``{"path", "input_shape", "output_shapes", "max_abs_diff", "output_max_abs_diff",
    "output_max_abs"}``; the last two hold, per output, the largest difference and the largest
    absolute value that PyTorch gives. Judging the differences is left to the caller, see
    :func:`parity_failures`. For a family with ``align_raw`` the outputs are aligned first and
    ``"reordered_rows"`` holds the number of entries that changed place. Needs the ``onnx`` extra.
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
        "output_max_abs_diff": [_largest(d) for d in differences],
        "output_max_abs": [_largest(e.double().abs().flatten()) for e in expected],
        **alignment,
    }


def _largest(values: Tensor) -> float:
    return float(values.max()) if values.numel() else 0.0


def parity_failures(report: dict[str, Any], tolerance: float) -> list[tuple[int, float, float]]:
    """Outputs of a report of :func:`export_onnx` that differ too much, as ``(index, difference, tolerance)``.

    An output may differ by ``tolerance + RELATIVE_TOLERANCE * (its largest absolute value in
    PyTorch)``: boxes in pixels round more coarsely than scores. A difference that is not a
    number fails. A report without the values per output is judged as one output of small values.
    """
    differences = report.get("output_max_abs_diff", [report["max_abs_diff"]])
    scales = report.get("output_max_abs", [0.0] * len(differences))
    failures = []
    for index, (difference, scale) in enumerate(zip(differences, scales, strict=True)):
        allowed = tolerance + RELATIVE_TOLERANCE * scale if math.isfinite(scale) else tolerance
        if not difference <= allowed:  # also true for NaN
            failures.append((index, difference, allowed))
    return failures

"""D-FINE regression fixture: stored values that a reorganisation of shared code must reproduce.

``data/dfine_regression.npz`` holds, for the unit-test model with three and with two feature
levels, recorded on the CPU in float32 from fixed seeds:

a. the names and shapes of the state;
b. the raw output in evaluation mode;
c. the raw output in training mode, denoising queries included;
d. both with bilinear and with discrete sampling;
e. every component of the loss for fixed raw outputs and targets;
f. the positional encoding of a map with unequal sides;
g. outputs of the training transform in both of its phases.

The values change only if the family's behaviour changes on purpose.
``python tests/test_dfine_regression.py a b ...`` records the named parts again and keeps the others.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from libretensor.config import DataConfig
from libretensor.models.dfine.augment import train_transform
from libretensor.models.dfine.loss import DfineCriterion
from libretensor.models.dfine.network import DfineNet, decode, edge_offsets, sincos_encoding, weighting_function

pytestmark = pytest.mark.usefixtures("one_thread")

DATA_FILE = Path(__file__).resolve().parent / "data" / "dfine_regression.npz"
TOLERANCE = 1e-6

UNIT = {
    "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4,
    "gelan_dim": 16, "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8, "num_queries": 6, "dn_queries": 8,
}
MODELS = {"three": {}, "two": {"feature_levels": 2, "sampling_points": [6, 6]}}
SAMPLINGS = ("bilinear", "discrete")
NUM_CLASSES = 3
INPUT_SIZE = (64, 96)
# Two, three and no ground truths: one group of six slots, with padding in two of the images.
BOXES = [[[10, 10, 40, 50], [50, 5, 90, 30]], [[0, 0, 96, 64], [20, 20, 30, 30], [60, 40, 90, 60]], []]
LABELS = [[1, 2], [0, 2, 1], []]
ENCODING_MAP = (5, 7, 256)  # rows, columns, width
LOSS_CASES = {"plain": 0, "denoising": 2}  # name -> denoising groups
TRANSFORM_SEEDS = tuple(range(16))
TRANSFORM_SIZE = (64, 80)
PHASES = {"strong": 0, "final": 9}  # name -> epoch of ten
STORED_CONSTANTS = ("fdr_a", "fdr_scale")


def targets() -> list[dict]:
    return [
        {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "labels": torch.tensor(labels).long()}
        for boxes, labels in zip(BOXES, LABELS)
    ]


def build(model: str, sampling: str) -> DfineNet:
    """Seeded initial state with seeded noise on every weight, so that no zero hides a part of the graph."""
    torch.manual_seed(0)
    net = DfineNet(NUM_CLASSES, {**UNIT, **MODELS[model], "sampling": sampling})
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name not in STORED_CONSTANTS:
                param.add_(0.02 * torch.randn(param.shape, generator=gen))
    return net


def flatten(prefix: str, raw: dict) -> dict[str, np.ndarray]:
    out = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            out.update(flatten(f"{prefix}/{key}", value))
        else:
            out[f"{prefix}/{key}"] = value.detach().numpy()
    return out


def state_listing(net: DfineNet) -> np.ndarray:
    return np.array([f"{name} {'x'.join(map(str, value.shape))}" for name, value in net.state_dict().items()])


def forward_outputs(model: str, sampling: str) -> dict[str, np.ndarray]:
    net = build(model, sampling)
    images = torch.randn(len(BOXES), 3, *INPUT_SIZE, generator=torch.Generator().manual_seed(2))
    prefix = f"{model}/{sampling}"
    with torch.no_grad():
        out = flatten(f"{prefix}/eval", net.eval()(images))
        torch.manual_seed(3)  # the denoising draws
        out.update(flatten(f"{prefix}/train", net.train()(images, targets())))
    return out


def loss_case(groups: int) -> tuple[dict, list[dict]]:
    """Seeded raw training output of three layers for images with two, none and three ground truths."""
    gen = torch.Generator().manual_seed(4)
    counts, queries, layers, classes, bins = [2, 0, 3], 6, 3, 4, 8
    batch, width = len(counts), 2 * max(counts) * groups + queries

    def boxes(*shape: int) -> Tensor:
        centre, size = torch.rand(*shape, 2, generator=gen), torch.rand(*shape, 2, generator=gen)
        return torch.cat((0.2 + 0.6 * centre, 0.1 + 0.4 * size), -1)

    train = {
        "size": torch.tensor([80, 100]),
        "dec_logits": 2 * torch.randn(layers, batch, width, classes, generator=gen),
        "enc_logits": 2 * torch.randn(batch, queries, classes, generator=gen),
        "enc_boxes": boxes(batch, queries),
        "pre_logits": 2 * torch.randn(batch, width, classes, generator=gen),
        "pre_boxes": boxes(batch, width),
        "dist_logits": 2 * torch.randn(layers, batch, width, 4, bins + 1, generator=gen),
        "dn_groups": torch.tensor(groups),
    }
    table = weighting_function(bins, 0.5, 0.25)
    train["dec_boxes"] = decode(train["pre_boxes"], edge_offsets(train["dist_logits"], table))
    case_targets = []
    for count in counts:
        low = torch.rand(count, 2, generator=gen) * 0.5
        corners = torch.cat((low, low + 0.1 + 0.4 * torch.rand(count, 2, generator=gen)), -1)
        case_targets.append({
            "boxes": corners * torch.tensor([100.0, 80, 100, 80]),
            "labels": torch.randint(classes, (count,), generator=gen),
        })
    return train, case_targets


def loss_components(name: str) -> dict[str, np.ndarray]:
    train, case_targets = loss_case(LOSS_CASES[name])
    losses = DfineCriterion(4, {"fdr_bins": 8})({"train": train}, case_targets)
    return {f"loss/{name}/{key}": value.detach().numpy() for key, value in losses.items()}


def scene() -> tuple[np.ndarray, dict]:
    """An image of 100 x 150 with a gradient background and three boxes, each of its own colour."""
    rows, cols = np.mgrid[0:100, 0:150]
    image = np.stack((rows + 40, cols + 30, (rows + cols) // 2 + 60), axis=-1).astype(np.uint8)
    boxes = [[10, 8, 60, 50], [70, 20, 140, 90], [30, 60, 58, 96]]
    for (x1, y1, x2, y2), colour in zip(boxes, ((220, 40, 40), (40, 200, 60), (50, 60, 230))):
        image[y1:y2, x1:x2] = colour
    target = {
        "boxes": torch.tensor(boxes, dtype=torch.float32), "labels": torch.tensor([0, 1, 2]),
        "orig_size": (100, 150), "image_id": 0, "scale": 1.0, "pad": (0.0, 0.0),
    }
    return image, target


def transform_outputs() -> dict[str, np.ndarray]:
    data_cfg = DataConfig(input_size=TRANSFORM_SIZE)
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (data_cfg.mean, data_cfg.std))
    transform = train_transform(data_cfg, {})
    out = {}
    for phase, epoch in PHASES.items():
        transform.on_epoch_start(epoch, 10)
        for seed in TRANSFORM_SEEDS:
            torch.manual_seed(seed)
            image, target = transform(*scene())
            prefix = f"transform/{phase}/{seed}"
            # The pixels are exact integers before the normalisation.
            out[f"{prefix}/pixels"] = ((image * std + mean) * 255).round().to(torch.uint8).numpy()
            out[f"{prefix}/boxes"] = target["boxes"].numpy()
            out[f"{prefix}/labels"] = target["labels"].numpy()
    return out


def compute(part: str) -> dict[str, np.ndarray]:
    if part == "a":
        return {f"state/{model}": state_listing(build(model, "bilinear")) for model in MODELS}
    if part in "bcd":  # one forward pair gives all three
        out = {}
        for model in MODELS:
            for sampling in SAMPLINGS:
                out.update(forward_outputs(model, sampling))
        return out
    if part == "e":
        out = {}
        for name in LOSS_CASES:
            out.update(loss_components(name))
        return out
    if part == "f":
        return {"encoding": sincos_encoding(*ENCODING_MAP).numpy()}
    if part == "g":
        return transform_outputs()
    raise ValueError(f"unknown part {part!r}")


def part_of(key: str) -> str:
    head = key.split("/")[0]
    return {"state": "a", "loss": "e", "encoding": "f", "transform": "g"}.get(head, "b")


@pytest.fixture(scope="module")
def stored() -> dict[str, np.ndarray]:
    with np.load(DATA_FILE, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def assert_same(stored: dict[str, np.ndarray], computed: dict[str, np.ndarray], part: str) -> None:
    expected = {key: value for key, value in stored.items() if part_of(key) == part}
    assert set(computed) == set(expected) and expected
    for key, value in computed.items():
        want = expected[key]
        assert value.shape == want.shape and value.dtype == want.dtype, key
        if value.dtype.kind == "f":
            np.testing.assert_allclose(value, want, rtol=0, atol=TOLERANCE, err_msg=key)
        else:
            assert np.array_equal(value, want), key


def test_state_names_and_shapes(stored):
    assert_same(stored, compute("a"), "a")
    for sampling in SAMPLINGS:  # the sampling mode does not change the state
        for model in MODELS:
            assert np.array_equal(state_listing(build(model, sampling)), stored[f"state/{model}"])
    digest = hashlib.sha256("\n".join(stored["state/three"]).encode()).hexdigest()
    assert (len(stored["state/three"]), len(stored["state/two"]), digest[:16]) == STATE_SUMMARY


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_outputs_in_both_modes(stored, model, sampling):
    prefix = f"{model}/{sampling}/"
    computed = forward_outputs(model, sampling)
    expected = {key: value for key, value in stored.items() if key.startswith(prefix)}
    assert set(computed) == set(expected) and len(expected) == 2 + 11
    for key, value in computed.items():
        assert value.shape == expected[key].shape and value.dtype == expected[key].dtype, key
        np.testing.assert_allclose(value, expected[key], rtol=0, atol=TOLERANCE, err_msg=key)
    train = f"{prefix}train/train/"
    assert stored[train + "dec_logits"].shape == (2, 3, 6 + 6, NUM_CLASSES) and stored[train + "dn_groups"] == 1
    # The two sampling modes read different cells.
    other = f"{model}/{SAMPLINGS[1 - SAMPLINGS.index(sampling)]}/eval/logits"
    assert np.abs(stored[prefix + "eval/logits"] - stored[other]).max() > 1e-3


def test_loss_components(stored):
    assert_same(stored, compute("e"), "e")
    assert len([key for key in stored if key.startswith("loss/denoising/")]) == 17
    assert stored["loss/denoising/loss_dn"] > 0 and stored["loss/plain/loss_dn"] == 0


def test_positional_encoding(stored):
    assert_same(stored, compute("f"), "f")
    rows, cols, width = ENCODING_MAP
    assert stored["encoding"].shape == (rows * cols, width)


def test_training_transform(stored):
    """Sixteen seeded samples of each phase: pixels, boxes and labels."""
    computed = compute("g")
    assert_same(stored, computed, "g")
    kept = {
        phase: {len(computed[f"transform/{phase}/{seed}/labels"]) for seed in TRANSFORM_SEEDS} for phase in PHASES
    }
    assert kept["final"] == {3} and len(kept["strong"]) > 1  # only the strong phase loses boxes


# Entries of the state with three and with two levels, and the start of the digest of the first listing.
STATE_SUMMARY = (767, 599, "c5babe4c9c34379a")


def record(parts: list[str]) -> None:
    data = {}
    if DATA_FILE.exists():
        with np.load(DATA_FILE, allow_pickle=False) as old:
            data = {key: old[key] for key in old.files if part_of(key) not in parts}
    for part in parts:
        data.update(compute(part))
    DATA_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA_FILE, **data)
    listing = data["state/three"]
    digest = hashlib.sha256("\n".join(listing).encode()).hexdigest()[:16]
    print(f"{len(data)} arrays; STATE_SUMMARY = ({len(listing)}, {len(data['state/two'])}, {digest!r})")


if __name__ == "__main__":
    torch.set_num_threads(1)
    # Parts b, c and d come from the same forward passes.
    record(sorted({"b" if part in "cd" else part for part in sys.argv[1:]}) or ["a", "b", "e", "f", "g"])

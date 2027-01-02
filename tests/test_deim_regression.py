"""DEIM regression fixture: stored values that a reorganisation of shared code must reproduce.

``data/deim_regression.npz`` holds, recorded on the CPU in float32 from fixed seeds:

a. nothing: the names and shapes of the state are those of the D-FINE fixture and are compared with it;
b. the raw output in evaluation and in training mode with SiLU on the decoder side, of the unit-test
   model in full and of size S as the evaluation output and every 97th value of each training entry;
c. every component of the loss with the matchability-aware class term, for the fixed raw outputs
   and targets of the D-FINE fixture;
d. nothing: with ReLU and the varifocal loss the values are those of the D-FINE fixture, bit for bit
   those that D-FINE computes;
e. a mosaic of four synthetic images with two given maps: boxes, labels, a digest and every eighth
   pixel of the image;
f. a batch of four mixed at a given ratio;
g. the phases of twelve epochs and seeded outputs of the training transform in each of them.

The values change only if the family's behaviour changes on purpose.
``python tests/test_deim_regression.py a b ...`` records the named parts again and keeps the others.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from helpers import RawSamples, mosaic_sources
from libretensor.config import DataConfig
from libretensor.models.deim.augment import Affine, DeimBatchMixup, DeimTrainTransform, mixup, mosaic
from libretensor.models.deim.family import DEIM_DEFAULTS
from libretensor.models.dfine.family import resolve_params
from libretensor.models.dfine.loss import DfineCriterion
from libretensor.models.dfine.network import DfineNet, decode, edge_offsets, weighting_function
from libretensor.models.registry import build as build_family

pytestmark = pytest.mark.usefixtures("one_thread")

DATA_FILE = Path(__file__).resolve().parent / "data" / "deim_regression.npz"
DFINE_FILE = DATA_FILE.with_name("dfine_regression.npz")
TOLERANCE = 1e-6

# The models, inputs and targets of the D-FINE fixture, so that its stored values can be compared with.
UNIT = {
    "encoder_dim": 64, "hidden_dim": 64, "encoder_ffn_dim": 128, "ffn_dim": 128, "num_heads": 4,
    "gelan_dim": 16, "gelan_depth": 1, "num_decoder_layers": 2, "fdr_bins": 8, "num_queries": 6, "dn_queries": 8,
}
MODELS = {"three": {}, "two": {"feature_levels": 2, "sampling_points": [6, 6]}}
SAMPLINGS = ("bilinear", "discrete")
NUM_CLASSES = 3
INPUT_SIZE = (64, 96)
BOXES = [[[10, 10, 40, 50], [50, 5, 90, 30]], [[0, 0, 96, 64], [20, 20, 30, 30], [60, 40, 90, 60]], []]
LABELS = [[1, 2], [0, 2, 1], []]
LOSS_CASES = {"plain": 0, "denoising": 2}  # name -> denoising groups
STORED_CONSTANTS = ("fdr_a", "fdr_scale")

SIZE_S_INPUT = (128, 160)  # 420 tokens, more than the 300 queries
STRIDE = 97
MAPS = {"first": Affine(10.0, (20, -10), 0.8), "second": Affine(-10.0, (-85.4, 63.7), 1.5)}
MIX_RATIO = 0.473219
PHASE_KEYS = {"aug_warmup_epochs": 2, "dense_stop_epoch": 8, "final_epochs": 2}
PHASE_EPOCHS = {"warmup": 0, "dense": 2, "ordinary": 8, "closed": 10}  # name -> first epoch of twelve
TRANSFORM_SEEDS = tuple(range(6))
TRANSFORM_SIZE = (64, 80)


def targets() -> list[dict]:
    return [
        {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "labels": torch.tensor(labels).long()}
        for boxes, labels in zip(BOXES, LABELS)
    ]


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


def build(params: dict, num_classes: int, activation: str | None) -> DfineNet:
    """Seeded initial state with seeded noise on every weight; without ``activation`` as D-FINE builds the network."""
    torch.manual_seed(0)
    net = DfineNet(num_classes, params) if activation is None else DfineNet(num_classes, params, activation)
    gen = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, param in net.named_parameters():
            if name not in STORED_CONSTANTS:
                param.add_(0.02 * torch.randn(param.shape, generator=gen))
    return net


def unit_outputs(model: str, sampling: str, activation: str | None) -> dict[str, np.ndarray]:
    """The forward pair of the D-FINE fixture with the given activation on the decoder side."""
    net = build({**UNIT, **MODELS[model], "sampling": sampling}, NUM_CLASSES, activation)
    images = torch.randn(len(BOXES), 3, *INPUT_SIZE, generator=torch.Generator().manual_seed(2))
    prefix = f"{model}/{sampling}"
    with torch.no_grad():
        out = flatten(f"{prefix}/eval", net.eval()(images))
        torch.manual_seed(3)  # the denoising draws
        out.update(flatten(f"{prefix}/train", net.train()(images, targets())))
    return out


def size_s_outputs() -> dict[str, np.ndarray]:
    net = build({}, 80, "silu")
    images = torch.randn(1, 3, *SIZE_S_INPUT, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        out = flatten("s/eval", net.eval()(images))
        torch.manual_seed(3)
        train = flatten("s/train", net.train()(images, targets()[:1]))
    out.update({key: np.ascontiguousarray(value.reshape(-1)[::STRIDE]) for key, value in train.items()})
    return out


def loss_case(groups: int) -> tuple[dict, list[dict]]:
    """Seeded raw training output of three layers for images with two, none and three ground truths."""
    gen = torch.Generator().manual_seed(4)
    counts, queries, layers, classes, bins = [2, 0, 3], 6, 3, 4, 8
    batch, width = len(counts), 2 * max(counts) * groups + queries

    def boxes(*shape: int) -> torch.Tensor:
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


def loss_components(name: str, class_loss: str | None) -> dict[str, np.ndarray]:
    """With the class loss named, or without it as D-FINE builds its criterion."""
    train, case_targets = loss_case(LOSS_CASES[name])
    criterion = DfineCriterion(4, {"fdr_bins": 8}, **({} if class_loss is None else {"class_loss": class_loss}))
    losses = criterion({"train": train}, case_targets)
    return {f"loss/{name}/{key}": value.detach().numpy() for key, value in losses.items()}


def mosaic_outputs() -> dict[str, np.ndarray]:
    out = {}
    for name, affine in MAPS.items():
        image, target = mosaic(mosaic_sources(), affine)
        digest = hashlib.sha256(np.ascontiguousarray(image).tobytes()).digest()
        out[f"mosaic/{name}/boxes"] = target["boxes"].numpy()
        out[f"mosaic/{name}/labels"] = target["labels"].numpy()
        out[f"mosaic/{name}/digest"] = np.frombuffer(digest, dtype=np.uint8)
        out[f"mosaic/{name}/pixels"] = np.ascontiguousarray(image[::8, ::8])
    return out


def mixed_batch() -> dict[str, np.ndarray]:
    images = torch.randn(4, 3, 16, 24, generator=torch.Generator().manual_seed(6))
    counts = (3, 0, 5, 2)
    gen = torch.Generator().manual_seed(7)
    batch = [
        {"boxes": 16 * torch.rand(count, 4, generator=gen), "labels": torch.randint(80, (count,), generator=gen)}
        for count in counts
    ]
    mixed, merged = mixup(images, batch, MIX_RATIO)
    out = {"mixup/images": mixed.numpy(), "mixup/counts": np.array([len(t["labels"]) for t in merged])}
    for index, target in enumerate(merged):
        out[f"mixup/{index}/boxes"] = target["boxes"].numpy()
        out[f"mixup/{index}/labels"] = target["labels"].numpy()
    return out


def phase_outputs() -> dict[str, np.ndarray]:
    keys = resolve_params(PHASE_KEYS, "deim", DEIM_DEFAULTS)
    data_cfg = DataConfig(input_size=TRANSFORM_SIZE)
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (data_cfg.mean, data_cfg.std))
    train, batch = DeimTrainTransform(data_cfg, keys), DeimBatchMixup(keys)
    dataset = RawSamples(mosaic_sources())
    train.bind(dataset)
    phases = []
    for epoch in range(12):
        train.on_epoch_start(epoch, 12)
        batch.on_epoch_start(epoch, 12)
        assert train.phase == batch.phase
        phases.append(train.phase)
    out = {"phases/sequence": np.array(phases)}
    for phase, epoch in PHASE_EPOCHS.items():
        train.on_epoch_start(epoch, 12)
        for seed in TRANSFORM_SEEDS:
            torch.manual_seed(seed)
            dataset.read.clear()
            image, target = train(*dataset.load_raw(seed % 4))
            prefix = f"phases/{phase}/{seed}"
            # The pixels are exact integers before the normalisation, except after the photometric distortion.
            out[f"{prefix}/pixels"] = ((image * std + mean) * 255).round().to(torch.uint8).numpy()
            out[f"{prefix}/boxes"] = target["boxes"].numpy()
            out[f"{prefix}/labels"] = target["labels"].numpy()
            out[f"{prefix}/read"] = np.array(dataset.read)
    return out


def compute(part: str) -> dict[str, np.ndarray]:
    if part == "b":
        units = [unit_outputs(model, "bilinear", "silu") for model in MODELS]
        return {**units[0], **units[1], **size_s_outputs()}
    if part == "c":
        out = {}
        for name in LOSS_CASES:
            out.update(loss_components(name, "mal"))
        return out
    if part == "e":
        return mosaic_outputs()
    if part == "f":
        return mixed_batch()
    if part == "g":
        return phase_outputs()
    raise ValueError(f"unknown part {part!r}")


def part_of(key: str) -> str:
    return {"loss": "c", "mosaic": "e", "mixup": "f", "phases": "g"}.get(key.split("/")[0], "b")


@pytest.fixture(scope="module")
def stored() -> dict[str, np.ndarray]:
    with np.load(DATA_FILE, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="module")
def stored_dfine() -> dict[str, np.ndarray]:
    with np.load(DFINE_FILE, allow_pickle=False) as data:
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


@pytest.mark.parametrize("activation", ["silu", "relu"])
def test_state_names_and_shapes_are_those_of_the_dfine_fixture(stored_dfine, activation):
    for model in MODELS:
        for sampling in SAMPLINGS:
            net = build({**UNIT, **MODELS[model], "sampling": sampling}, NUM_CLASSES, activation)
            assert np.array_equal(state_listing(net), stored_dfine[f"state/{model}"])
        family = build_family("deim", {**UNIT, **MODELS[model], "decoder_activation": activation}, NUM_CLASSES)
        assert np.array_equal(state_listing(family.model), stored_dfine[f"state/{model}"])


def test_outputs_in_both_modes(stored, stored_dfine):
    computed = compute("b")
    assert_same(stored, computed, "b")
    assert len(computed) == 3 * (2 + 11)
    assert stored["s/eval/logits"].shape == (1, 300, 80) and stored["s/eval/boxes"].shape == (1, 300, 4)
    assert stored["three/bilinear/train/train/dec_logits"].shape == (2, 3, 6 + 6, NUM_CLASSES)
    # Not the function of D-FINE: the same weights and inputs, another activation.
    for key in ("three/bilinear/eval/logits", "two/bilinear/eval/boxes", "three/bilinear/train/train/dec_logits"):
        assert stored[key].shape == stored_dfine[key].shape
        assert np.abs(stored[key] - stored_dfine[key]).max() > 1e-3, key


def test_loss_components(stored, stored_dfine):
    assert_same(stored, compute("c"), "c")
    for name in LOSS_CASES:
        keys = sorted(key.split("/")[-1] for key in stored if key.startswith(f"loss/{name}/"))
        theirs = sorted(key.split("/")[-1] for key in stored_dfine if key.startswith(f"loss/{name}/"))
        assert len(keys) == 17 and keys == sorted(key.replace("vfl", "mal") for key in theirs)
        for key in theirs:
            ours = stored[f"loss/{name}/{key.replace('vfl', 'mal')}"]
            with_class_term = ["loss", "loss_vfl", "loss_aux", "loss_pre", "loss_enc"]
            changed = key in with_class_term or (key == "loss_dn" and name != "plain")
            assert (ours != stored_dfine[f"loss/{name}/{key}"]) == changed, (name, key)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_with_relu_the_outputs_are_those_of_dfine(stored_dfine, model, sampling):
    """Bit for bit what D-FINE computes now, and within its tolerance what its fixture stores."""
    computed = unit_outputs(model, sampling, "relu")
    live = unit_outputs(model, sampling, None)
    assert computed.keys() == live.keys() and len(live) == 2 + 11
    for key, value in computed.items():
        assert np.array_equal(value, live[key]), key
        np.testing.assert_allclose(value, stored_dfine[key], rtol=0, atol=TOLERANCE, err_msg=key)


def test_with_the_varifocal_loss_the_components_are_those_of_dfine(stored_dfine):
    for name in LOSS_CASES:
        computed = loss_components(name, "vfl")
        live = loss_components(name, None)
        assert list(computed) == list(live) and len(live) == 17
        for key, value in computed.items():
            assert np.array_equal(value, live[key]), key
            np.testing.assert_allclose(value, stored_dfine[key], rtol=0, atol=TOLERANCE, err_msg=key)


def test_mosaic_with_given_maps(stored):
    assert_same(stored, compute("e"), "e")
    assert stored["mosaic/first/pixels"].shape == (107, 120, 3) and stored["mosaic/first/digest"].shape == (32,)
    expected = [
        (199.9015, 86.1100, 327.0105, 230.6589), (528.9602, 189.8902, 670.9935, 418.1767),
        (265.8569, 441.7713, 488.5892, 668.1108), (500.9707, 423.9065, 538.0893, 449.9933),
    ]
    np.testing.assert_allclose(stored["mosaic/first/boxes"], expected, rtol=0, atol=1e-3)
    assert stored["mosaic/second/boxes"][0].tolist() == pytest.approx([0, 51.6379, 0, 322.6672], abs=1e-3)
    assert stored["mosaic/second/labels"].tolist() == [1, 2, 3, 4]


def test_mixed_batch_of_four(stored):
    assert_same(stored, compute("f"), "f")
    assert stored["mixup/counts"].tolist() == [5, 3, 5, 7] and stored["mixup/images"].shape == (4, 3, 16, 24)


def test_phases_and_the_pipeline_of_each(stored):
    computed = compute("g")
    assert_same(stored, computed, "g")
    assert stored["phases/sequence"].tolist() == ["warmup"] * 2 + ["dense"] * 6 + ["ordinary"] * 2 + ["closed"] * 2
    read = {phase: [len(stored[f"phases/{phase}/{seed}/read"]) for seed in TRANSFORM_SEEDS] for phase in PHASE_EPOCHS}
    assert set(read["dense"]) == {1, 4}  # with and without a mosaic
    assert all(set(read[phase]) == {1} for phase in ("warmup", "ordinary", "closed"))
    kept = {phase: {len(stored[f"phases/{phase}/{seed}/labels"]) for seed in TRANSFORM_SEEDS} for phase in PHASE_EPOCHS}
    assert kept["warmup"] == kept["closed"] == {1}  # flip and letterbox lose no box
    assert max(kept["dense"]) > 1


def record(parts: list[str]) -> None:
    data = {}
    if DATA_FILE.exists():
        with np.load(DATA_FILE, allow_pickle=False) as old:
            data = {key: old[key] for key in old.files if part_of(key) not in parts}
    for part in parts:
        data.update(compute(part))
    DATA_FILE.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA_FILE, **data)
    print(f"{len(data)} arrays, {DATA_FILE.stat().st_size} bytes")


if __name__ == "__main__":
    torch.set_num_threads(1)
    record(sorted(set(sys.argv[1:])) or ["b", "c", "e", "f", "g"])

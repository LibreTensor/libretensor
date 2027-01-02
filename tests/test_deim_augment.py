"""DEIM augmentation (arXiv 2412.04234): the four phases, the mosaic with its worked geometry, the batch mixup."""

from __future__ import annotations

import math
import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from helpers import MOSAIC_BOXES, MOSAIC_SIZES, RawSamples, make_target, mosaic_sources
from libretensor.config import DataConfig, load_config
from libretensor.data.augment import randint, uniform
from libretensor.models.deim import augment
from libretensor.models.deim.augment import (
    CLOSED, DENSE, ORDINARY, WARMUP, Affine, DeimBatchMixup, DeimTrainTransform, compose, draw_affine, mixup,
    mixup_ratio, mosaic, phase_of, tile, warp_boxes, warp_image,
)
from libretensor.models.deim.family import DEIM_DEFAULTS
from libretensor.models.dfine.augment import train_transform as dfine_train_transform
from libretensor.models.dfine.family import resolve_params
from libretensor.models.rtdetrv2.augment import Rtdetrv2TrainTransform

pytestmark = pytest.mark.usefixtures("one_thread")

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CANVAS_BOXES = [
    (66.5625, 80, 199.6875, 240), (512.3333, 133.125, 645.6667, 399.375), (239.5, 500.9415, 479, 746),
    (487.52, 434.5333, 530.12, 460.1333),
]
FIRST = Affine(10.0, (20, -10), 0.8)
SECOND = Affine(-10.0, (-85.4, 63.7), 1.5)
IDENTITY = Affine(0.0, (0, 0), 1.0)


def params(**changes) -> dict:
    return resolve_params(changes, "deim", DEIM_DEFAULTS)


def transform(size=(640, 640), **changes) -> DeimTrainTransform:
    return DeimTrainTransform(DataConfig(input_size=size), params(**changes))


def marker(height: int, width: int) -> np.ndarray:
    """An image in which no two pixels are equal."""
    index = np.arange(height * width, dtype=np.int64).reshape(height, width)
    return np.stack((index % 251, index // 251 % 251, index // 63001), axis=-1).astype(np.uint8)


# --- phases ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name, epochs, dense, ordinary, closed", [
    ("deim_n_coco", 152, (4, 77), (78, 147), (148, 151)), ("deim_s_coco", 124, (4, 63), (64, 119), (120, 123)),
    ("deim_m_coco", 94, (4, 48), (49, 89), (90, 93)), ("deim_l_coco", 52, (4, 28), (29, 49), (50, 51)),
    ("deim_x_coco", 52, (4, 28), (29, 49), (50, 51)), ("deim_smoke_overfit", 300, (4, 153), (154, 297), (298, 299)),
])
def test_phases_of_the_shipped_configs_golden(name, epochs, dense, ordinary, closed):
    cfg = load_config(CONFIG_DIR / f"{name}.toml")
    assert cfg.optim.epochs == epochs
    keys = params(**cfg.model.params)
    train, batch = DeimTrainTransform(cfg.data, keys), DeimBatchMixup(keys)
    phases = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for epoch in range(epochs):
            train.on_epoch_start(epoch, epochs)
            batch.on_epoch_start(epoch, epochs)
            assert train.phase == batch.phase
            phases.append(train.phase)
            assert train.ordinary.strong == (epoch < closed[0])
    expected = [WARMUP] * 4 + [DENSE] * (dense[1] - 3) + [ORDINARY] * (ordinary[1] - dense[1]) + [CLOSED] * (
        closed[1] - ordinary[1])
    assert phases == expected and len(expected) == epochs
    assert (phases.index(DENSE), phases.index(ORDINARY), phases.index(CLOSED)) == (dense[0], ordinary[0], closed[0])


def test_phase_sequence_of_both_objects():
    keys = params(aug_warmup_epochs=2, dense_stop_epoch=8, final_epochs=2)
    expected = [WARMUP] * 2 + [DENSE] * 6 + [ORDINARY] * 2 + [CLOSED] * 2
    for obj in (DeimTrainTransform(DataConfig(), keys), DeimBatchMixup(keys)):
        assert obj.phase is None
        phases = []
        for epoch in range(12):
            obj.on_epoch_start(epoch, 12)
            obj.on_epoch_start(epoch, 12)  # a second call changes nothing
            phases.append(obj.phase)
        assert phases == expected
        for epoch in (9, 3, 11, 5):  # any order, as after a resume
            obj.on_epoch_start(epoch, 12)
            assert obj.phase == expected[epoch]


def test_order_of_the_phase_tests():
    # The final epochs first, then the warm-up, then the dense phase.
    assert [phase_of(e, 4, 3, 3, 2) for e in range(4)] == [WARMUP, WARMUP, CLOSED, CLOSED]
    assert [phase_of(e, 6, 2, 2, 1) for e in range(6)] == [WARMUP, WARMUP, ORDINARY, ORDINARY, ORDINARY, CLOSED]
    assert [phase_of(e, 5, 0, 3, 0) for e in range(5)] == [DENSE, DENSE, DENSE, ORDINARY, ORDINARY]
    assert [phase_of(e, 3, 0, 0, 0) for e in range(3)] == [ORDINARY] * 3
    assert [phase_of(e, 2, 1, 5, 4) for e in range(2)] == [CLOSED] * 2


@pytest.mark.parametrize("keys, epochs, text", [
    ({"dense_stop_epoch": 8, "final_epochs": 2}, 10, None),
    ({"dense_stop_epoch": 9, "final_epochs": 2}, 10, "final phase starts at epoch 8, before dense_stop_epoch = 9"),
    ({"dense_stop_epoch": 4, "final_epochs": 4}, 8, None),
    ({"dense_stop_epoch": 4, "final_epochs": 4}, 4, "final_epochs = 4 covers all 4 epochs"),
    ({"dense_stop_epoch": 4, "final_epochs": 4}, 3, "final_epochs = 4 covers all 3 epochs"),
    # Without warm-up and dense phase: the run has a first epoch that is not a final one, or it has none.
    ({"aug_warmup_epochs": 0, "dense_stop_epoch": 0, "final_epochs": 4}, 5, None),
    ({"aug_warmup_epochs": 0, "dense_stop_epoch": 0, "final_epochs": 4}, 4, "final_epochs = 4 covers all 4 epochs"),
    ({"aug_warmup_epochs": 0, "dense_stop_epoch": 0, "final_epochs": 0}, 1, None),
    ({"aug_warmup_epochs": 0, "dense_stop_epoch": 1, "final_epochs": 0}, 1, None),
    ({"aug_warmup_epochs": 0, "dense_stop_epoch": 2, "final_epochs": 0}, 1, "epoch 1, before dense_stop_epoch = 2"),
])
def test_warning_when_the_final_epochs_cut_a_phase(keys, epochs, text):
    off = {"photometric": False, "zoom_out": False, "iou_crop": False}  # the wrapped transform then stays silent
    for obj in (DeimTrainTransform(DataConfig(), params(**keys, **off)), DeimBatchMixup(params(**keys))):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for epoch in range(epochs):
                obj.on_epoch_start(epoch, epochs)
        assert len(caught) == (0 if text is None else 1)  # once per object
        if text is not None:
            assert text in str(caught[0].message)
            assert ("dense_stop_epoch" in str(caught[0].message)) == ("before" in text)


# --- the three pipelines --------------------------------------------------------------------------


def test_three_instances_of_the_transform_of_dfine(monkeypatch):
    calls = []
    original = Rtdetrv2TrainTransform.on_epoch_start

    def record(self, epoch, total_epochs):
        calls.append(self)
        original(self, epoch, total_epochs)

    monkeypatch.setattr(Rtdetrv2TrainTransform, "on_epoch_start", record)
    train = transform(final_epochs=3, zoom_out_max=2.5, iou_crop_prob=0.6, flip_prob=0.25, dense_stop_epoch=6)
    assert not isinstance(train, Rtdetrv2TrainTransform)
    pipelines = (train.ordinary, train.plain, train.tail)
    assert all(type(p) is Rtdetrv2TrainTransform for p in pipelines) and len({id(p) for p in pipelines}) == 3
    rows = [(p.photometric, p.zoom_out, p.iou_crop, p.final_epochs) for p in pipelines]
    assert rows == [(True, True, True, 3), (False, False, False, 0), (True, False, False, 0)]
    shared = [(p.zoom_out_max, p.iou_crop_prob, p._flip.p, p.input_size) for p in pipelines]
    assert shared == [(2.5, 0.6, 0.25, (640, 640))] * 3
    for epoch in range(10):
        train.on_epoch_start(epoch, 10)
        assert train.ordinary.strong == (epoch < 7) and train.plain.strong and train.tail.strong
    assert calls == [train.ordinary] * 10  # the two others are never told the epoch
    quiet = transform(photometric=False)
    assert (quiet.ordinary.photometric, quiet.plain.photometric, quiet.tail.photometric) == (False, False, False)


class Chosen:
    """Stands in for the three pipelines and the mosaic of a transform and records which of them ran."""

    def __init__(self, train: DeimTrainTransform) -> None:
        self.log: list[str] = []
        for name in ("ordinary", "plain", "tail"):
            setattr(train, name, self._pipeline(name, getattr(train, name)))
        train.mosaic = self._mosaic

    def _pipeline(self, name, real):
        def run(image, target):
            self.log.append(name)
            return image, target

        run.on_epoch_start = real.on_epoch_start
        return run

    def _mosaic(self, image, target):
        self.log.append("mosaic")
        return image, target


def test_pipeline_of_every_phase():
    train = transform(aug_warmup_epochs=2, dense_stop_epoch=8, final_epochs=2, mosaic_prob=1.0)
    chosen = Chosen(train)
    sample = (np.zeros((8, 8, 3), np.uint8), make_target())
    train(*sample)
    assert chosen.log == ["plain"]  # before the first epoch
    for epoch in range(12):
        train.on_epoch_start(epoch, 12)
        chosen.log.clear()
        state = torch.get_rng_state()
        train(*sample)
        expected = ["plain"] if epoch < 2 else ["mosaic", "tail"] if epoch < 8 else ["ordinary"]
        assert chosen.log == expected, epoch
        assert torch.equal(torch.get_rng_state(), state) == (not 2 <= epoch < 8)  # one draw in the dense phase only


@pytest.mark.parametrize("prob", [0.0, 0.3, 0.5, 1.0])
def test_branch_draw_of_the_dense_phase(prob):
    train = transform(aug_warmup_epochs=0, dense_stop_epoch=5, mosaic_prob=prob)
    chosen = Chosen(train)
    train.on_epoch_start(0, 10)
    sample = (np.zeros((8, 8, 3), np.uint8), make_target())
    for seed in range(40):
        torch.manual_seed(seed)
        first, second = float(torch.rand(())), float(torch.rand(()))
        torch.manual_seed(seed)
        chosen.log.clear()
        train(*sample)
        if prob == 0:  # nothing is drawn
            assert chosen.log == ["ordinary"] and float(torch.rand(())) == first
        else:  # exactly one number, and the mosaic for a value below the probability
            assert chosen.log == (["mosaic", "tail"] if first < prob else ["ordinary"])
            assert float(torch.rand(())) == second


def test_without_mosaic_and_warmup_the_transform_is_that_of_dfine():
    """Bit for bit in every epoch, and the random generator ends in the same state."""
    size = (64, 80)
    ours = transform(size, mosaic_prob=0.0, aug_warmup_epochs=0, dense_stop_epoch=6, final_epochs=2)
    theirs = dfine_train_transform(DataConfig(input_size=size), {"final_epochs": 2})
    image, target = mosaic_sources()[3]
    for epoch in range(8):
        ours.on_epoch_start(epoch, 8)
        theirs.on_epoch_start(epoch, 8)
        for seed in range(6):
            torch.manual_seed(seed)
            a_image, a_target = ours(image, target)
            a_state = torch.get_rng_state()
            torch.manual_seed(seed)
            b_image, b_target = theirs(image, target)
            assert torch.equal(a_image, b_image) and torch.equal(torch.get_rng_state(), a_state)
            assert a_target.keys() == b_target.keys()
            assert torch.equal(a_target["boxes"], b_target["boxes"])
            assert torch.equal(a_target["labels"], b_target["labels"])


def test_mosaic_needs_the_dataset():
    train = transform(aug_warmup_epochs=0, mosaic_prob=1.0)
    train.on_epoch_start(0, 100)
    with pytest.raises(RuntimeError, match=r"bind\(dataset\)"):
        train(*mosaic_sources()[0])
    train.on_epoch_start(99, 100)  # no mosaic, no dataset needed
    train(*mosaic_sources()[0])


def test_transform_can_be_sent_to_a_worker():
    train = transform(aug_warmup_epochs=1, dense_stop_epoch=6)
    train.bind(RawSamples(mosaic_sources()))
    train.on_epoch_start(1, 10)
    copy = pickle.loads(pickle.dumps(train))
    assert copy.phase == DENSE and len(copy.dataset) == 4 and copy.mosaic_prob == 0.5


# --- mosaic ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("size, expected", [
    ((480, 640), (320, 426)), ((640, 480), (426, 320)), ((427, 640), (320, 479)), ((375, 500), (320, 426)),
    ((320, 320), (320, 320)), ((100, 150), (320, 480)), ((1000, 200), (1600, 320)), ((320, 1001), (320, 1001)),
    ((333, 500), (320, 480)), ((3, 4), (320, 426)),
])
def test_tile_size(size, expected):
    image = marker(*size)
    boxes = torch.tensor([[0.0, 0.0, size[1], size[0]], [1.0, 2.0, 3.0, 2.5]])
    resized, moved = tile(image, boxes)
    assert resized.shape == (*expected, 3) and resized.dtype == np.uint8 and moved.dtype == torch.float64
    assert min(expected) == 320 and max(expected) == 320 * max(size) // min(size)
    factors = (expected[1] / size[1], expected[0] / size[0])
    assert moved[0].tolist() == pytest.approx([0, 0, expected[1], expected[0]], abs=1e-9)
    assert moved[1].tolist() == pytest.approx([factors[0], 2 * factors[1], 3 * factors[0], 2.5 * factors[1]], abs=1e-12)
    if expected == size:
        assert resized is image


def test_tile_is_a_bilinear_resize_of_the_bytes():
    rows, cols = np.mgrid[0:100, 0:150]
    image = np.stack((rows * 2, cols, rows + cols), axis=-1).astype(np.uint8)
    resized, _ = tile(image, torch.zeros(0, 4))
    # A linear ramp stays one: 320 / 100 samples per source row, mirrored at the border.
    centre = resized[40:280, 60:420].astype(np.float64)
    assert np.abs(np.diff(centre[:, :, 0], n=2, axis=0)).max() <= 1
    assert np.abs(np.diff(centre[:, :, 1], n=2, axis=1)).max() <= 1
    assert abs(float(resized[160, 240, 1]) - (240 + 0.5) / 3.2) <= 1
    small, _ = tile(marker(640, 960), torch.zeros(0, 4))  # shrinking averages: no pixel is just picked
    assert small.shape == (320, 480, 3)


def test_canvas_of_the_worked_example_golden():
    canvas, boxes, labels = compose(mosaic_sources())
    assert canvas.shape == (852, 958, 3) and canvas.dtype == np.uint8
    assert boxes.dtype == torch.float64 and labels.tolist() == [1, 2, 3, 4]
    np.testing.assert_allclose(boxes.numpy(), CANVAS_BOXES, rtol=0, atol=1e-3)
    tiles = [tile(image, target["boxes"])[0] for image, target in mosaic_sources()]
    assert [t.shape[:2] for t in tiles] == [(320, 426), (426, 320), (320, 479), (320, 426)]
    offsets = [(0, 0), (479, 0), (0, 426), (479, 426)]
    expected = np.zeros_like(canvas)
    for piece, (left, top) in zip(tiles, offsets):
        expected[top : top + piece.shape[0], left : left + piece.shape[1]] = piece
    assert np.array_equal(canvas, expected)
    covered = sum(piece.shape[0] * piece.shape[1] for piece in tiles)
    assert (canvas.reshape(-1, 3) == 0).all(axis=1).sum() >= 852 * 958 - covered  # black elsewhere
    factors = [(0.665625, 0.666667), (0.666667, 0.665625), (0.748437, 0.749415), (0.852000, 0.853333)]
    for piece, (height, width), expected_factors in zip(tiles, MOSAIC_SIZES, factors):
        assert (piece.shape[1] / width, piece.shape[0] / height) == pytest.approx(expected_factors, abs=1e-6)


def test_canvas_of_four_equal_images():
    image = marker(480, 640)
    canvas, boxes, _ = compose([(image, make_target([[0, 0, 640, 480]], [0]))] * 4)
    assert canvas.shape == (640, 852, 3)
    assert boxes.tolist() == [[0, 0, 426, 320], [426, 0, 852, 320], [0, 320, 426, 640], [426, 320, 852, 640]]
    with pytest.raises(ValueError, match="four images"):
        compose([(image, make_target())] * 3)


def test_identity_map():
    """Angle 0, scale 1 and no shift: the canvas with the tiles and the boxes of the tiles at their offsets."""
    canvas, boxes, labels = compose(mosaic_sources())
    image, target = mosaic(mosaic_sources(), IDENTITY)
    assert np.array_equal(image, canvas) and image.dtype == np.uint8
    assert target["boxes"].dtype == torch.float32 and torch.equal(target["boxes"], boxes.float())
    np.testing.assert_allclose(target["boxes"].numpy(), CANVAS_BOXES, rtol=0, atol=1e-3)
    assert torch.equal(target["labels"], labels) and target["labels"].dtype == torch.int64
    # The other entries are those of the first image.
    assert (target["image_id"], target["orig_size"]) == (10, (480, 640))
    assert set(target) == set(mosaic_sources()[0][1])


def test_first_draw_golden():
    canvas, boxes, _ = compose(mosaic_sources())
    hulls = warp_boxes(boxes, FIRST, (852, 958))
    expected = [
        (199.9015, 86.1100, 327.0105, 230.6589), (528.9602, 189.8902, 670.9935, 418.1767),
        (265.8569, 441.7713, 488.5892, 668.1108), (500.9707, 423.9065, 538.0893, 449.9933),
    ]
    np.testing.assert_allclose(hulls.numpy(), expected, rtol=0, atol=1e-3)
    assert (math.cos(math.radians(10)), math.sin(math.radians(10))) == pytest.approx((0.984808, 0.173648), abs=1e-6)
    # A box can only grow by the rotation, here scaled by 0.8.
    grown = (hulls[:, 2:] - hulls[:, :2]) / (0.8 * (boxes[:, 2:] - boxes[:, :2]))
    assert (grown > 1).all()

    # Pixels: the output pixel takes the canvas pixel that holds the point its centre comes from.
    unique = marker(852, 958)
    mapped = warp_image(unique, FIRST)
    assert np.array_equal(mapped[310, 447], unique[307, 392])
    assert np.array_equal(mapped[400, 600], unique[384, 600])
    assert not mapped[0, 0].any()  # comes from outside the canvas

    def back(x, y):
        x, y = x - 499, y - 416
        return 479 + (0.984808 * x + 0.173648 * y) / 0.8, 426 + (0.984808 * y - 0.173648 * x) / 0.8

    assert back(447.5, 310.5) == pytest.approx((392.7031, 307.3071), abs=1e-3)
    assert back(600.5, 400.5) == pytest.approx((600.5831, 384.8877), abs=1e-3)
    assert back(0.5, 0.5) == pytest.approx((-224.8469, 22.7200), abs=1e-3)

    # Through the rest of the pipeline: the letterbox to 640 x 640 scales by 0.668058.
    train = transform(photometric=False, flip_prob=0.0)
    image, target = train.tail(*mosaic(mosaic_sources(), FIRST))
    letterboxed = [
        (133.5459, 57.5265, 218.4621, 154.0936), (353.3764, 126.8577, 448.2629, 279.3665),
        (177.6080, 295.1291, 326.4062, 446.3371), (334.6777, 283.1943, 359.4751, 300.6219),
    ]
    assert image.shape == (3, 640, 640) and min(640 / 852, 640 / 958) == pytest.approx(0.668058, abs=1e-6)
    np.testing.assert_allclose(target["boxes"].numpy(), letterboxed, rtol=0, atol=1e-3)
    assert target["labels"].tolist() == [1, 2, 3, 4]


def test_second_draw_golden():
    """The shift is rounded to whole pixels; one box leaves the canvas and one is cut at its border."""
    canvas, boxes, _ = compose(mosaic_sources())
    clipped = warp_boxes(boxes, SECOND, (852, 958))
    expected = [
        (0, 51.6379, 0, 322.6672), (366.9546, 13.9496, 633.2669, 441.9868), (59.7280, 600.7044, 477.3511, 852),
        (408.8085, 489.2902, 478.4058, 538.2029),
    ]
    np.testing.assert_allclose(clipped.numpy(), expected, rtol=0, atol=1e-3)
    assert torch.equal(clipped, warp_boxes(boxes, Affine(-10.0, (-85, 64), 1.5), (852, 958)))
    assert np.array_equal(warp_image(canvas, SECOND), warp_image(canvas, Affine(-10.0, (-85, 64), 1.5)))
    # The hulls before the clipping, from the definition of the map.
    cos, sin = math.cos(math.radians(-10)), math.sin(math.radians(-10))
    corners = boxes[:, [0, 1, 2, 1, 0, 3, 2, 3]].reshape(4, 4, 2) - torch.tensor([479.0, 426.0])
    x = 479 + 1.5 * (cos * corners[..., 0] - sin * corners[..., 1]) - 85
    y = 426 + 1.5 * (sin * corners[..., 0] + cos * corners[..., 1]) + 64
    hulls = torch.stack((x.amin(1), y.amin(1), x.amax(1), y.amax(1)), dim=1)
    unclipped = [(-305.3809, 51.6379, -67.0515, 322.6672), None, (59.7280, 600.7044, 477.3511, 1025.0908), None]
    for hull, want in zip(hulls, unclipped):
        if want is not None:
            assert hull.tolist() == pytest.approx(want, abs=1e-3)

    # The mosaic keeps the box without width; the pipeline after it removes it with its label.
    image, target = mosaic(mosaic_sources(), SECOND)
    assert target["boxes"].shape == (4, 4) and target["labels"].tolist() == [1, 2, 3, 4]
    train = transform(photometric=False, flip_prob=0.0)
    _, final = train.tail(image, target)
    assert final["labels"].tolist() == [2, 3, 4]
    scaled = np.array(expected[1:]) * min(640 / 852, 640 / 958)
    np.testing.assert_allclose(final["boxes"].numpy(), scaled, rtol=0, atol=1e-3)


def test_shift_is_rounded_half_up():
    canvas = marker(40, 60)
    for drawn, whole in (((2.5, -2.5), (3, -2)), ((-0.5, 0.49), (0, 0)), ((5.4, -5.6), (5, -6))):
        assert np.array_equal(warp_image(canvas, Affine(0.0, drawn, 1.0)), warp_image(canvas, Affine(0.0, whole, 1.0)))
    moved = warp_image(canvas, Affine(0.0, (3, -2), 1.0))
    assert np.array_equal(moved[:-2, 3:], canvas[2:, :-3]) and not moved[-2:].any() and not moved[:, :3].any()
    boxes = torch.tensor([[10.0, 10, 20, 30]])
    assert warp_boxes(boxes, Affine(0.0, (2.5, -2.5), 1.0), (40, 60)).tolist() == [[13, 8, 23, 28]]
    # The centre of the canvas goes to the centre plus the shift.
    point = torch.tensor([[30.0, 20, 30, 20]])
    moved_point = warp_boxes(point, Affine(7.0, (4, 3), 1.3), (40, 60))[0].tolist()
    assert moved_point == pytest.approx([34, 23, 34, 23], abs=1e-9)


def test_pixels_and_boxes_move_together():
    """A coloured rectangle stays inside the hull of its box, and touches all four sides of it."""
    canvas = np.zeros((300, 400, 3), np.uint8)
    canvas[100:180, 150:260] = (200, 100, 50)
    box = torch.tensor([[150.0, 100, 260, 180]])
    for affine in (FIRST, Affine(-7.0, (13, 22), 1.2), Affine(3.0, (-31, 5), 0.6), Affine(0.0, (0, 0), 1.5)):
        mapped = warp_image(canvas, affine)
        rows, cols = np.nonzero(mapped.any(axis=2))
        x1, y1, x2, y2 = warp_boxes(box, affine, (300, 400))[0].tolist()
        assert x1 - 1 <= cols.min() <= x1 + 1 and x2 - 1 <= cols.max() + 1 <= x2 + 1
        assert y1 - 1 <= rows.min() <= y1 + 1 and y2 - 1 <= rows.max() + 1 <= y2 + 1
        assert {tuple(v) for v in mapped[rows, cols]} == {(200, 100, 50)}  # nearest neighbour: no new colour


@pytest.mark.parametrize("size", [(852, 958), (7, 5), (33, 64), (640, 640), (1, 1)])
def test_mapped_image_does_not_depend_on_the_block_height(size):
    """One row at a time, a height that does not divide the canvas, the whole canvas and more than it."""
    height, width = size
    gen = np.random.default_rng(height)
    canvas = gen.integers(0, 256, (height, width, 3), dtype=np.uint8)
    assert augment.WARP_BLOCK_ROWS == 32
    random = Affine(gen.uniform(-10, 10), (0.1 * width, -0.1 * height), gen.uniform(0.5, 1.5))
    for affine in (FIRST, SECOND, IDENTITY, random):
        reference = warp_image(canvas, affine, block_rows=1)
        assert reference.shape == canvas.shape and reference.dtype == np.uint8
        for rows in (7, 32, height, height + 100):
            assert np.array_equal(warp_image(canvas, affine, block_rows=rows), reference), rows
        assert np.array_equal(warp_image(canvas, affine), reference)
    with pytest.raises(ValueError, match="block_rows"):
        warp_image(canvas, IDENTITY, block_rows=0)


def test_mapped_image_equals_the_definition_pixel_by_pixel():
    canvas = marker(23, 31)
    affine = Affine(8.0, (2.6, -1.4), 0.9)
    cos, sin = math.cos(math.radians(8.0)), math.sin(math.radians(8.0))
    expected = np.zeros_like(canvas)
    for row in range(23):
        for col in range(31):
            x, y = col + 0.5 - 15.5 - 3, row + 0.5 - 11.5 + 1
            source_x = math.floor(15.5 + (cos * x + sin * y) / 0.9)
            source_y = math.floor(11.5 + (cos * y - sin * x) / 0.9)
            if 0 <= source_x < 31 and 0 <= source_y < 23:
                expected[row, col] = canvas[source_y, source_x]
    assert np.array_equal(warp_image(canvas, affine), expected)


def test_draws_of_a_mosaic_and_their_order():
    """Three indices with replacement, then the angle, the shift in x, the shift in y and the scale."""
    dataset = RawSamples(mosaic_sources())
    train = transform()
    train.bind(dataset)
    image, target = mosaic_sources()[0]
    for seed in range(5):
        torch.manual_seed(seed)
        indices = [randint(4) for _ in range(3)]
        height, width = compose([mosaic_sources()[index] for index in (0, *indices)])[0].shape[:2]
        angle = uniform(-10, 10)
        shifts = (uniform(-0.1 * width, 0.1 * width), uniform(-0.1 * height, 0.1 * height))
        affine = Affine(angle, shifts, uniform(0.5, 1.5))
        after = float(torch.rand(()))
        torch.manual_seed(seed)
        dataset.read.clear()
        drawn_image, drawn = train.mosaic(image, target)
        assert dataset.read == indices and float(torch.rand(())) == after
        assert drawn_image.shape == (height, width, 3)
        state = torch.get_rng_state()
        forced_image, forced = train.mosaic(image, target, indices=indices, affine=affine)
        assert torch.equal(torch.get_rng_state(), state)  # forced values replace every draw
        assert np.array_equal(drawn_image, forced_image) and torch.equal(drawn["boxes"], forced["boxes"])
        assert drawn["labels"].tolist() == [1, *(index + 1 for index in indices)]
    torch.manual_seed(0)
    a = draw_affine((852, 958))
    assert -10 <= a.angle <= 10 and abs(a.shift[0]) <= 95.8 and abs(a.shift[1]) <= 85.2 and 0.5 <= a.scale <= 1.5


def test_sample_of_the_dense_phase():
    """After the whole pipeline: the configured size and type, boxes inside the image and at least a pixel wide."""
    dataset = RawSamples(mosaic_sources())
    size = (192, 256)
    train = transform(size, aug_warmup_epochs=0, dense_stop_epoch=5)
    train.bind(dataset)
    train.on_epoch_start(0, 10)
    counts = []
    for seed in range(16):
        torch.manual_seed(seed)
        dataset.read.clear()
        image, target = train(*dataset.load_raw(seed % 4))
        boxes = target["boxes"]
        assert image.shape == (3, *size) and image.dtype == torch.float32 and image.isfinite().all()
        assert boxes.dtype == torch.float32 and target["labels"].dtype == torch.int64
        assert len(boxes) == len(target["labels"]) <= len(dataset.read)
        assert (boxes[:, :2] >= 0).all() and (boxes[:, 2] <= size[1]).all() and (boxes[:, 3] <= size[0]).all()
        assert ((boxes[:, 2:] - boxes[:, :2]) >= 1).all()
        assert (target["scale"], target["pad"]) == (1.0, (0.0, 0.0)) and target["image_id"] == 10 + seed % 4
        assert len(dataset.read) in (1, 4)  # its own image, and three more for a mosaic
        counts.append(len(dataset.read))
    assert 3 <= counts.count(4) <= 13
    assert torch.equal(dataset.samples[0][1]["boxes"], torch.tensor([MOSAIC_BOXES[0]], dtype=torch.float32))


# --- mixup ----------------------------------------------------------------------------------------


def batch_of(counts, size=(8, 12), seed=0):
    gen = torch.Generator().manual_seed(seed)
    images = torch.randn(len(counts), 3, *size, generator=gen)
    targets = [
        make_target(
            torch.rand(count, 4, generator=gen).tolist(), [10 * index + k for k in range(count)], image_id=index
        )
        for index, count in enumerate(counts)
    ]
    return images, targets


def dense_mixup(prob: float = 0.5) -> DeimBatchMixup:
    obj = DeimBatchMixup(params(mixup_prob=prob, aug_warmup_epochs=0, dense_stop_epoch=5))
    obj.on_epoch_start(0, 10)
    return obj


def test_mixup_ratio_golden():
    assert 0.45 + 0.1 * 0.232194 == pytest.approx(0.4732194, abs=1e-12) and mixup_ratio(0.232194) == 0.473219
    assert mixup_ratio(0.0) == 0.45 and mixup_ratio(0.9999999) == 0.55 and mixup_ratio(0.5) == 0.5
    gen = torch.Generator().manual_seed(0)
    for draw in torch.rand(200, generator=gen).tolist():
        ratio = mixup_ratio(draw)
        assert 0.45 <= ratio <= 0.55 and ratio == round(ratio, 6) and abs(ratio - (0.45 + 0.1 * draw)) <= 5e-7


def test_mixture_of_normalised_images_golden():
    """Normalising is affine and the two shares add up to 1: mixing after it equals mixing before it."""
    mean, std, ratio = 0.485, 0.229, 0.473219
    a, b = (200 / 255 - mean) / std, (101 / 255 - mean) / std
    assert (a, b) == pytest.approx((1.307047, -0.388304), abs=1e-6)
    raw = ratio * 200 / 255 + (1 - ratio) * 101 / 255
    assert raw == pytest.approx(0.579799, abs=1e-6)
    assert ratio * a + (1 - ratio) * b == pytest.approx(0.413968, abs=1e-6)
    assert (raw - mean) / std == pytest.approx(0.413968, abs=1e-6)
    # The same in float32 on whole images, through the normalisation of the pipeline.
    cfg = DataConfig()
    mean_t, std_t = (torch.tensor(v).view(1, 3, 1, 1) for v in (cfg.mean, cfg.std))
    pixels = torch.randint(0, 256, (4, 3, 16, 16), generator=torch.Generator().manual_seed(0)).float() / 255
    mixed, _ = mixup((pixels - mean_t) / std_t, [make_target()] * 4, ratio)
    expected = ((ratio * pixels + (1 - ratio) * pixels.roll(1, 0)) - mean_t) / std_t
    assert (mixed - expected).abs().max() <= 1e-6 and mixed.dtype == torch.float32
    red = torch.tensor([[[[200.0]]], [[[101.0]]]]).expand(2, 3, 1, 1) / 255
    mixed, _ = mixup((red - mean_t) / std_t, [make_target()] * 2, ratio)
    assert mixed[0, 0].item() == pytest.approx(0.413968, abs=1e-6)


def test_mixed_batch_of_four_golden():
    images, targets = batch_of([3, 0, 5, 2])
    mixed, merged = mixup(images, targets, 0.473219)
    assert [len(t["boxes"]) for t in merged] == [5, 3, 5, 7] == [len(t["labels"]) for t in merged]
    assert sum(len(t["boxes"]) for t in merged) == 20 == 2 * sum(len(t["boxes"]) for t in targets)
    for index, partner in enumerate((3, 0, 1, 2)):
        expected = 0.473219 * images[index] + (1 - 0.473219) * images[partner]
        assert (mixed[index] - expected).abs().max() <= 1e-6
        assert torch.equal(merged[index]["boxes"], torch.cat((targets[index]["boxes"], targets[partner]["boxes"])))
        assert torch.equal(merged[index]["labels"], torch.cat((targets[index]["labels"], targets[partner]["labels"])))
        others = {key: value for key, value in merged[index].items() if key not in ("boxes", "labels")}
        assert others == {key: value for key, value in targets[index].items() if key not in ("boxes", "labels")}
    assert merged[0]["labels"].tolist() == [0, 1, 2, 30, 31]  # its own three, then the two of the last image
    assert mixed.shape == images.shape and mixed.dtype == images.dtype and mixed is not images
    assert [len(t["boxes"]) for t in targets] == [3, 0, 5, 2]  # the incoming targets are not changed
    # Every image is mixed with the incoming neighbour, not with an already mixed one.
    plain = 0.473219 * images + (1.0 - 0.473219) * images.roll(1, dims=0)
    assert (mixed - plain).abs().max() <= 1e-6


def test_mixup_draws_one_number_and_a_second_for_a_mixed_batch():
    obj = dense_mixup()
    images, targets = batch_of([3, 0, 5, 2])
    mixed_batches = 0
    for seed in range(40):
        torch.manual_seed(seed)
        first, second, third = (float(torch.rand(())) for _ in range(3))
        torch.manual_seed(seed)
        out_images, out_targets = obj(images, targets)
        if first >= 0.5:  # unchanged: the same objects, one number drawn
            assert out_images is images and out_targets is targets and float(torch.rand(())) == second
        else:
            mixed_batches += 1
            expected_images, expected_targets = mixup(images, targets, mixup_ratio(second))
            assert torch.equal(out_images, expected_images) and float(torch.rand(())) == third
            assert [len(t["boxes"]) for t in out_targets] == [5, 3, 5, 7]
            assert all(torch.equal(a["boxes"], b["boxes"]) for a, b in zip(out_targets, expected_targets))
    assert 10 <= mixed_batches <= 30


def test_mixup_that_is_off_draws_nothing():
    images, targets = batch_of([3, 0, 5, 2])
    single = batch_of([2])
    keys = params(aug_warmup_epochs=2, dense_stop_epoch=8, final_epochs=2, mixup_prob=1.0)
    obj = DeimBatchMixup(keys)
    torch.manual_seed(0)
    state = torch.get_rng_state()
    assert obj(images, targets) == (images, targets)  # before the first epoch
    for epoch in range(12):
        obj.on_epoch_start(epoch, 12)
        out_images, out_targets = obj(images, targets)
        if 2 <= epoch < 8:
            assert out_images is not images and [len(t["boxes"]) for t in out_targets] == [5, 3, 5, 7]
            assert not torch.equal(torch.get_rng_state(), state)
            torch.set_rng_state(state)
            one_image, one_target = obj(*single)  # a batch of one has no partner
            assert one_image is single[0] and one_target is single[1]
        else:
            assert out_images is images and out_targets is targets
        assert torch.equal(torch.get_rng_state(), state)
    never = dense_mixup(0.0)
    assert never(images, targets) == (images, targets) and torch.equal(torch.get_rng_state(), state)
    always = dense_mixup(1.0)
    assert all(always(images, targets)[0] is not images for _ in range(5))


def test_mixup_of_images_without_objects():
    images, targets = batch_of([0, 0, 0])
    _, merged = mixup(images, targets, 0.5)
    assert all(t["boxes"].shape == (0, 4) and t["labels"].shape == (0,) for t in merged)
    assert all(t["boxes"].dtype == torch.float32 and t["labels"].dtype == torch.int64 for t in merged)
    pair_images, pair = mixup(*batch_of([1, 2]), 0.45)
    assert [len(t["boxes"]) for t in pair] == [3, 3] and pair_images.shape[0] == 2

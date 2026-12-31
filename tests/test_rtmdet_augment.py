"""RTMDet training augmentation."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from helpers import (
    LAYOUT,
    NUM_LABELS,
    assert_boxes_match_pixels,
    assert_valid_output,
    make_target,
    painted,
    painted_sample,
    solid,
    to_pixels,
)
from libretensor.config import DataConfig
from libretensor.data.coco import CocoDetection
from libretensor.data.collate import collate
from libretensor.data.transforms import FILL_VALUE
from libretensor.models.rtmdet import augment
from libretensor.models.rtmdet.augment import (
    AUG_DEFAULTS,
    RtmdetTrainTransform,
    Sample,
    SampleCache,
    validate_options,
)

SIZE = (128, 160)
RAW = dict(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))  # keeps pixel values readable
PLAIN = {"mosaic": False, "mixup": False, "color_jitter": False, "flip_prob": 0.0}  # letterbox only
NO_COLOUR = {"mixup": False, "color_jitter": False}  # mosaic + flip: pixel values stay recognisable


def _check(image: torch.Tensor, target: dict, size=SIZE) -> None:
    assert_valid_output(image, target, size)
    assert target["scale"] == 1.0 and target["pad"] == (0.0, 0.0)


def _transform(size=SIZE, **cfg):
    return RtmdetTrainTransform(DataConfig(input_size=size, **RAW), cfg)


def _corners(image: torch.Tensor) -> list[int]:
    """Grey values of the four canvas corners: top-left, top-right, bottom-left, bottom-right."""
    pixels = to_pixels(image)[..., 0]
    return [int(pixels[y, x]) for y in (0, -1) for x in (0, -1)]


def test_current_image_is_top_left_and_partners_are_drawn_independently():
    transform = _transform(**NO_COLOUR, flip_prob=0.0, mosaic_scale=[2.0, 2.0], mosaic_cache_len=4)
    torch.manual_seed(0)
    partners = []
    for step in range(1203):
        image, _ = transform(solid(step % 4, SIZE), make_target([], [], SIZE))
        current, *others = _corners(image)
        assert current == step % 4
        if step >= 3:  # the cache holds the values 0..3 once each
            partners.append(others)
    partners = np.array(partners)
    for column in partners.T:
        assert (np.abs(np.bincount(column, minlength=4) - 300) < 75).all()  # standard deviation 15
    for a, b in ((0, 1), (0, 2), (1, 2)):  # independent draws agree in one of four cases
        assert abs((partners[:, a] == partners[:, b]).mean() - 0.25) < 0.06  # standard deviation 0.0125


def test_mixup_rounds_halves_up_and_concatenates():
    a = Sample(np.array([[[0, 1, 255]]], dtype=np.uint8), torch.tensor([[0.0, 0, 1, 1]]), torch.tensor([3]))
    b = Sample(np.array([[[1, 1, 254]]], dtype=np.uint8), torch.tensor([[0.0, 0, 2, 2]]), torch.tensor([5]))
    out = augment.mixup(a, b)
    assert out.image.dtype == np.uint8 and out.image.tolist() == [[[1, 1, 255]]]
    assert out.labels.tolist() == [3, 5] and out.boxes.tolist() == [[0, 0, 1, 1], [0, 0, 2, 2]]


def test_cached_mixup_blends_two_mosaics():
    transform = _transform(color_jitter=False, flip_prob=0.0)
    for seed in range(20):
        transform.bind(None)  # empty caches
        torch.manual_seed(seed)
        transform(*painted(seed % 4))
        image, target = transform(*painted((seed + 1) % 4))
        _check(image, target)
        # Two unmixed mosaics are cached; the second output is their average, own boxes first.
        partner, own = transform.mixup_cache.items
        for canvas in (partner, own):
            assert_boxes_match_pixels(canvas.image, canvas.boxes, canvas.labels, tight=False)
        expected = np.floor(0.5 * own.image + 0.5 * partner.image + 0.5)
        assert np.array_equal(to_pixels(image), expected)
        assert torch.equal(target["boxes"], torch.cat((own.boxes, partner.boxes)))
        assert target["labels"].tolist() == own.labels.tolist() + partner.labels.tolist()


def test_mixup_probability():
    transform = _transform(color_jitter=False, flip_prob=0.0, mixup_prob=0.25, mosaic_scale=[1.0, 1.0])
    torch.manual_seed(0)
    transform(*painted(0))
    mixed = 0
    for _ in range(400):
        image, _ = transform(*painted(0))
        mixed += not np.array_equal(to_pixels(image), transform.mixup_cache.items[-1].image)
    assert 70 <= mixed <= 130  # expected 100, standard deviation 8.7

    never = _transform(color_jitter=False, flip_prob=0.0, mixup_prob=0.0)
    for _ in range(5):
        image, _ = never(*painted(0))
        assert np.array_equal(to_pixels(image), never.mixup_cache.items[-1].image)


def _numbered(k: int) -> Sample:
    return Sample(np.zeros((1, 1, 3), dtype=np.uint8), torch.zeros(0, 4), torch.tensor([k]))


def _numbers(cache: SampleCache) -> list[int]:
    return [int(s.labels[0]) for s in cache.items]


def test_cache_fifo_evicts_the_oldest():
    cache = SampleCache(3, "fifo")
    contents = []
    for k in range(5):
        cache.append(_numbered(k))
        contents.append(_numbers(cache))
    assert contents == [[0], [0, 1], [0, 1, 2], [1, 2, 3], [2, 3, 4]]


def test_cache_random_evicts_any_but_the_newest():
    evicted = set()
    for seed in range(60):
        torch.manual_seed(seed)
        cache = SampleCache(3, "random")
        for k in range(4):
            cache.append(_numbered(k))
        assert len(cache) == 3 and _numbers(cache)[-1] == 3
        evicted |= {0, 1, 2, 3} - set(_numbers(cache))
    assert evicted == {0, 1, 2}


@pytest.mark.parametrize("pop", ["fifo", "random"])
def test_cache_of_length_one_holds_the_newest(pop):
    cache = SampleCache(1, pop)
    for k in range(4):
        cache.append(_numbered(k))
        assert _numbers(cache) == [k] and int(cache.draw().labels[0]) == k


def test_cache_draw_is_uniform_with_replacement():
    cache = SampleCache(4, "fifo")
    for k in range(4):
        cache.append(_numbered(k))
    torch.manual_seed(0)
    counts = np.bincount([int(cache.draw().labels[0]) for _ in range(2000)], minlength=4)
    assert len(cache) == 4 and (np.abs(counts - 500) < 100).all()


@pytest.mark.parametrize("pop", ["fifo", "random"])
def test_pipeline_fills_caches(pop):
    transform = _transform(mosaic_cache_len=3, mixup_cache_len=2, cache_pop=pop)
    originals = [painted(i) for i in range(len(LAYOUT))]
    torch.manual_seed(0)
    for step in range(12):
        image, target = originals[step % len(LAYOUT)]
        cached = transform.mosaic_cache.items + transform.mixup_cache.items
        before = [(s, s.image.copy(), s.boxes.clone()) for s in cached]
        _check(*transform(image, target))
        assert len(transform.mosaic_cache) == min(step + 1, 3) and len(transform.mixup_cache) == min(step + 1, 2)
        assert transform.mosaic_cache.items[-1].image is image  # raw sample, in original pixels
        assert torch.equal(transform.mosaic_cache.items[-1].boxes, target["boxes"])
        for sample, old_image, old_boxes in before:  # entries are never modified
            assert np.array_equal(sample.image, old_image) and torch.equal(sample.boxes, old_boxes)
    for (image, target), (clean_image, clean_target) in zip(originals, map(painted, range(len(LAYOUT)))):
        assert np.array_equal(image, clean_image) and torch.equal(target["boxes"], clean_target["boxes"])


def _ages(transform, steps: int, read) -> np.ndarray:
    """Feed solid images whose value encodes the step; return how many steps old the images found by ``read`` are."""
    ages = []
    for step in range(steps):
        value = 2 * (step % 120)
        image, _ = transform(solid(value, SIZE), make_target([], [], SIZE))
        if step >= 40:  # the cache is full and settled
            ages += [(value - v) // 2 % 120 for v in read(value, _corners(image))]
    return np.array(ages)


def _check_ages(ages: np.ndarray, pop: str, youngest: int) -> None:
    """Cache of 4. FIFO: the four newest entries, uniformly.

    Random popping never removes the newest entry and each older one with
    probability 1/4 per step, so an entry is still there after a further steps
    with probability 0.75^a and is drawn with probability 0.75^a / 4.
    """
    ages = ages - youngest
    assert ages.min() == 0
    expected = [0.25] * 4 if pop == "fifo" else [0.25 * 0.75**a for a in range(4)]
    shares = [(ages == a).mean() for a in range(4)]
    assert shares == pytest.approx(expected, abs=0.07)
    assert (ages > 3).mean() == pytest.approx(0.0 if pop == "fifo" else 0.75**4, abs=0.0 if pop == "fifo" else 0.08)


@pytest.mark.parametrize("pop", ["fifo", "random"])
def test_mosaic_partners_follow_cache_pop(pop):
    transform = _transform(**NO_COLOUR, flip_prob=0.0, mosaic_scale=[2.0, 2.0], mosaic_cache_len=4, cache_pop=pop)
    torch.manual_seed(0)
    # the current image is already in the cache when the partners are drawn: age 0 occurs
    _check_ages(_ages(transform, 640, lambda value, corners: corners[1:]), pop, youngest=0)


@pytest.mark.parametrize("pop", ["fifo", "random"])
def test_mixup_partner_is_a_uniform_draw_and_follows_cache_pop(pop):
    # A mosaic cache of one entry and gain 2 make every mosaic a solid canvas of the current value.
    transform = _transform(color_jitter=False, flip_prob=0.0, mosaic_scale=[2.0, 2.0], mosaic_cache_len=1,
                           mixup_cache_len=4, cache_pop=pop)
    torch.manual_seed(0)
    # output = (value + partner) / 2; the current canvas is cached only after the draw: age 1 is the youngest
    _check_ages(_ages(transform, 1040, lambda value, corners: [2 * corners[0] - value]), pop, youngest=1)


def test_cold_start_uses_only_the_current_sample():
    for seed in range(20):
        transform = _transform(color_jitter=False, flip_prob=0.0)
        torch.manual_seed(seed)
        image, target = transform(*painted(0))
        assert set(target["labels"].tolist()) <= {0, 1, 2, 3}  # four copies of image 0 ...
        assert_boxes_match_pixels(to_pixels(image), target["boxes"], target["labels"], tight=False)  # ... not mixed


def test_letterbox_phase_is_exact_and_flip_mirrors():
    size = (100, 150)
    image, target = _transform(size, **PLAIN)(*painted(0))  # 200 x 300 -> exactly half
    _check(image, target, size)
    assert torch.equal(target["boxes"], painted(0)[1]["boxes"] / 2)
    assert_boxes_match_pixels(to_pixels(image), target["boxes"], target["labels"])
    mirrored, mirrored_target = _transform(size, **{**PLAIN, "flip_prob": 1.0})(*painted(0))
    assert torch.equal(mirrored, image.flip(-1))
    x1, y1, x2, y2 = target["boxes"].unbind(1)
    assert torch.equal(mirrored_target["boxes"], torch.stack((150 - x2, y1, 150 - x1, y2), dim=1))
    assert torch.equal(mirrored_target["labels"], target["labels"])


def test_letterbox_drops_boxes_below_one_pixel():
    image = np.zeros((640, 640, 3), dtype=np.uint8)
    boxes = [(0, 0, 5, 100), (0, 0, 10, 10), (100, 100, 300, 300)]
    _, target = _transform((64, 64), **PLAIN)(image, make_target(boxes, [0, 1, 2], (640, 640)))
    assert target["labels"].tolist() == [1, 2]


def test_lsj_boxes_follow_pixels():
    seen, cropped, padded = set(), 0, 0
    for seed in range(80):
        torch.manual_seed(seed)
        out = augment.large_scale_jitter(painted_sample(seed % 4), SIZE, (0.1, 2.0))
        assert out.image.shape == (*SIZE, 3)
        assert_boxes_match_pixels(out.image, out.boxes, out.labels)
        seen |= set(out.labels.tolist())
        padded += (out.image[-1, -1] == FILL_VALUE).all()
        cropped += len(out.labels) < len(LAYOUT[seed % 4][1])
    assert seen == set(range(NUM_LABELS)) and padded > 10 and cropped > 10


def test_lsj_exact(monkeypatch):
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[60:80, 70:90] = 200
    sample = Sample(image, torch.tensor([[70.0, 60, 90, 80], [0, 0, 40, 40], [30, 30, 60, 60]]), torch.tensor([0, 1, 2]))
    monkeypatch.setattr(augment, "uniform", lambda low, high: high)
    monkeypatch.setattr(augment, "randint", lambda count: count - 1)  # largest crop offset
    out = augment.large_scale_jitter(sample, (100, 100), (0.1, 2.0))  # 200 x 200, crop offset (100, 100)
    # box 1 is cut off; of box 2, (60..120)^2 in the resized image, only 1/9 is visible
    assert out.labels.tolist() == [0] and out.boxes.tolist() == [[40, 20, 80, 60]]
    assert (out.image[24:56, 44:76] == 200).all() and (out.image[:16] == 0).all()
    out = augment.large_scale_jitter(sample, (100, 100), (0.1, 0.5))  # 50 x 50 at the top-left corner
    assert out.boxes.tolist() == [[35, 30, 45, 40], [0, 0, 20, 20], [15, 15, 30, 30]]
    assert (out.image[50:] == FILL_VALUE).all() and (out.image[:, 50:] == FILL_VALUE).all()
    assert (out.image[:50, :50] != FILL_VALUE).any(axis=-1).all()


def _final(size, **cfg):
    transform = _transform(size, **cfg, final_epochs=1)
    transform.on_epoch_start(1, 2)
    return transform


def test_lsj_factor_is_relative_to_the_letterbox_fit():
    transform = _final((100, 100), lsj_scale=[0.5, 0.5], flip_prob=0.0)
    # 40 x 200 fits at 0.5 -> factor 0.25 -> 10 x 50; 20 x 50 fits at 2 -> factor 1 -> 20 x 50
    for size, factor, (height, width) in (((40, 200), 0.25, (10, 50)), ((20, 50), 1.0, (20, 50))):
        image, target = transform(solid(0, size), make_target([(8, 4, 40, 20)], [0], size))
        inside = (to_pixels(image) == 0).all(axis=-1)
        assert inside[:height, :width].all() and inside.sum() == height * width
        assert target["boxes"].tolist() == [[8 * factor, 4 * factor, 40 * factor, 20 * factor]]


def test_final_phase_flips():
    size = (200, 300)  # image 0 has exactly this size: factor 1, nothing cropped
    original, target = painted(0)
    image, flipped = _final(size, lsj_scale=[1.0, 1.0], flip_prob=1.0)(original, target)
    assert np.array_equal(to_pixels(image), original[:, ::-1])
    assert flipped["boxes"].tolist() == [[300 - x2, y1, 300 - x1, y2] for x1, y1, x2, y2 in LAYOUT[0][1]]

    half = _final(size, lsj_scale=[1.0, 1.0])
    torch.manual_seed(0)
    flips = sum(np.array_equal(to_pixels(half(original, target)[0]), original[:, ::-1]) for _ in range(200))
    assert 70 <= flips <= 130  # expected 100, standard deviation 7


@pytest.mark.parametrize("epoch", [0, 9])
def test_pipeline_boxes_follow_pixels(epoch):
    """Whole pipeline including the random flip; epoch 9 is in the final phase."""
    transform = _transform(**NO_COLOUR, final_epochs=5)
    transform.on_epoch_start(epoch, 10)
    for seed in range(60):
        torch.manual_seed(seed)
        image, target = transform(*painted(seed % len(LAYOUT)))
        _check(image, target)
        assert target["image_id"] == seed % len(LAYOUT)
        assert_boxes_match_pixels(to_pixels(image), target["boxes"], target["labels"], tight=epoch == 9)


def test_color_jitter_rounds_halves_up(monkeypatch):
    monkeypatch.setattr(augment, "color_jitter", lambda image: np.full(image.shape, 100.5, dtype=np.float32))
    image, _ = _transform(**{**PLAIN, "color_jitter": True})(solid(0, SIZE), make_target())
    assert (to_pixels(image) == 101).all()


def test_color_jitter_without_mosaic():
    transform = _transform(**{**PLAIN, "color_jitter": True})
    torch.manual_seed(0)
    values = set()
    for _ in range(50):
        image, _ = transform(solid(100, SIZE), make_target([], [], SIZE))
        value, = np.unique(to_pixels(image))  # on a uniform grey image only the brightness factor shows
        assert 70 <= value <= 130
        values.add(int(value))
    assert len(values) > 10


def test_phase_switch(monkeypatch):
    transform = _transform(final_epochs=2)
    calls = []
    for name in ("mosaic", "mixup", "color_jitter", "large_scale_jitter"):
        original = getattr(augment, name)
        monkeypatch.setattr(augment, name, lambda *a, _f=original, _n=name: (calls.append(_n), _f(*a))[1])
    strong, final = ["mosaic", "mixup", "color_jitter"], ["large_scale_jitter"]
    transform(*painted(0))  # fills the mixup cache
    for epoch, expected in enumerate([strong] * 4 + [final] * 2):
        calls.clear()
        transform.on_epoch_start(epoch, 6)
        transform(*painted(1))
        assert calls == expected, epoch
        lengths = (len(transform.mosaic_cache), len(transform.mixup_cache))
        assert lengths == ((epoch + 2,) * 2 if epoch < 4 else (0, 0))  # kept between epochs, cleared by the final phase

    never = _transform(final_epochs=0)
    never.on_epoch_start(5, 6)
    assert never.strong


def test_warns_once_when_the_final_phase_covers_the_whole_run():
    transform = _transform(final_epochs=3)
    with pytest.warns(UserWarning, match="final_epochs = 3 covers all 3 epochs: mosaic and mixup will never run") as caught:
        for epoch in range(3):
            transform.on_epoch_start(epoch, 3)
            assert not transform.strong
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for epoch in range(4):  # one epoch of the strong phase
            _transform(final_epochs=3).on_epoch_start(epoch, 4)
        _transform(**PLAIN, final_epochs=3).on_epoch_start(0, 3)  # nothing is lost


@pytest.mark.parametrize("epoch", [0, 1])
@pytest.mark.parametrize("cfg", [{}, {"mixup": False}, {"mosaic": False, "mixup": False}])
def test_empty_targets(cfg, epoch):
    transform = _transform((64, 96), **cfg, final_epochs=1)
    transform.on_epoch_start(epoch, 2)
    for _ in range(3):
        image, target = transform(np.full((50, 70, 3), 200, dtype=np.uint8), make_target([], [], (50, 70)))
        _check(image, target, (64, 96))
        assert target["boxes"].shape == (0, 4) and target["labels"].shape == (0,)


@pytest.mark.parametrize("epoch", [0, 1])
def test_determinism(epoch):
    outputs = []
    for seed in (3, 3, 4):
        transform = _transform(final_epochs=1, cache_pop="random", mosaic_cache_len=2, mixup_cache_len=2)
        transform.on_epoch_start(epoch, 2)
        torch.manual_seed(seed)
        outputs.append([transform(*painted(i)) for i in range(4)])
    for (image, target), (same_image, same_target), (other_image, _) in zip(*outputs):
        assert torch.equal(image, same_image) and torch.equal(target["boxes"], same_target["boxes"])
        assert not torch.equal(image, other_image)


def test_defaults():
    transform = _transform(depth_factor=0.33)  # other keys are ignored
    assert transform.mosaic and transform.mixup and transform.color_jitter
    assert transform.mosaic_scale == (0.5, 2.0) and transform.lsj_scale == (0.1, 2.0)
    assert transform.mixup_prob == 1.0 and transform.final_epochs == 20 and transform._flip.p == 0.5
    for cache in (transform.mosaic_cache, transform.mixup_cache):
        assert cache.max_len == 10 and cache.pop == "fifo"
    assert set(AUG_DEFAULTS) == {"final_epochs", "mosaic", "mosaic_scale", "mosaic_cache_len", "mixup", "mixup_prob",
                        "mixup_cache_len", "cache_pop", "color_jitter", "flip_prob", "lsj_scale"}


INVALID = [
    {"mosaic": 1}, {"mixup": "false"}, {"color_jitter": 0},
    {"mosaic_scale": [2.0, 0.5]}, {"mosaic_scale": [0.0, 1.0]}, {"mosaic_scale": 1.0}, {"lsj_scale": [0.1]},
    {"lsj_scale": ["0.1", "2"]}, {"mosaic_cache_len": 0}, {"mosaic_cache_len": 2.0}, {"mixup_cache_len": 0},
    {"mixup_cache_len": True}, {"cache_pop": "lifo"}, {"cache_pop": 1}, {"mixup_prob": 1.1}, {"mixup_prob": "1"},
    {"flip_prob": -0.1}, {"flip_prob": True}, {"final_epochs": -1}, {"final_epochs": 1.5},
]


@pytest.mark.parametrize("cfg", INVALID, ids=str)
def test_invalid_options(cfg):
    for check in (validate_options, lambda c: _transform(**c)):
        with pytest.raises(ValueError, match=f"^{next(iter(cfg))} must be"):
            check(cfg)


def test_mixup_needs_mosaic():
    for cfg in ({"mosaic": False}, {"mosaic": False, "mixup": True}):  # mixup is on by default
        with pytest.raises(ValueError, match="mixup must be false when mosaic is false"):
            validate_options(cfg)
    validate_options({"mosaic": False, "mixup": False})


@pytest.mark.parametrize("workers", [0, 2])
def test_through_dataset_and_loader(coco_dirs, workers):
    size = (64, 96)
    # The final phase shrinks every image into the top-left corner; a mosaic always covers part of the centre.
    transform = _transform(size, color_jitter=False, flip_prob=0.0, mosaic_scale=[2.0, 2.0], lsj_scale=[0.1, 0.1],
                           final_epochs=1)
    dataset = CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"], transform=transform)
    torch.manual_seed(0)
    loader = DataLoader(dataset, batch_size=3, num_workers=workers, collate_fn=collate)
    for epoch in range(2):
        transform.on_epoch_start(epoch, 2)
        ids = []
        for images, targets in loader:
            assert images.shape == (3, 3, *size)
            for image, target in zip(images, targets):
                _check(image, target, size)
                ids.append(target["image_id"])
                quarter = to_pixels(image)[size[0] // 2 :, size[1] // 2 :]
                assert (quarter == FILL_VALUE).all() == (epoch == 1)  # workers have seen the switch
        assert ids == dataset.image_ids
        # worker processes fill their own copies of the caches
        assert len(transform.mosaic_cache) == (len(dataset) if epoch == 0 and workers == 0 else 0)

"""Dataset, subsets, transforms and collation."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from libretensor.config import DataConfig
from libretensor.data import transforms as T
from libretensor.data.coco import ClassMap, CocoDetection, load_subset, make_subset, write_subset
from libretensor.data.collate import collate, ensure_open_file_headroom, targets_to_device


def test_class_map_non_contiguous_ids():
    cm = ClassMap.from_categories([{"id": 20, "name": "c"}, {"id": 3, "name": "a"}, {"id": 7, "name": "b"}])
    assert cm.ids == (3, 7, 20) and cm.names == ("a", "b", "c") and cm.num_classes == 3
    assert [cm.to_category_id(i) for i in range(3)] == [3, 7, 20]
    assert ClassMap.from_dict(cm.to_dict()) == cm
    assert cm.to_dict() == {"ids": [3, 7, 20], "names": ["a", "b", "c"]}
    with pytest.raises(ValueError):
        ClassMap((7, 3), ("a", "b"))


def test_dataset_targets(coco_dirs):
    ds = CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"])
    assert len(ds) == 6
    assert ds.image_ids == [100, 103, 106, 109, 112, 115]
    assert ds.class_map.ids == (3, 7, 20)

    image, target = ds.load_raw(0)  # 64 x 96, one normal box + crowd + 2 invalid + 1 clipped
    assert image.dtype == np.uint8 and image.shape == (64, 96, 3)
    assert target["image_id"] == 100 and target["orig_size"] == (64, 96)
    assert target["scale"] == 1.0 and target["pad"] == (0.0, 0.0)
    assert target["boxes"].dtype == torch.float32 and target["labels"].dtype == torch.int64
    assert target["boxes"].tolist() == [[4.0, 6.0, 24.0, 22.0], [85.5, 55.75, 96.0, 64.0]]
    assert target["labels"].tolist() == [0, 2]  # category 3 -> 0, category 20 -> 2

    image, target = ds.load_raw(2)  # image without annotations is kept
    assert target["boxes"].shape == (0, 4) and target["labels"].shape == (0,)
    assert target["image_id"] == 106

    _, target = ds.load_raw(5)  # three boxes, categories 3, 7, 20
    assert target["labels"].tolist() == [0, 1, 2]
    # the image really shows the green box where the annotation says
    image, target = ds.load_raw(1)
    x1, y1, x2, y2 = (int(v) for v in target["boxes"][-1])  # drawn last, so not overdrawn
    assert target["labels"].tolist() == [0, 1]
    assert (image[y1:y2, x1:x2] == np.array([30, 200, 30])).all()


def test_images_are_loaded_as_rgb(tmp_path):
    Image.new("RGB", (20, 10), (255, 0, 0)).save(tmp_path / "red.png")
    ann = tmp_path / "instances.json"
    ann.write_text(json.dumps({"images": [{"id": 1, "file_name": "red.png", "height": 10, "width": 20}],
                               "annotations": [], "categories": [{"id": 1, "name": "x"}]}))
    cfg = DataConfig(input_size=(10, 20), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    ds = CocoDetection(ann, tmp_path, transform=T.default_eval_transform(cfg))
    assert (ds.load_raw(0)[0] == np.array([255, 0, 0])).all()
    assert ds[0][0].mean(dim=(1, 2)).tolist() == [1.0, 0.0, 0.0]  # channel 0 is red


def test_missing_iscrowd_means_not_crowd(coco_dirs):
    before = [CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"]).load_raw(i)[1] for i in range(1, 6)]
    data = json.loads(coco_dirs["train_ann"].read_text())
    for ann in data["annotations"]:
        if not ann["iscrowd"]:
            del ann["iscrowd"]
    coco_dirs["train_ann"].write_text(json.dumps(data))
    after = [CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"]).load_raw(i)[1] for i in range(1, 6)]
    assert all(torch.equal(a["boxes"], b["boxes"]) for a, b in zip(before, after, strict=True))
    assert sum(len(b["boxes"]) for b in after) > 0


def test_dataset_rejects_unknown_category(coco_dirs):
    with pytest.raises(KeyError):
        CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"], ClassMap((3, 7), ("a", "b")))


def test_dataset_getitem_and_loader_with_workers(coco_dirs):
    cfg = DataConfig(input_size=(64, 80))
    ds = CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"], transform=T.default_train_transform(cfg))
    image, target = ds[0]
    assert image.shape == (3, 64, 80) and image.dtype == torch.float32
    assert target["boxes"].shape == (2, 4)
    loader = DataLoader(ds, batch_size=3, num_workers=2, collate_fn=collate)
    batches = list(loader)
    assert [b[0].shape for b in batches] == [(3, 3, 64, 80)] * 2
    assert [t["image_id"] for _, ts in batches for t in ts] == ds.image_ids


def test_subset_is_deterministic(coco_dirs):
    a = make_subset(coco_dirs["train_ann"], 4, seed=1)
    b = make_subset(coco_dirs["train_ann"], 4, seed=1)
    c = make_subset(coco_dirs["train_ann"], 4, seed=2)
    assert a == b and a["image_ids"] != c["image_ids"]
    assert a["source"] == "instances_train.json" and a["seed"] == 1 and a["count"] == 4
    assert len(set(a["image_ids"])) == 4 and set(a["image_ids"]) <= {100, 103, 106, 109, 112, 115}
    # a smaller subset with the same seed is a prefix
    assert make_subset(coco_dirs["train_ann"], 2, seed=1)["image_ids"] == a["image_ids"][:2]
    with pytest.raises(ValueError):
        make_subset(coco_dirs["train_ann"], 7, seed=1)

    path = coco_dirs["root"] / "subsets" / "train4.json"
    write_subset(a, path)
    assert load_subset(path) == a
    ds = CocoDetection(coco_dirs["train_ann"], coco_dirs["train_images"], subset_file=path)
    assert ds.image_ids == a["image_ids"]
    assert ds.load_raw(0)[1]["image_id"] == a["image_ids"][0]
    # a train subset must not be applied to the validation annotations
    with pytest.raises(ValueError):
        CocoDetection(coco_dirs["val_ann"], coco_dirs["val_images"], subset_file=path)


@pytest.mark.parametrize("size", [(480, 640), (640, 480), (100, 100), (37, 301), (1000, 333), (640, 640), (1, 50)])
@pytest.mark.parametrize("input_size", [(640, 640), (320, 416)])
def test_letterbox_round_trip(size, input_size):
    h, w = size
    r, new_h, new_w = T.letterbox_params(size, input_size)
    assert r == min(input_size[0] / h, input_size[1] / w)
    assert new_h <= input_size[0] and new_w <= input_size[1]
    assert new_h == input_size[0] or new_w == input_size[1]
    assert abs(new_h - h * r) <= 0.5 and abs(new_w - w * r) <= 0.5

    image = np.zeros((h, w, 3), dtype=np.uint8)
    boxes = torch.tensor([[0.0, 0.0, w, h], [w * 0.25, h * 0.5, w * 0.75, h * 1.0], [0.0, 0.0, 1.0, 1.0]])
    target = {"boxes": boxes, "labels": torch.zeros(3, dtype=torch.int64), "scale": 1.0, "pad": (0.0, 0.0)}
    out, new_target = T.Letterbox(input_size)(image, target)

    assert out.shape == (*input_size, 3) and out.dtype == np.uint8
    assert (out[:new_h, :new_w] == 0).all()
    assert (out[new_h:] == 114).all() and (out[:, new_w:] == 114).all()
    assert new_target["scale"] == r and new_target["pad"] == (0.0, 0.0)
    assert target["scale"] == 1.0 and torch.equal(target["boxes"], boxes)  # input untouched
    assert torch.allclose(new_target["boxes"], boxes * r)
    assert new_target["boxes"].max() <= max(input_size) + 1e-3

    back = T.to_original_frame(new_target["boxes"], new_target["scale"], new_target["pad"], size)
    assert torch.allclose(back, boxes, atol=1e-3)


def test_inverse_mapping_clips_and_uses_pad():
    boxes = torch.tensor([[10.0, 20.0, 700.0, 500.0], [12.0, 24.0, 16.0, 28.0]])
    back = T.to_original_frame(boxes, 2.0, (10.0, 20.0), (100, 200))
    assert back.tolist() == [[0.0, 0.0, 200.0, 100.0], [1.0, 2.0, 3.0, 4.0]]


def test_detections_to_original_frame_drops_padding_and_sub_pixel_boxes():
    # 100 x 200 image in a 64 x 64 input: scale 0.32, content ends at y = 32
    target = {"scale": 0.32, "pad": (0.0, 0.0), "orig_size": (100, 200)}
    detections = {
        "boxes": torch.tensor([
            [5.0, 40.0, 30.0, 60.0],  # completely in the padding
            [16.0, 8.0, 32.0, 16.0],
            [10.0, 10.0, 10.2, 20.0],  # 0.6 px wide in the original image
            [10.0, 31.9, 20.0, 50.0],  # 0.3 px high after clipping
            [3.2, 3.2, 3.52, 3.52],    # exactly 1 px: kept in spite of rounding
        ]),
        "scores": torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5]),
        "labels": torch.tensor([0, 1, 2, 0, 2]),
    }
    boxes, scores, labels = T.detections_to_original_frame(detections, target)
    assert boxes[0] == pytest.approx([50.0, 25.0, 100.0, 50.0]) and boxes[1] == pytest.approx([10.0, 10.0, 11.0, 11.0])
    assert scores == pytest.approx([0.8, 0.5]) and labels == [1, 2]
    none = {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.int64)}
    assert T.detections_to_original_frame(none, target) == ([], [], [])


def test_letterbox_keeps_image_content():
    image = np.zeros((40, 80, 3), dtype=np.uint8)
    image[:, 40:] = 200
    out, scale = T.letterbox_image(image, (64, 64))
    assert scale == 0.8
    assert (out[:32, :28] == 0).all() and (out[:32, 36:] == 200).all() and (out[32:] == 114).all()
    same, scale = T.letterbox_image(image, (40, 80))
    assert scale == 1.0 and (same == image).all()


def test_flip_boxes_and_pixels():
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    image[2:5, 1:7] = 255
    target = {"boxes": torch.tensor([[1.0, 2.0, 7.0, 5.0]]), "labels": torch.tensor([1])}
    flipped, new_target = T.RandomHorizontalFlip(p=1.0)(image, target)
    assert new_target["boxes"].tolist() == [[13.0, 2.0, 19.0, 5.0]]
    assert (flipped[2:5, 13:19] == 255).all() and flipped.sum() == image.sum()
    assert target["boxes"].tolist() == [[1.0, 2.0, 7.0, 5.0]]
    same, same_target = T.RandomHorizontalFlip(p=0.0)(image, target)
    assert same is image and same_target is target
    empty = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)}
    assert T.RandomHorizontalFlip(p=1.0)(image, empty)[1]["boxes"].shape == (0, 4)


def test_colour_jitter_keeps_shape_and_boxes():
    torch.manual_seed(0)
    image = np.random.default_rng(0).integers(0, 256, (12, 15, 3), dtype=np.uint8)
    target = {"boxes": torch.tensor([[1.0, 2.0, 7.0, 5.0]])}
    out, new_target = T.ColorJitter(0.4, 0.4, 0.4)(image, target)
    assert out.shape == image.shape and out.dtype == np.uint8 and (out != image).any()
    assert new_target is target
    unchanged, _ = T.ColorJitter(0.0, 0.0, 0.0)(image, target)
    assert np.abs(unchanged.astype(int) - image.astype(int)).max() <= 1


def test_to_tensor_normalises():
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    image[..., 0], image[..., 1], image[..., 2] = 255, 0, 51
    out, _ = T.ToTensor((0.5, 0.25, 0.2), (0.5, 0.25, 0.1))(image, {})
    assert out.shape == (3, 2, 3) and out.dtype == torch.float32
    assert torch.allclose(out[:, 0, 0], torch.tensor([1.0, -1.0, 0.0]), atol=1e-6)


def test_compose_forwards_hooks():
    calls = []

    class Hooked:
        def bind(self, dataset):
            calls.append(("bind", dataset))

        def on_epoch_start(self, epoch, total):
            calls.append(("epoch", epoch, total))

        def __call__(self, image, target):
            return image + 1, target

    pipeline = T.Compose([Hooked(), lambda image, target: (image * 2, target)])
    pipeline.bind("ds")
    pipeline.on_epoch_start(3, 10)
    assert calls == [("bind", "ds"), ("epoch", 3, 10)]
    assert pipeline(1, {})[0] == 4


def test_default_eval_transform_on_dataset(coco_dirs):
    cfg = DataConfig(input_size=(64, 64))
    ds = CocoDetection(coco_dirs["val_ann"], coco_dirs["val_images"], transform=T.default_eval_transform(cfg))
    image, target = ds[3]  # 50 x 120 image
    assert image.shape == (3, 64, 64)
    assert target["orig_size"] == (50, 120) and target["scale"] == pytest.approx(64 / 120)
    raw_boxes = ds.load_raw(3)[1]["boxes"]
    assert torch.allclose(target["boxes"], raw_boxes * (64 / 120))
    grey = (114 / 255 - torch.tensor(cfg.mean)) / torch.tensor(cfg.std)
    assert torch.allclose(image[:, -1, -1], grey, atol=1e-6)  # padded area


def test_collate():
    samples = [
        (torch.full((3, 4, 5), float(i)), {"boxes": torch.zeros(i, 4), "labels": torch.zeros(i, dtype=torch.int64), "image_id": i})
        for i in range(3)
    ]
    images, targets = collate(samples)
    assert images.shape == (3, 3, 4, 5) and images[2].eq(2).all()
    assert isinstance(targets, list) and [t["image_id"] for t in targets] == [0, 1, 2]
    assert [t["boxes"].shape[0] for t in targets] == [0, 1, 2]
    moved = targets_to_device(targets, torch.device("cpu"))
    assert moved[1]["boxes"].device.type == "cpu" and moved[1]["image_id"] == 1


def test_open_file_headroom_raises_the_soft_limit():
    resource = pytest.importorskip("resource")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 64:
        pytest.skip("hard limit too low to test")
    low = 32
    resource.setrlimit(resource.RLIMIT_NOFILE, (low, hard))
    try:
        ensure_open_file_headroom(minimum=48)
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (48, hard)
        ensure_open_file_headroom(minimum=40)  # never lowers
        assert resource.getrlimit(resource.RLIMIT_NOFILE) == (48, hard)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

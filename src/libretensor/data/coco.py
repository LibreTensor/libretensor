"""COCO detection dataset, class map and deterministic subset selection."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from libretensor.boxes import clip_boxes, valid_box_mask, xywh_to_xyxy

SUBSET_VERSION = 1


@dataclass(frozen=True)
class ClassMap:
    """Mapping between model class indices ``0..C-1`` and COCO category ids.

    ``ids[i]`` (ascending) and ``names[i]`` belong to model index ``i``.
    """

    ids: tuple[int, ...]
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.ids) != len(self.names):
            raise ValueError("ClassMap ids and names differ in length")
        if list(self.ids) != sorted(set(self.ids)):
            raise ValueError("ClassMap ids must be unique and ascending")

    @classmethod
    def from_categories(cls, categories: list[dict[str, Any]]) -> "ClassMap":
        """Build from the ``categories`` list of a COCO annotation file."""
        ordered = sorted(categories, key=lambda c: int(c["id"]))
        return cls(tuple(int(c["id"]) for c in ordered), tuple(str(c["name"]) for c in ordered))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ClassMap":
        return cls(tuple(int(i) for i in data["ids"]), tuple(str(n) for n in data["names"]))

    def to_dict(self) -> dict[str, list]:
        return {"ids": list(self.ids), "names": list(self.names)}

    @property
    def num_classes(self) -> int:
        return len(self.ids)

    def to_category_id(self, index: int) -> int:
        """Model index -> COCO category id."""
        return self.ids[index]


def make_subset(ann_file: str | Path, count: int, seed: int) -> dict[str, Any]:
    """Subset of an annotation file: the first ``count`` of its sorted image ids after a seeded shuffle."""
    with open(ann_file, encoding="utf-8") as fh:
        image_ids = sorted(int(img["id"]) for img in json.load(fh)["images"])
    if not 0 < count <= len(image_ids):
        raise ValueError(f"count must be in 1..{len(image_ids)}, got {count}")
    random.Random(seed).shuffle(image_ids)
    return {
        "version": SUBSET_VERSION,
        "source": Path(ann_file).name,
        "seed": int(seed),
        "count": int(count),
        "image_ids": image_ids[:count],
    }


def write_subset(subset: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(subset) + "\n", encoding="utf-8")


def load_subset(path: str | Path) -> dict[str, Any]:
    subset = json.loads(Path(path).read_text(encoding="utf-8"))
    if subset.get("version", SUBSET_VERSION) != SUBSET_VERSION:
        raise ValueError(f"unsupported subset version {subset.get('version')!r} in {path}")
    return subset


class CocoDetection(Dataset):
    """COCO instances dataset; ``dataset[i]`` is ``load_raw(i)`` passed through ``transform``.

    Crowd annotations are skipped. Boxes are clipped to the image and dropped
    when narrower or lower than 1 px; images without boxes are kept.

    ``class_map`` defaults to the categories of the annotation file. With
    ``subset_file`` only its image ids are used, in the order of the file;
    otherwise all images in ascending id order. A ``bind`` method of
    ``transform`` is called with this dataset (see
    :mod:`libretensor.data.transforms`).
    """

    def __init__(
        self,
        ann_file: str | Path,
        image_dir: str | Path,
        class_map: ClassMap | None = None,
        subset_file: str | Path | None = None,
        transform: Callable | None = None,
    ) -> None:
        with open(ann_file, encoding="utf-8") as fh:
            data = json.load(fh)
        self.ann_file = str(ann_file)
        self.image_dir = Path(image_dir)
        self.class_map = class_map or ClassMap.from_categories(data["categories"])
        self.transform = transform

        files = {int(img["id"]): str(img["file_name"]) for img in data["images"]}
        if subset_file is not None:
            subset = load_subset(subset_file)
            if subset["source"] != Path(ann_file).name:
                raise ValueError(
                    f"subset {subset_file} was made from {subset['source']!r}, not from {Path(ann_file).name!r}"
                )
            self.image_ids = [int(i) for i in subset["image_ids"]]
            missing = [i for i in self.image_ids if i not in files]
            if missing:
                raise ValueError(f"{len(missing)} subset image id(s) not present in {ann_file}")
        else:
            self.image_ids = sorted(files)

        index_of = {category_id: i for i, category_id in enumerate(self.class_map.ids)}
        per_image: dict[int, list[tuple[list[float], int]]] = {i: [] for i in self.image_ids}
        for ann in data.get("annotations", []):
            if ann["image_id"] not in per_image or ann.get("iscrowd", 0) or "bbox" not in ann:
                continue
            if ann["category_id"] not in index_of:
                raise KeyError(f"annotation {ann.get('id')} uses category {ann['category_id']} missing from the class map")
            per_image[ann["image_id"]].append((ann["bbox"], index_of[ann["category_id"]]))

        self._files = [files[i] for i in self.image_ids]
        # COCO xywh boxes and model labels per image
        self._boxes = [np.asarray([b for b, _ in per_image[i]], dtype=np.float32).reshape(-1, 4) for i in self.image_ids]
        self._labels = [np.asarray([c for _, c in per_image[i]], dtype=np.int64) for i in self.image_ids]

        if transform is not None and hasattr(transform, "bind"):
            transform.bind(self)

    def __len__(self) -> int:
        return len(self.image_ids)

    def load_raw(self, index: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Untransformed sample: an RGB ``uint8`` array ``[h, w, 3]`` and its target dict.

        The target has ``boxes`` (``float32 [N, 4]`` xyxy in image pixels),
        ``labels`` (``int64 [N]`` model indices), ``image_id``, ``orig_size =
        (h, w)``, ``scale = 1.0`` and ``pad = (0.0, 0.0)``.
        """
        with Image.open(self.image_dir / self._files[index]) as img:
            image = np.array(img.convert("RGB"))  # writable copy
        h, w = image.shape[:2]
        boxes = clip_boxes(xywh_to_xyxy(torch.from_numpy(self._boxes[index])), (h, w))
        keep = valid_box_mask(boxes)
        target = {
            "boxes": boxes[keep],
            "labels": torch.from_numpy(self._labels[index])[keep],
            "image_id": self.image_ids[index],
            "orig_size": (h, w),
            "scale": 1.0,
            "pad": (0.0, 0.0),
        }
        return image, target

    def __getitem__(self, index: int) -> tuple[Any, dict[str, Any]]:
        image, target = self.load_raw(index)
        if self.transform is not None:
            image, target = self.transform(image, target)
        return image, target

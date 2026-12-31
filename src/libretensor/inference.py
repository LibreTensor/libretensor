"""Inference on image files from a checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from libretensor.config import Config, config_from_dict
from libretensor.data.transforms import default_eval_transform, detections_to_original_frame
from libretensor.training.checkpoint import load_checkpoint

# Independent of the [eval] settings stored in the checkpoint, which are chosen for COCO evaluation.
DEFAULT_SCORE_THR = 0.25
DEFAULT_NMS_IOU = 0.45
DEFAULT_MAX_DET = 100


def checkpoint_config(checkpoint: dict[str, Any]) -> Config:
    """The training config stored in a checkpoint's ``meta``."""
    try:
        return config_from_dict(checkpoint["meta"]["config"])
    except KeyError:
        raise ValueError("checkpoint has no meta.config; it was not written by the trainer") from None


class Predictor:
    """Loads a checkpoint once and predicts on image files.

    Preprocessing follows the config stored in the checkpoint. EXIF orientation
    is not applied, as in the dataset.
    """

    def __init__(self, checkpoint_path: str | Path, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.family, self.class_map, checkpoint = load_checkpoint(checkpoint_path, self.device)
        self.config = checkpoint_config(checkpoint)
        self.transform = default_eval_transform(self.config.data)
        self.model = self.family.model.eval()

    @torch.no_grad()
    def predict(
        self,
        image_paths: list[str | Path],
        score_thr: float = DEFAULT_SCORE_THR,
        nms_iou: float = DEFAULT_NMS_IOU,
        max_det: int = DEFAULT_MAX_DET,
    ) -> list[dict[str, Any]]:
        """Detect objects in each image.

        Returns one dict per image: ``{"image", "width", "height",
        "detections": [{"box": [x1, y1, x2, y2] in original image pixels,
        "score", "class_index", "category_id", "name"}, ...]}`` sorted by
        descending score. Detections smaller than 1 px in the image are dropped.
        """
        outputs = []
        for path in image_paths:
            with Image.open(path) as img:
                image = np.array(img.convert("RGB"))
            h, w = image.shape[:2]
            empty = {"boxes": torch.zeros((0, 4)), "orig_size": (h, w), "scale": 1.0, "pad": (0.0, 0.0)}
            tensor, target = self.transform(image, empty)
            raw = self.model(tensor.unsqueeze(0).to(self.device))
            det = self.family.postprocess(raw, score_thr, nms_iou, max_det)[0]
            detections = [
                {
                    "box": box,
                    "score": score,
                    "class_index": label,
                    "category_id": self.class_map.to_category_id(label),
                    "name": self.class_map.names[label],
                }
                for box, score, label in zip(*detections_to_original_frame(det, target))
            ]
            outputs.append({"image": str(path), "width": w, "height": h, "detections": detections})
        return outputs

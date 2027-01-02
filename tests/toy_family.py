"""A trivial detector family for testing the training, evaluation and inference code.

It predicts a fixed number of boxes from globally pooled features; the loss pairs
prediction ``i`` with ground truth ``i``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from libretensor.boxes import cxcywh_to_xyxy
from libretensor.data.transforms import Compose, Letterbox, ToTensor
from libretensor.models.registry import Family, register
from libretensor.ops.nms import batched_nms

EVENTS: list[tuple] = []  # hook calls recorded for assertions


class ToyModel(nn.Module):
    """``images [B, 3, H, W]`` -> ``raw [B, K, 5 + C]``: xyxy in input pixels, objectness logit, class logits."""

    def __init__(self, num_classes: int, num_boxes: int, width: int, fail_on_targets: bool = False) -> None:
        super().__init__()
        self.num_boxes, self.num_classes = num_boxes, num_classes
        self.fail_on_targets = fail_on_targets
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=2, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
        )
        self.head = nn.Linear(width, num_boxes * (5 + num_classes))

    def forward(self, images: Tensor, targets: list[dict] | None = None) -> Tensor:
        b, _, h, w = images.shape
        if targets is not None:
            assert self.training and len(targets) == b
            EVENTS.append(("model_targets", [int(t["boxes"].shape[0]) for t in targets]))
            if self.fail_on_targets:
                raise RuntimeError("training forward failed")
        if h % 32 or w % 32:
            raise ValueError(f"input size {(h, w)} is not a multiple of 32")
        out = self.head(self.features(images).mean(dim=(2, 3))).view(b, self.num_boxes, 5 + self.num_classes)
        size = out.new_tensor([w, h, w, h])
        boxes = cxcywh_to_xyxy(out[..., :4].sigmoid() * size)
        return torch.cat((boxes, out[..., 4:]), dim=-1)


class ToyCriterion(nn.Module):
    def __init__(self, nan_loss: bool = False, inf_grad_steps: tuple[int, ...] = ()) -> None:
        super().__init__()
        self.nan_loss = nan_loss
        self.inf_grad_steps = inf_grad_steps  # finite loss, but infinite gradients at these steps
        self.step = -1
        self.register_buffer("calls", torch.zeros((), dtype=torch.int64))  # state that a resumed run must restore

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        EVENTS.append(("criterion_epoch", epoch, total_epochs))

    def on_step(self, step: int, total_steps: int) -> None:
        EVENTS.append(("criterion_step", step, total_steps))
        self.step = step

    def forward(self, raw: Tensor, targets: list[dict]) -> dict[str, Tensor]:
        self.calls += 1
        if self.step in self.inf_grad_steps:
            raw.register_hook(lambda grad: torch.full_like(grad, float("inf")))
        box_loss = raw.sum() * 0.0
        cls_loss = raw.sum() * 0.0
        obj_target = torch.zeros_like(raw[..., 4])
        for i, target in enumerate(targets):
            n = min(target["boxes"].shape[0], raw.shape[1])
            if n == 0:
                continue
            box_loss = box_loss + F.l1_loss(raw[i, :n, :4], target["boxes"][:n]) / 64.0
            cls_loss = cls_loss + F.cross_entropy(raw[i, :n, 5:], target["labels"][:n])
            obj_target[i, :n] = 1.0
        obj_loss = F.binary_cross_entropy_with_logits(raw[..., 4], obj_target)
        loss = box_loss + cls_loss + obj_loss
        if self.nan_loss:
            loss = loss * float("nan")
        return {"loss": loss, "box": box_loss.detach(), "cls": cls_loss.detach(), "obj": obj_loss.detach()}


def toy_postprocess(raw: Tensor, score_thr: float, nms_iou: float, max_det: int) -> list[dict[str, Tensor]]:
    outputs = []
    for pred in raw:
        cls_scores, labels = pred[:, 5:].softmax(dim=-1).max(dim=-1)
        scores = pred[:, 4].sigmoid() * cls_scores
        mask = scores > score_thr
        boxes, scores, labels = pred[mask, :4], scores[mask], labels[mask]
        keep = batched_nms(boxes, scores, labels, nms_iou)[:max_det]
        outputs.append({"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]})
    return outputs


class RecordingTransform:
    """Identity transform that records its hook calls."""

    def __init__(self) -> None:
        self.dataset = None

    def bind(self, dataset) -> None:
        self.dataset = dataset
        EVENTS.append(("transform_bind", len(dataset)))

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        EVENTS.append(("transform_epoch", epoch, total_epochs))

    def __call__(self, image, target):
        assert self.dataset is not None
        extra_image, extra_target = self.dataset.load_raw(0)  # multi-image access works
        assert extra_image.ndim == 3 and "boxes" in extra_target
        return image, target


class RecordingBatchTransform:
    """Batch transform that records its calls; with ``noise`` it also draws a number and changes the batch."""

    def __init__(self, noise: bool) -> None:
        self.noise = noise

    def on_epoch_start(self, epoch: int, total_epochs: int) -> None:
        EVENTS.append(("batch_epoch", epoch, total_epochs))

    def __call__(self, images: Tensor, targets: list[dict]) -> tuple[Tensor, list[dict]]:
        EVENTS.append(("batch", tuple(images.shape), str(images.device), [int(t["boxes"].shape[0]) for t in targets]))
        if not self.noise:
            return images, targets
        images = images + 0.5 * float(torch.rand(()))
        return images, [{**t, "boxes": t["boxes"][:1], "labels": t["labels"][:1]} for t in targets]


def toy_train_transform(data_cfg) -> Compose:
    return Compose([RecordingTransform(), Letterbox(data_cfg.input_size), ToTensor(data_cfg.mean, data_cfg.std)])


@register("toy")
def build_toy(model_cfg: dict, num_classes: int) -> Family:
    return Family(
        model=ToyModel(
            num_classes, model_cfg.get("num_boxes", 4), model_cfg.get("width", 8),
            model_cfg.get("fail_on_targets", False),
        ),
        criterion=ToyCriterion(model_cfg.get("nan_loss", False), tuple(model_cfg.get("inf_grad_steps", ()))),
        postprocess=toy_postprocess,
        train_transform=toy_train_transform if model_cfg.get("custom_transform", False) else None,
        model_takes_targets=model_cfg.get("takes_targets", False),
        train_batch_transform=(
            RecordingBatchTransform(model_cfg["batch_transform"] == "noise") if "batch_transform" in model_cfg else None
        ),
    )

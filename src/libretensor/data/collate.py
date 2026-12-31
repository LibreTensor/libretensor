"""Batching of ``(image, target)`` samples."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


def collate(samples: list[tuple[Tensor, dict[str, Any]]]) -> tuple[Tensor, list[dict[str, Any]]]:
    """Stack equally sized images ``[3, H, W]`` into ``[B, 3, H, W]``; targets stay a list of length B."""
    images = torch.stack([image for image, _ in samples])
    targets = [target for _, target in samples]
    return images, targets


def targets_to_device(targets: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    """Copy of ``targets`` with every tensor value moved to ``device``."""
    return [
        {k: v.to(device, non_blocking=True) if isinstance(v, Tensor) else v for k, v in t.items()}
        for t in targets
    ]


def ensure_open_file_headroom(minimum: int = 65536) -> None:
    """Raise this process's soft limit on open files towards ``minimum``.

    Loader workers pass every tensor through its own file descriptor. With two
    target tensors per image, a few prefetched batches can exceed the common
    limit of 1024, and loading fails with ``received 0 items of ancdata``. The
    soft limit never exceeds the hard limit; platforms without one are left alone.
    """
    try:
        import resource
    except ImportError:  # not a POSIX platform
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = minimum if hard == resource.RLIM_INFINITY else min(minimum, hard)
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))

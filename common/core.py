
"""Shared utilities for reproducible model training.

Compatible with Python 3.8+.
"""

import json
import random
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch


PathLike = Union[str, Path]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the best available compute device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(
    checkpoint: Dict[str, Any],
    path: PathLike,
) -> None:
    """Save a checkpoint, creating its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(
        Path(path),
        map_location=device,
        weights_only=False,
    )


class AverageMeter:
    """Track the weighted mean of a scalar metric."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(
        self,
        value: Union[float, torch.Tensor],
        n: int = 1,
    ) -> None:
        if isinstance(value, torch.Tensor):
            value = value.detach().item()

        self.sum += float(value) * n
        self.count += n
        self.avg = self.sum / self.count if self.count else 0.0


class JSONLLogger:
    """Append one JSON record per line."""

    def __init__(self, path: PathLike) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, metrics: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics, allow_nan=False) + "\n")


def amp_train_step(
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[Any] = None,
    model: Optional[torch.nn.Module] = None,
    max_grad_norm: Optional[float] = None,
) -> None:
    """Perform one optimization step, optionally using gradient scaling.

    If a scaler is supplied, it handles scaled backward propagation and
    optimizer stepping. Gradient clipping is performed after unscaling.
    """
    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()

        if max_grad_norm is not None:
            scaler.unscale_(optimizer)

            if model is None:
                raise ValueError(
                    "model is required when max_grad_norm is specified"
                )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_grad_norm,
            )

        scaler.step(optimizer)
        scaler.update()

    else:
        loss.backward()

        if max_grad_norm is not None:
            if model is None:
                raise ValueError(
                    "model is required when max_grad_norm is specified"
                )

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_grad_norm,
            )

        optimizer.step()

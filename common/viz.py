"""Visualization utilities shared across generative models."""

from pathlib import Path
from typing import Optional, Union

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid, save_image


PathLike = Union[str, Path]


def denorm(images: torch.Tensor) -> torch.Tensor:
    """Convert images from [-1, 1] to [0, 1].

    Args:
        images: Tensor of shape (B, C, H, W).

    Returns:
        Tensor with the same shape, clamped to [0, 1].
    """
    return ((images.clamp(-1, 1) + 1.0) / 2.0).clamp(0, 1)


def save_grid(
    images: torch.Tensor,
    path: PathLike,
    nrow: int = 8,
    padding: int = 2,
    normalize: bool = True,
) -> None:
    """Save a batch of images as a grid.

    Args:
        images: Tensor of shape (B, C, H, W).
        path: Output image path.
        nrow: Number of images per row.
        padding: Padding between images in pixels.
        normalize: If True, convert model images from [-1, 1] to [0, 1].
    """
    if images.ndim != 4:
        raise ValueError(
            "Expected images with shape (B, C, H, W), "
            "got {}".format(tuple(images.shape))
        )

    if images.size(0) == 0:
        raise ValueError("Cannot save an empty image batch.")

    if normalize:
        images = denorm(images)

    images = images.detach().cpu().float()

    grid = make_grid(
        images,
        nrow=nrow,
        padding=padding,
        normalize=False,
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    save_image(grid, str(path))


def plot_losses(
    train_losses: list,
    val_losses: Optional[list] = None,
    path: Optional[PathLike] = None,
    title: str = "Training and Validation Loss",
) -> None:
    """Plot training and optional validation loss curves.

    Args:
        train_losses: Training loss for each epoch.
        val_losses: Optional validation loss for each epoch.
        path: Optional output path. If None, display the figure.
        title: Plot title.
    """
    if len(train_losses) == 0:
        raise ValueError("train_losses cannot be empty.")

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Training loss")

    if val_losses is not None:
        if len(val_losses) != len(train_losses):
            raise ValueError(
                "train_losses and val_losses must have equal lengths."
            )

        plt.plot(epochs, val_losses, label="Validation loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(path), dpi=150, bbox_inches="tight")

    plt.close()

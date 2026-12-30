from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from data_pipeline.dataset import DefectDataset


class GeneratedDefectDataset(Dataset):
    """Load class-organized generated images with DefectDataset preprocessing."""

    def __init__(
        self,
        root,
        class_to_idx,
        image_size=64,
    ):
        self.root = Path(root)
        self.class_to_idx = class_to_idx
        self.image_size = image_size
        self.samples = []

        for class_name, label in class_to_idx.items():
            class_dir = self.root / class_name

            if not class_dir.is_dir():
                raise FileNotFoundError(class_dir)

            for path in sorted(class_dir.iterdir()):
                if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                    self.samples.append((path, label))

        if not self.samples:
            raise ValueError(f"No generated images found in {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]

        with Image.open(path) as image:
            image = image.convert("RGB")
            image = image.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BICUBIC,
            )
            array = np.array(image, dtype=np.float32, copy=True)

        image_tensor = torch.from_numpy(array).permute(2, 0, 1)
        image_tensor = image_tensor / 127.5 - 1.0

        return image_tensor, torch.tensor(label, dtype=torch.int64)


class RepeatedDataset(Dataset):
    """Repeat every real sample an integer number of times."""

    def __init__(self, dataset, repeats):
        if repeats < 1:
            raise ValueError("repeats must be >= 1")

        self.dataset = dataset
        self.repeats = repeats

    def __len__(self):
        return len(self.dataset) * self.repeats

    def __getitem__(self, index):
        return self.dataset[index % len(self.dataset)]


def build_training_dataset(
    size,
    condition,
    classes_file="configs/classes.json",
):
    real_dataset = DefectDataset(
        list_file=f"data_prep/train{size}.csv",
        classes_file=classes_file,
    )

    if condition == "real":
        return real_dataset

    if condition == "oversample":
        repeats = 11 if size == 20 else 3
        return RepeatedDataset(real_dataset, repeats)

    if condition not in {"vae", "ddpm"}:
        raise ValueError(f"Unknown training condition: {condition}")

    generated_dataset = GeneratedDefectDataset(
        root=f"synth/full/{condition}_{size}",
        class_to_idx=real_dataset.class_to_idx,
    )

    return ConcatDataset([real_dataset, generated_dataset])


def create_condition_dataloader(
    list_file,
    batch_size,
    shuffle=True,
    data_root="data",
    classes_file="configs/classes.json",
    num_workers=2,
    seed=42,
    condition="real",
    size=None,
):
    from torch.utils.data import DataLoader, Subset

    if condition not in {"real", "vae", "ddpm", "oversample"}:
        raise ValueError(f"Unknown condition: {condition}")

    if size not in {20, 100}:
        raise ValueError(f"Expected size 20 or 100, got {size}")

    real_dataset = DefectDataset(
        list_file=list_file,
        data_root=data_root,
        classes_file=classes_file,
    )

    if condition == "real":
        dataset = real_dataset

    elif condition == "oversample":
        repeats = 11 if size == 20 else 3
        dataset = RepeatedDataset(real_dataset, repeats)

    else:
        generated_dataset = GeneratedDefectDataset(
            root=f"synth/full/{condition}_{size}",
            class_to_idx=real_dataset.class_to_idx,
        )
        dataset = ConcatDataset([real_dataset, generated_dataset])

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        generator=generator,
        drop_last=False,
    )

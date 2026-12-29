import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class DefectDataset(torch.utils.data.Dataset):
    """
    Loads defect images from a CSV manifest.

    Each item:
        image: Tensor[3, 64, 64], float32, range [-1, 1]
        label: scalar Tensor[], int64
    """

    def __init__(
        self,
        list_file,
        data_root="data",
        classes_file="configs/classes.json",
        image_size=64,
    ):
        self.list_file = Path(list_file)
        self.data_root = Path(data_root)
        self.image_size = image_size

        with Path(classes_file).open("r", encoding="utf-8") as f:
            self.class_to_idx = json.load(f)

        # Ensure class indices are exactly 0, 1, ..., C-1.
        indices = sorted(self.class_to_idx.values())
        if indices != list(range(len(self.class_to_idx))):
            raise ValueError(
                f"Class indices must be consecutive from 0. Got: {indices}"
            )

        with self.list_file.open("r", newline="", encoding="utf-8") as f:
            self.samples = list(csv.DictReader(f))

        if not self.samples:
            raise ValueError(f"No samples found in {self.list_file}")

        required_columns = {"path", "cls"}
        if not required_columns.issubset(self.samples[0].keys()):
            raise ValueError(
                f"{self.list_file} must contain columns: {required_columns}"
            )

        # Validate manifest labels and image paths once at initialization.
        for row in self.samples:
            if row["cls"] not in self.class_to_idx:
                raise ValueError(f"Unknown class label: {row['cls']}")

            image_path = self.data_root / row["path"]
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]

        image_path = self.data_root / row["path"]
        label = self.class_to_idx[row["cls"]]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = image.resize(
                (self.image_size, self.image_size),
                Image.Resampling.BICUBIC,
            )
            image_array = np.array(image, dtype=np.float32, copy=True)

        # HWC [0, 255] -> CHW [-1, 1].
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        image_tensor = image_tensor / 127.5 - 1.0

        label_tensor = torch.tensor(label, dtype=torch.int64)

        return image_tensor, label_tensor

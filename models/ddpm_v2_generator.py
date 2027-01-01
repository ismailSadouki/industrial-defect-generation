import json
from pathlib import Path

import torch

from common.core import load_checkpoint
from models.ddpm_v2 import ConditionalUNetV2, DiffusionSchedule


class DDPMV2Generator:
    """Checkpoint-backed conditional DDPM v2 generator."""

    def __init__(self, checkpoint_path, device=None, batch_size=16):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = batch_size

        checkpoint = load_checkpoint(checkpoint_path, device="cpu")
        config = checkpoint["config"]
        mc = config["model"]
        dc = config["diffusion"]

        self.model = ConditionalUNetV2(
            num_classes=mc["num_classes"],
            image_channels=mc["image_channels"],
            time_dim=mc["time_dim"],
            class_dim=mc["class_dim"],
            cond_dim=mc["condition_dim"],
            channels=tuple(mc["channels"]),
        ).to(self.device)

        # Use EMA weights, as intended by the training pipeline.
        self.model.load_state_dict(
            checkpoint["ema_state_dict"]["model_state_dict"]
        )
        self.model.eval()

        self.schedule = DiffusionSchedule(
            timesteps=dc["timesteps"],
            beta_start=dc["beta_start"],
            beta_end=dc["beta_end"],
        ).to(self.device)

        self.steps = dc["sampling"]["steps"]
        self.eta = dc["sampling"]["eta"]
        self.num_classes = mc["num_classes"]

        with Path("configs/classes.json").open("r", encoding="utf-8") as f:
            self.class_to_idx = json.load(f)

        if sorted(self.class_to_idx.values()) != list(range(self.num_classes)):
            raise ValueError("Class mapping does not match model num_classes.")

        print(f"Loaded DDPM v2 checkpoint from epoch {checkpoint['epoch']}")
        del checkpoint

    @torch.no_grad()
    def generate(self, labels, n_per_label, seed):
        if not labels:
            raise ValueError("labels cannot be empty.")
        if n_per_label <= 0:
            raise ValueError("n_per_label must be positive.")
        if len(set(labels)) != len(labels):
            raise ValueError("labels must not contain duplicates.")
        if any(label < 0 or label >= self.num_classes for label in labels):
            raise ValueError("Invalid class label.")

        images, generated_labels = [], []

        for class_id in labels:
            remaining = n_per_label
            chunk_index = 0

            while remaining > 0:
                current_batch = min(self.batch_size, remaining)
                y = torch.full(
                    (current_batch,),
                    class_id,
                    dtype=torch.long,
                    device=self.device,
                )

                generator = torch.Generator(device=self.device)
                generator.manual_seed(seed + 1000 * class_id + chunk_index)

                batch_images = self.schedule.ddim_sample(
                    model=self.model,
                    labels=y,
                    steps=self.steps,
                    eta=self.eta,
                    generator=generator,
                )

                images.append(batch_images.cpu())
                generated_labels.append(y.cpu())

                remaining -= current_batch
                chunk_index += 1

        X = torch.cat(images, dim=0).float().clamp(-1.0, 1.0)
        Y = torch.cat(generated_labels, dim=0).long()
        return X, Y

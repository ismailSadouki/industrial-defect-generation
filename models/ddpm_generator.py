import json
from pathlib import Path

import torch

from models.ddpm import ConditionalUNet, DiffusionSchedule, EMA, ddim_sample
from common.core import load_checkpoint


class DDPMGenerator:
    """Checkpoint-backed conditional DDPM generator."""

    def __init__(self, checkpoint_path, device=None, batch_size=16):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = batch_size

        checkpoint = load_checkpoint(checkpoint_path, device=self.device)
        config = checkpoint["config"]

        model_config = config["model"]
        diffusion_config = config["diffusion"]

        self.model = ConditionalUNet(
            num_classes=model_config["num_classes"],
            base_channels=model_config["base_channels"],
            time_dim=model_config["time_dim"],
            condition_dim=model_config["condition_dim"],
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])

        self.schedule = DiffusionSchedule(
            T=diffusion_config["timesteps"],
            beta_start=diffusion_config["beta_start"],
            beta_end=diffusion_config["beta_end"],
            device=self.device,
        )

        self.ema = EMA(
            self.model,
            decay=config["ema"]["decay"],
        )
        self.ema.load_state_dict(checkpoint["ema_state_dict"])

        self.steps = diffusion_config["sampling"]["steps"]
        self.num_classes = model_config["num_classes"]

        classes_path = Path("configs/classes.json")
        with classes_path.open("r", encoding="utf-8") as f:
            self.class_to_idx = json.load(f)

        if sorted(self.class_to_idx.values()) != list(range(self.num_classes)):
            raise ValueError("Class mapping does not match model num_classes.")

    @torch.no_grad()
    def generate(self, labels, n_per_label, seed):
        """
        Generate n_per_label images for each requested class.

        Returns:
            X: float tensor (K*n_per_label, 3, 64, 64)
            Y: long tensor  (K*n_per_label,)
        """
        if not labels:
            raise ValueError("labels cannot be empty.")

        if n_per_label <= 0:
            raise ValueError("n_per_label must be positive.")

        if len(set(labels)) != len(labels):
            raise ValueError("labels must not contain duplicates.")

        if any(label < 0 or label >= self.num_classes for label in labels):
            raise ValueError("Invalid class label.")

        images = []
        generated_labels = []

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

                chunk_seed = seed + 1000 * class_id + chunk_index

                batch_images = ddim_sample(
                    model=self.model,
                    y=y,
                    schedule=self.schedule,
                    steps=self.steps,
                    ema=self.ema,
                    seed=chunk_seed,
                )

                images.append(batch_images.cpu())
                generated_labels.append(y.cpu())

                remaining -= current_batch
                chunk_index += 1

        X = torch.cat(images, dim=0).clamp(-1.0, 1.0)
        Y = torch.cat(generated_labels, dim=0)

        return X, Y
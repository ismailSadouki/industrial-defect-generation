"""Conditional VAE generation wrapper."""

import torch

from models.vae import ConditionalVAE
from common.core import load_checkpoint


class VAEGenerator:
    def __init__(self, checkpoint_path, device=None):
        self.device = device or (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        checkpoint = load_checkpoint(checkpoint_path, self.device)
        config = checkpoint["config"]
        model_config = config["model"]

        self.model = ConditionalVAE(
            num_classes=model_config["num_classes"],
            latent_dim=model_config["latent_dim"],
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

        self.num_classes = self.model.num_classes
        self.latent_dim = self.model.latent_dim

    @torch.inference_mode()
    def generate(self, labels, n_per_label, seed=42):
        if n_per_label <= 0:
            raise ValueError("n_per_label must be positive.")

        labels = list(labels)

        if not labels:
            raise ValueError("labels cannot be empty.")

        if len(set(labels)) != len(labels):
            raise ValueError("labels must not contain duplicates.")

        if any(label < 0 or label >= self.num_classes for label in labels):
            raise ValueError(f"Labels must be in [0, {self.num_classes - 1}].")

        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)

        all_images = []
        all_labels = []

        for label in labels:
            y = torch.full(
                (n_per_label,),
                label,
                dtype=torch.long,
                device=self.device,
            )

            z = torch.randn(
                n_per_label,
                self.latent_dim,
                generator=generator,
                device=self.device,
            )

            images = self.model.decoder(z, y)

            all_images.append(images.cpu())
            all_labels.append(y.cpu())

        X = torch.cat(all_images, dim=0).float().clamp(-1, 1)
        Y = torch.cat(all_labels, dim=0).long()

        return X, Y

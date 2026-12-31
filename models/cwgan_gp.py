"""Conditional Wasserstein GAN with Gradient Penalty."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def initialize_weights(module):
    """DCGAN-style initialization."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        if module.weight is not None:
            nn.init.normal_(module.weight, 1.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConditionalGenerator(nn.Module):
    """
    Input:
        z:      (B, latent_dim)
        labels: (B,)

    Output:
        images: (B, 3, 64, 64), values in [-1, 1]
    """

    def __init__(
        self,
        num_classes=6,
        latent_dim=128,
        embedding_dim=32,
        image_channels=3,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.embedding_dim = embedding_dim

        self.label_embedding = nn.Embedding(
            num_classes, embedding_dim
        )

        self.project = nn.Sequential(
            nn.Linear(latent_dim + embedding_dim, 256 * 4 * 4),
            nn.BatchNorm1d(256 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        self.network = nn.Sequential(
            # 4 -> 8
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # 8 -> 16
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # 16 -> 32
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            # 32 -> 64
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, image_channels, 3, padding=1),
            nn.Tanh(),
        )

        self.apply(initialize_weights)

    def forward(self, z, labels):
        embedding = self.label_embedding(labels)
        x = torch.cat([z, embedding], dim=1)

        x = self.project(x)
        x = x.view(-1, 256, 4, 4)

        return self.network(x)


class ConditionalCritic(nn.Module):
    """
    Input:
        images: (B, 3, 64, 64)
        labels: (B,)

    Output:
        scores: (B,)

    No sigmoid: the critic estimates an unrestricted Wasserstein score.
    """

    def __init__(
        self,
        num_classes=6,
        embedding_dim=16,
        image_channels=3,
    ):
        super().__init__()

        self.label_embedding = nn.Embedding(
            num_classes, embedding_dim
        )

        input_channels = image_channels + embedding_dim

        self.network = nn.Sequential(
            # 64 -> 32
            nn.Conv2d(input_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            # 32 -> 16
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            # 16 -> 8
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            # 8 -> 4
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.output = nn.Linear(512 * 4 * 4, 1)

        self.apply(initialize_weights)

    def forward(self, images, labels):
        batch_size = images.size(0)

        embedding = self.label_embedding(labels)
        embedding = embedding.unsqueeze(-1).unsqueeze(-1)
        embedding = embedding.expand(
            batch_size, embedding.size(1), 64, 64
        )

        x = torch.cat([images, embedding], dim=1)
        x = self.network(x)
        x = x.flatten(start_dim=1)

        return self.output(x).squeeze(1)


def compute_gradient_penalty(critic, real, fake, labels):
    """WGAN-GP penalty: E[(||grad D(x_hat)||_2 - 1)^2]."""

    batch_size = real.size(0)

    alpha = torch.rand(
        batch_size, 1, 1, 1,
        device=real.device,
        dtype=real.dtype,
    )

    interpolated = (
        alpha * real + (1.0 - alpha) * fake
    ).requires_grad_(True)

    scores = critic(interpolated, labels)

    gradients = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]

    gradients = gradients.reshape(batch_size, -1)

    gradient_norm = gradients.norm(2, dim=1)

    penalty = ((gradient_norm - 1.0) ** 2).mean()

    return penalty

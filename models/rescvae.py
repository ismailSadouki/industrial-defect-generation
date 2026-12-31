"""Residual Spatial Conditional Variational Autoencoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_count(channels):
    """Choose a valid GroupNorm group count."""
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    """Residual convolutional block."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.norm1 = nn.GroupNorm(
            group_count(in_channels), in_channels
        )
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1
        )

        self.norm2 = nn.GroupNorm(
            group_count(out_channels), out_channels
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1
        )

        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

        self.activation = nn.SiLU()

    def forward(self, x):
        residual = self.shortcut(x)

        h = self.norm1(x)
        h = self.activation(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = self.activation(h)
        h = self.conv2(h)

        return residual + h


class FiLMResidualBlock(nn.Module):
    """Residual block conditioned by a class embedding using FiLM."""

    def __init__(self, channels, embedding_dim=64):
        super().__init__()

        self.norm1 = nn.GroupNorm(group_count(channels), channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)

        self.norm2 = nn.GroupNorm(group_count(channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

        self.film = nn.Linear(embedding_dim, channels * 2)

        # Start with identity conditioning.
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        self.activation = nn.SiLU()

    def forward(self, x, embedding):
        scale, shift = self.film(embedding).chunk(2, dim=1)

        scale = scale.unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)

        h = self.norm1(x)
        h = h * (1.0 + scale) + shift
        h = self.activation(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = self.activation(h)
        h = self.conv2(h)

        return x + h


class SpatialConditionalEncoder(nn.Module):
    """Encode an image and class into a spatial Gaussian posterior."""

    def __init__(
        self,
        num_classes=6,
        latent_channels=32,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.latent_channels = latent_channels

        self.stem = nn.Conv2d(3 + num_classes, 64, 3, padding=1)

        self.block64 = ResidualBlock(64, 64)

        self.down1 = nn.Conv2d(64, 128, 4, stride=2, padding=1)
        self.block128 = ResidualBlock(128, 128)

        self.down2 = nn.Conv2d(128, 192, 4, stride=2, padding=1)
        self.block192 = ResidualBlock(192, 192)

        self.down3 = nn.Conv2d(192, 256, 4, stride=2, padding=1)
        self.block256 = ResidualBlock(256, 256)

        self.mu_head = nn.Conv2d(
            256, latent_channels, kernel_size=3, padding=1
        )
        self.logvar_head = nn.Conv2d(
            256, latent_channels, kernel_size=3, padding=1
        )

    def forward(self, x, y):
        batch_size, _, height, width = x.shape

        if height != 64 or width != 64:
            raise ValueError("ResCVAE expects 64x64 images.")

        y = y.to(device=x.device, dtype=torch.long)

        condition = F.one_hot(
            y, num_classes=self.num_classes
        ).to(dtype=x.dtype)

        condition = condition[:, :, None, None].expand(
            batch_size, self.num_classes, height, width
        )

        h = torch.cat([x, condition], dim=1)

        h = self.stem(h)
        h = self.block64(h)

        h = self.down1(h)
        h = self.block128(h)

        h = self.down2(h)
        h = self.block192(h)

        h = self.down3(h)
        h = self.block256(h)

        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(-10.0, 10.0)

        return mu, logvar


class SpatialConditionalDecoder(nn.Module):
    """Decode spatial latents with class-conditioned FiLM blocks."""

    def __init__(
        self,
        num_classes=6,
        latent_channels=32,
        embedding_dim=64,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.latent_channels = latent_channels

        self.label_embedding = nn.Embedding(
            num_classes, embedding_dim
        )

        self.stem = nn.Conv2d(latent_channels, 256, 3, padding=1)
        self.block256 = FiLMResidualBlock(256, embedding_dim)

        self.up1 = nn.Conv2d(256, 192, 3, padding=1)
        self.block192 = FiLMResidualBlock(192, embedding_dim)

        self.up2 = nn.Conv2d(192, 128, 3, padding=1)
        self.block128 = FiLMResidualBlock(128, embedding_dim)

        self.up3 = nn.Conv2d(128, 64, 3, padding=1)
        self.block64 = FiLMResidualBlock(64, embedding_dim)

        self.output_norm = nn.GroupNorm(group_count(64), 64)
        self.output_conv = nn.Conv2d(64, 3, 3, padding=1)

        self.activation = nn.SiLU()

    def forward(self, z, y):
        y = y.to(device=z.device, dtype=torch.long)
        embedding = self.label_embedding(y)

        h = self.stem(z)
        h = self.block256(h, embedding)

        h = F.interpolate(
            h, scale_factor=2, mode="nearest"
        )
        h = self.up1(h)
        h = self.block192(h, embedding)

        h = F.interpolate(
            h, scale_factor=2, mode="nearest"
        )
        h = self.up2(h)
        h = self.block128(h, embedding)

        h = F.interpolate(
            h, scale_factor=2, mode="nearest"
        )
        h = self.up3(h)
        h = self.block64(h, embedding)

        h = self.output_norm(h)
        h = self.activation(h)

        return torch.tanh(self.output_conv(h))


class ResidualConditionalVAE(nn.Module):
    """Residual spatial Conditional VAE."""

    def __init__(
        self,
        num_classes=6,
        latent_channels=32,
        embedding_dim=64,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.latent_channels = latent_channels
        self.latent_size = 8
        self.latent_dim = latent_channels * self.latent_size**2

        self.encoder = SpatialConditionalEncoder(
            num_classes=num_classes,
            latent_channels=latent_channels,
        )

        self.decoder = SpatialConditionalDecoder(
            num_classes=num_classes,
            latent_channels=latent_channels,
            embedding_dim=embedding_dim,
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def encode(self, x, y):
        return self.encoder(x, y)

    def decode(self, z, y):
        return self.decoder(z, y)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, y)

        return x_hat, mu, logvar


def kl_divergence(mu, logvar):
    """Return per-image KL divergence, shape (B,)."""
    kl = -0.5 * (
        1.0 + logvar - mu.pow(2) - logvar.exp()
    )
    return kl.sum(dim=(1, 2, 3))


def reconstruction_loss(x_hat, x):
    """Return per-image summed squared reconstruction error."""
    return F.mse_loss(
        x_hat, x, reduction="none"
    ).sum(dim=(1, 2, 3))


def rescvae_loss(x_hat, x, mu, logvar, beta=1.0):
    """Return total, reconstruction, and KL losses."""
    recon = reconstruction_loss(x_hat, x).mean()
    kl = kl_divergence(mu, logvar).mean()

    total = recon + beta * kl

    return total, recon, kl

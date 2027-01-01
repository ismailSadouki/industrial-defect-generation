"""Conditional ResNet GAN with projection discriminator and DiffAugment."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class GeneratorBlock(nn.Module):
    """Residual upsampling: (B,C,H,W) -> (B,C_out,2H,2W)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        h = F.relu(self.bn1(x), inplace=False)
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        x_up = F.interpolate(x, scale_factor=2, mode="nearest")
        h = self.conv1(h)
        h = self.conv2(F.relu(self.bn2(h), inplace=False))
        return h + self.skip(x_up)


class ConditionalResNetGenerator(nn.Module):
    """z: (B,128), labels: (B,) -> images: (B,3,64,64)."""

    def __init__(self, num_classes=6, latent_dim=128,
                 embedding_dim=32, image_channels=3):
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        self.label_embedding = nn.Embedding(num_classes, embedding_dim)
        self.project = nn.Linear(latent_dim + embedding_dim, 256 * 4 * 4)

        self.blocks = nn.Sequential(
            GeneratorBlock(256, 256),  # 4 -> 8
            GeneratorBlock(256, 128),  # 8 -> 16
            GeneratorBlock(128, 64),   # 16 -> 32
            GeneratorBlock(64, 32),    # 32 -> 64
        )

        self.output_bn = nn.BatchNorm2d(32)
        self.output_conv = nn.Conv2d(32, image_channels, 3, padding=1)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.orthogonal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, z, labels):
        embedding = self.label_embedding(labels)
        x = torch.cat((z, embedding), dim=1)
        x = self.project(x).view(-1, 256, 4, 4)
        x = self.blocks(x)
        x = F.relu(self.output_bn(x), inplace=False)
        return torch.tanh(self.output_conv(x))


class DiscriminatorBlock(nn.Module):
    """Residual downsampling: (B,C,H,W) -> (B,C_out,H/2,W/2)."""

    def __init__(self, in_channels, out_channels, first=False):
        super().__init__()
        self.first = first
        self.conv1 = spectral_norm(
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )
        self.conv2 = spectral_norm(
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        self.skip = spectral_norm(nn.Conv2d(in_channels, out_channels, 1))

    def forward(self, x):
        if self.first:
            h = F.relu(self.conv1(x), inplace=False)
        else:
            h = self.conv1(F.relu(x, inplace=False))

        h = F.relu(self.conv2(h), inplace=False)
        h = F.avg_pool2d(h, 2)

        shortcut = F.avg_pool2d(self.skip(x), 2)
        return h + shortcut


class ProjectionDiscriminator(nn.Module):
    """Projection discriminator: one unrestricted score per image."""

    def __init__(self, num_classes=6, image_channels=3):
        super().__init__()

        self.blocks = nn.Sequential(
            DiscriminatorBlock(image_channels, 64, first=True),
            DiscriminatorBlock(64, 128),
            DiscriminatorBlock(128, 256),
            DiscriminatorBlock(256, 256),
        )

        self.unconditional = spectral_norm(nn.Linear(256, 1))
        self.class_embedding = nn.Embedding(num_classes, 256)
        nn.init.normal_(self.class_embedding.weight, 0.0, 0.02)

    def forward(self, images, labels):
        features = self.blocks(images)       # (B,256,4,4)
        features = features.sum(dim=(2, 3))  # (B,256)

        unconditional = self.unconditional(features).squeeze(1)
        class_vector = self.class_embedding(labels)

        projection = (features * class_vector).sum(dim=1)
        projection = projection / (256 ** 0.5)

        return unconditional + projection


def diff_augment(images, policy="color,translation,cutout"):
    """Differentiable augmentations applied to real and generated images."""

    x = images
    policies = [p.strip() for p in policy.split(",") if p.strip()]

    if "color" in policies:
        x = x + (torch.rand(
            x.size(0), 1, 1, 1, device=x.device
        ) - 0.5)

        saturation = torch.rand(
            x.size(0), 1, 1, 1, device=x.device
        ) * 2.0

        gray = x.mean(dim=1, keepdim=True)
        x = (x - gray) * saturation + gray

        contrast = torch.rand(
            x.size(0), 1, 1, 1, device=x.device
        ) + 0.5

        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * contrast + mean

    if "translation" in policies:
        pad = 4
        padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")

        shifts_x = torch.randint(
            0, 2 * pad + 1, (x.size(0),), device=x.device
        )
        shifts_y = torch.randint(
            0, 2 * pad + 1, (x.size(0),), device=x.device
        )

        x = torch.stack([
            padded[i, :,
                   int(shifts_y[i]):int(shifts_y[i]) + x.size(2),
                   int(shifts_x[i]):int(shifts_x[i]) + x.size(3)]
            for i in range(x.size(0))
        ], dim=0)

    if "cutout" in policies:
        batch, _, height, width = x.shape
        mask = torch.ones(
            batch, 1, height, width, device=x.device, dtype=x.dtype
        )

        cut_h, cut_w = height // 2, width // 2
        centers_y = torch.randint(0, height, (batch,), device=x.device)
        centers_x = torch.randint(0, width, (batch,), device=x.device)

        for i in range(batch):
            y1 = max(0, int(centers_y[i]) - cut_h // 2)
            y2 = min(height, y1 + cut_h)
            x1 = max(0, int(centers_x[i]) - cut_w // 2)
            x2 = min(width, x1 + cut_w)
            mask[i, :, y1:y2, x1:x2] = 0

        x = x * mask

    return x

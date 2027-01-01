"""Compact conditional DDPM v2: ResNet U-Net with 8x8 self-attention."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_count(channels):
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        scale = math.log(10000) / max(half - 1, 1)
        frequencies = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32) * -scale
        )
        angles = t.float()[:, None] * frequencies[None, :]
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if self.dim % 2:
            embedding = F.pad(embedding, (0, 1))
        return embedding


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim=512):
        super().__init__()
        self.norm1 = nn.GroupNorm(group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        self.cond_proj = nn.Linear(cond_dim, out_channels)

        self.norm2 = nn.GroupNorm(group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond_proj(F.silu(cond))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Spatial self-attention. Intended for the 8x8 feature map."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(group_count(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)

        q = q.reshape(b, c, h * w).transpose(1, 2)
        k = k.reshape(b, c, h * w)
        v = v.reshape(b, c, h * w).transpose(1, 2)

        weights = torch.bmm(q, k) * self.scale
        weights = weights.softmax(dim=-1)
        out = torch.bmm(weights, v)
        out = out.transpose(1, 2).reshape(b, c, h, w)

        return x + self.proj(out)


class ConditionalUNetV2(nn.Module):
    """
    Input:
        x: (B, 3, 64, 64)
        t: (B,)
        y: (B,) integer class labels in [0, 5]

    Output:
        predicted noise: (B, 3, 64, 64)
    """

    def __init__(
        self,
        num_classes=6,
        image_channels=3,
        time_dim=128,
        class_dim=64,
        cond_dim=512,
        channels=(48, 96, 192, 256),
    ):
        super().__init__()
        c0, c1, c2, c3 = channels

        self.num_classes = num_classes
        self.time_dim = time_dim
        self.class_dim = class_dim

        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.class_embedding = nn.Embedding(num_classes, class_dim)
        self.class_mlp = nn.Sequential(
            nn.Linear(class_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.stem = nn.Conv2d(image_channels, c0, 3, padding=1)
        self.enc0 = ResBlock(c0, c0, cond_dim)

        self.down1 = nn.Conv2d(c0, c1, 4, stride=2, padding=1)
        self.enc1 = ResBlock(c1, c1, cond_dim)

        self.down2 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)
        self.enc2 = ResBlock(c2, c2, cond_dim)

        self.down3 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)
        self.enc3 = ResBlock(c3, c3, cond_dim)
        self.attn8 = SelfAttention2d(c3)

        self.mid1 = ResBlock(c3, c3, cond_dim)
        self.mid_attn = SelfAttention2d(c3)
        self.mid2 = ResBlock(c3, c3, cond_dim)

        self.dec2 = ResBlock(c3 + c2, c2, cond_dim)
        self.dec1 = ResBlock(c2 + c1, c1, cond_dim)
        self.dec0 = ResBlock(c1 + c0, c0, cond_dim)

        self.out_norm = nn.GroupNorm(group_count(c0), c0)
        self.out_conv = nn.Conv2d(c0, image_channels, 3, padding=1)

    def forward(self, x, t, y):
        if x.ndim != 4 or x.shape[1:] != (3, 64, 64):
            raise ValueError(f"Expected x shape (B,3,64,64), got {tuple(x.shape)}")
        if t.shape != (x.shape[0],) or y.shape != (x.shape[0],):
            raise ValueError("t and y must both have shape (B,)")

        cond = self.time_mlp(self.time_embedding(t))
        cond = cond + self.class_mlp(self.class_embedding(y.long()))

        h0 = self.enc0(self.stem(x), cond)              # (B, 48, 64, 64)
        h1 = self.enc1(self.down1(h0), cond)            # (B, 96, 32, 32)
        h2 = self.enc2(self.down2(h1), cond)            # (B,192, 16, 16)
        h3 = self.enc3(self.down3(h2), cond)            # (B,256,  8,  8)
        h3 = self.attn8(h3)

        h = self.mid1(h3, cond)
        h = self.mid_attn(h)
        h = self.mid2(h, cond)

        h = F.interpolate(h, size=h2.shape[-2:], mode="nearest")
        h = self.dec2(torch.cat([h, h2], dim=1), cond)  # (B,192,16,16)

        h = F.interpolate(h, size=h1.shape[-2:], mode="nearest")
        h = self.dec1(torch.cat([h, h1], dim=1), cond)  # (B, 96,32,32)

        h = F.interpolate(h, size=h0.shape[-2:], mode="nearest")
        h = self.dec0(torch.cat([h, h0], dim=1), cond)  # (B, 48,64,64)

        return self.out_conv(F.silu(self.out_norm(h)))


class DiffusionSchedule(nn.Module):
    """Linear DDPM schedule with q_sample and deterministic DDIM sampling."""

    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    @staticmethod
    def extract(values, t, x):
        return values.gather(0, t.long()).view(-1, 1, 1, 1)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)

        alpha_bar = self.extract(self.alpha_bars, t, x0)
        xt = alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise
        return xt, noise

    def loss(self, model, x0, y):
        """Standard epsilon-prediction objective: mean squared noise error."""
        batch_size = x0.shape[0]
        t = torch.randint(
            0, self.timesteps, (batch_size,), device=x0.device
        )
        xt, noise = self.q_sample(x0, t)
        predicted_noise = model(xt, t, y)
        return F.mse_loss(predicted_noise.float(), noise.float())

    @torch.no_grad()
    def ddim_sample(self, model, labels, steps=50, eta=0.0, generator=None):
        """
        Sample images conditioned on labels.

        labels: (B,) int64 tensor
        returns: (B, 3, 64, 64), approximately in [-1, 1]
        """
        if steps < 1 or steps > self.timesteps:
            raise ValueError("steps must be between 1 and timesteps")

        device = labels.device
        batch_size = labels.shape[0]
        was_training = model.training
        model.eval()

        x = torch.randn(batch_size, 3, 64, 64, device=device, generator=generator)
        indices = torch.linspace(
            self.timesteps - 1, 0, steps, device=device
        ).long()

        for i, current_t in enumerate(indices):
            t = torch.full(
                (batch_size,), int(current_t.item()),
                device=device, dtype=torch.long
            )

            eps = model(x, t, labels)
            alpha_bar_t = self.alpha_bars[current_t]

            if i == len(indices) - 1:
                alpha_bar_prev = torch.ones((), device=device)
            else:
                alpha_bar_prev = self.alpha_bars[indices[i + 1]]

            x0_pred = (
                x - (1.0 - alpha_bar_t).sqrt() * eps
            ) / alpha_bar_t.sqrt()

            sigma = eta * torch.sqrt(
                ((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))
                * (1.0 - alpha_bar_t / alpha_bar_prev)
            )

            direction = (
                1.0 - alpha_bar_prev - sigma.square()
            ).clamp(min=0).sqrt() * eps

            x = (
                alpha_bar_prev.sqrt() * x0_pred
                + direction
            )

            if eta > 0 and i < len(indices) - 1:
                noise = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator)
                x = x + sigma * noise

        if was_training:
            model.train()

        return x.clamp(-1.0, 1.0)


def ddpm_v2_loss(model, schedule, x0, y):
    return schedule.loss(model, x0, y)

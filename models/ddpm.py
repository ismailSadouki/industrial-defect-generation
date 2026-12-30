
"""
Conditional Denoising Diffusion Probabilistic Model (DDPM).

Image convention:
    x:     (B, 3, 64, 64), float32, normalized to [-1, 1]
    t:     (B,), integer diffusion timesteps
    y:     (B,), integer class labels in [0, num_classes - 1]

The U-Net predicts the noise epsilon:
    epsilon_hat = model(x_t, t, y)

The diffusion objective is:
    L = E_{x0, epsilon, t} [
        ||epsilon - epsilon_theta(x_t, t, y)||_2^2
    ]

where:
    x_t = sqrt(alpha_bar_t) * x_0
          + sqrt(1 - alpha_bar_t) * epsilon
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Diffusion schedule
# ============================================================

class DiffusionSchedule(nn.Module):
    """
    Stores the forward diffusion schedule.

    For T diffusion steps:

        beta_t       : (T,)
        alpha_t      : (T,)
        alpha_bar_t  : (T,)

    alpha_t = 1 - beta_t

    alpha_bar_t = product_{s=0}^{t} alpha_s

    q_sample generates x_t directly from x_0:

        x_t = sqrt(alpha_bar_t) * x_0
              + sqrt(1 - alpha_bar_t) * noise
    """

    def __init__(
        self,
        T: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: Optional[torch.device] = None,
    ):
        super().__init__()

        if T <= 0:
            raise ValueError("T must be positive.")

        if not (0.0 < beta_start < beta_end < 1.0):
            raise ValueError(
                "Require 0 < beta_start < beta_end < 1."
            )

        self.T = T

        betas = torch.linspace(
            beta_start,
            beta_end,
            T,
            dtype=torch.float32,
        )

        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

        if device is not None:
            self.to(device)

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Sample x_t from q(x_t | x_0).

        Args:
            x0:
                Clean images, shape (B, C, H, W).

            t:
                Integer timesteps, shape (B,).

            noise:
                Gaussian noise, same shape as x0.
                If None, standard Gaussian noise is sampled.

        Returns:
            Noisy images x_t, same shape as x0.
        """

        if x0.ndim != 4:
            raise ValueError("x0 must have shape (B, C, H, W).")

        batch_size = x0.shape[0]

        if t.shape != (batch_size,):
            raise ValueError("t must have shape (B,).")

        if t.dtype != torch.long:
            raise TypeError("t must have dtype torch.long.")

        if torch.any(t < 0) or torch.any(t >= self.T):
            raise ValueError("Timesteps are outside the valid range.")

        if noise is None:
            noise = torch.randn_like(x0)

        if noise.shape != x0.shape:
            raise ValueError("noise must have the same shape as x0.")

        if noise.device != x0.device:
            raise ValueError("noise and x0 must be on the same device.")

        # Keep schedule values on the image device.
        alpha_bars = self.alpha_bars.to(device=x0.device)

        alpha_bar_t = alpha_bars[t.to(x0.device)]

        # (B,) -> (B, 1, 1, 1)
        alpha_bar_t = alpha_bar_t.view(batch_size, 1, 1, 1)

        return (
            torch.sqrt(alpha_bar_t) * x0
            + torch.sqrt(1.0 - alpha_bar_t) * noise
        )


# ============================================================
# 2. Sinusoidal timestep embedding
# ============================================================

class SinusoidalTimeEmbedding(nn.Module):
    """
    Converts scalar timesteps into sinusoidal embeddings.

    Input:
        t: (B,)

    Output:
        embedding: (B, dim)

    For each frequency omega_i:

        embedding[2i]   = sin(t * omega_i)
        embedding[2i+1] = cos(t * omega_i)
    """

    def __init__(self, dim: int = 128):
        super().__init__()

        if dim <= 0 or dim % 2 != 0:
            raise ValueError("Embedding dimension must be positive and even.")

        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:

        if t.ndim != 1:
            raise ValueError("t must have shape (B,).")

        half_dim = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half_dim,
                device=t.device,
                dtype=torch.float32,
            )
            / half_dim
        )

        angles = t.float().unsqueeze(1) * frequencies.unsqueeze(0)

        embedding = torch.cat(
            [torch.sin(angles), torch.cos(angles)],
            dim=1,
        )

        return embedding


# ============================================================
# 3. Combined timestep and class conditioning
# ============================================================

class ConditionEmbedding(nn.Module):
    """
    Combines timestep and class information.

    Timestep path:
        t: (B,)
        SinusoidalTimeEmbedding: (B, 128)

    Class path:
        y: (B,)
        Embedding(6, 64): (B, 64)
        Linear(64, 128): (B, 128)

    Concatenation:
        (B, 128) + (B, 128) -> (B, 256)

    Conditioning MLP:
        (B, 256) -> (B, 512) -> (B, 512)
    """

    def __init__(
        self,
        num_classes: int = 6,
        time_dim: int = 128,
        class_emb_dim: int = 64,
        hidden_dim: int = 512,
    ):
        super().__init__()

        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        self.num_classes = num_classes
        self.time_dim = time_dim

        self.time_embedding = SinusoidalTimeEmbedding(time_dim)

        self.class_embedding = nn.Embedding(
            num_classes,
            class_emb_dim,
        )

        self.class_projection = nn.Linear(
            class_emb_dim,
            time_dim,
        )

        self.condition_mlp = nn.Sequential(
            nn.Linear(time_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        t: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:

        if t.ndim != 1 or y.ndim != 1:
            raise ValueError("t and y must both have shape (B,).")

        if t.shape != y.shape:
            raise ValueError("t and y must have the same shape.")

        if y.dtype != torch.long:
            raise TypeError("Class labels must have dtype torch.long.")

        if torch.any(y < 0) or torch.any(y >= self.num_classes):
            raise ValueError("Class label outside the valid range.")

        time_emb = self.time_embedding(t)
        class_emb = self.class_embedding(y)
        class_emb = self.class_projection(class_emb)

        combined = torch.cat(
            [time_emb, class_emb],
            dim=1,
        )

        return self.condition_mlp(combined)


# ============================================================
# 4. Residual block
# ============================================================

class ResBlock(nn.Module):
    """
    Residual block with timestep/class conditioning.

    Input:
        x:    (B, in_channels, H, W)
        temb: (B, time_dim)

    Output:
        (B, out_channels, H, W)

    Computation:

        h = Conv3x3(GN(x))

        h = h + Linear(temb)[:, :, None, None]

        h = Conv3x3(SiLU(GN(h)))

        output = h + residual_projection(x)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_dim: int = 512,
        groups: int = 8,
    ):
        super().__init__()

        if groups <= 0:
            raise ValueError("groups must be positive.")

        if in_channels % groups != 0:
            raise ValueError(
                "in_channels must be divisible by groups."
            )

        if out_channels % groups != 0:
            raise ValueError(
                "out_channels must be divisible by groups."
            )

        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        self.time_projection = nn.Linear(
            time_dim,
            out_channels,
        )

        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )

        if in_channels == out_channels:
            self.residual_projection = nn.Identity()
        else:
            self.residual_projection = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
            )

    def forward(
        self,
        x: torch.Tensor,
        temb: torch.Tensor,
    ) -> torch.Tensor:

        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)

        time_emb = self.time_projection(temb)
        time_emb = time_emb[:, :, None, None]

        h = h + time_emb

        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)

        return h + self.residual_projection(x)


# ============================================================
# 5. Downsampling and upsampling
# ============================================================

class Downsample(nn.Module):
    """
    Downsample spatial dimensions by a factor of two.

    (B, C, H, W) -> (B, C, H/2, W/2)
    """

    def __init__(self, channels: int):
        super().__init__()

        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=2,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """
    Upsample spatial dimensions by a factor of two.

    (B, C, H, W) -> (B, C, 2H, 2W)
    """

    def __init__(self, channels: int):
        super().__init__()

        self.conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = F.interpolate(
            x,
            scale_factor=2,
            mode="nearest",
        )

        return self.conv(x)


# ============================================================
# 6. Conditional U-Net
# ============================================================

class ConditionalUNet(nn.Module):
    """
    Conditional U-Net for predicting diffusion noise.

    Default configuration:
        input:  (B, 3, 64, 64)
        t:      (B,)
        y:      (B,)

        output: (B, 3, 64, 64)

    Architecture with base_channels = 64:

        Stem:
            (B, 3, 64, 64)
            -> (B, 64, 64, 64)

        Down 1:
            -> (B, 128, 32, 32)

        Down 2:
            -> (B, 256, 16, 16)

        Middle:
            -> (B, 256, 16, 16)

        Up 2:
            upsample -> (B, 256, 32, 32)
            concat skip -> (B, 384, 32, 32)
            ResBlock -> (B, 128, 32, 32)

        Up 1:
            upsample -> (B, 128, 64, 64)
            concat skip -> (B, 192, 64, 64)
            ResBlock -> (B, 64, 64, 64)

        Output:
            -> (B, 3, 64, 64)
    """

    def __init__(
        self,
        num_classes: int = 6,
        base_channels: int = 64,
        time_dim: int = 128,
        condition_dim: int = 512,
    ):
        super().__init__()

        if base_channels <= 0 or base_channels % 8 != 0:
            raise ValueError(
                "base_channels must be positive and divisible by 8."
            )

        self.num_classes = num_classes
        self.base_channels = base_channels

        # Time and class conditioning.
        self.condition_embedding = ConditionEmbedding(
            num_classes=num_classes,
            time_dim=time_dim,
            hidden_dim=condition_dim,
        )

        # Stem: (B, 3, 64, 64) -> (B, base, 64, 64)
        self.stem_conv = nn.Conv2d(
            3,
            base_channels,
            kernel_size=3,
            padding=1,
        )

        self.stem_block = ResBlock(
            base_channels,
            base_channels,
            time_dim=condition_dim,
        )

        # Down 1:
        # (B, base, 64, 64) -> (B, 2*base, 32, 32)
        self.down1_block = ResBlock(
            base_channels,
            base_channels * 2,
            time_dim=condition_dim,
        )

        self.down1_sample = Downsample(base_channels * 2)

        # Down 2:
        # (B, 2*base, 32, 32) -> (B, 4*base, 16, 16)
        self.down2_block = ResBlock(
            base_channels * 2,
            base_channels * 4,
            time_dim=condition_dim,
        )

        self.down2_sample = Downsample(base_channels * 4)

        # Middle:
        # (B, 4*base, 16, 16)
        self.middle_block1 = ResBlock(
            base_channels * 4,
            base_channels * 4,
            time_dim=condition_dim,
        )

        self.middle_block2 = ResBlock(
            base_channels * 4,
            base_channels * 4,
            time_dim=condition_dim,
        )

        # Up 2:
        # 4*base channels -> upsample at 32x32.
        self.up2_sample = Upsample(base_channels * 4)

        # Concatenate:
        # 4*base + 2*base = 6*base channels.
        self.up2_block = ResBlock(
            base_channels * 6,
            base_channels * 2,
            time_dim=condition_dim,
        )

        # Up 1:
        # 2*base channels -> upsample at 64x64.
        self.up1_sample = Upsample(base_channels * 2)

        # Concatenate:
        # 2*base + base = 3*base channels.
        self.up1_block = ResBlock(
            base_channels * 3,
            base_channels,
            time_dim=condition_dim,
        )

        self.output_norm = nn.GroupNorm(
            8,
            base_channels,
        )

        self.output_conv = nn.Conv2d(
            base_channels,
            3,
            kernel_size=3,
            padding=1,
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:

        if x.ndim != 4 or x.shape[1:] != (3, 64, 64):
            raise ValueError("x must have shape (B, 3, 64, 64).")

        batch_size = x.shape[0]

        if t.shape != (batch_size,):
            raise ValueError("t must have shape (B,).")

        if y.shape != (batch_size,):
            raise ValueError("y must have shape (B,).")

        # (B, 512)
        temb = self.condition_embedding(t, y)

        # Stem.
        h = self.stem_conv(x)
        stem_skip = self.stem_block(h, temb)
        # stem_skip: (B, base, 64, 64)

        # Down 1.
        h = self.down1_block(stem_skip, temb)
        h = self.down1_sample(h)
        # h: (B, 2*base, 32, 32)

        down1_skip = h

        # Down 2.
        h = self.down2_block(h, temb)
        h = self.down2_sample(h)
        # h: (B, 4*base, 16, 16)

        # Middle.
        h = self.middle_block1(h, temb)
        h = self.middle_block2(h, temb)

        # Up 2.
        h = self.up2_sample(h)
        # (B, 4*base, 32, 32)

        h = torch.cat(
            [h, down1_skip],
            dim=1,
        )
        # (B, 6*base, 32, 32)

        h = self.up2_block(h, temb)
        # (B, 2*base, 32, 32)

        # Up 1.
        h = self.up1_sample(h)
        # (B, 2*base, 64, 64)

        h = torch.cat(
            [h, stem_skip],
            dim=1,
        )
        # (B, 3*base, 64, 64)

        h = self.up1_block(h, temb)
        # (B, base, 64, 64)

        # Predict noise.
        h = self.output_norm(h)
        h = F.silu(h)

        return self.output_conv(h)


# ============================================================
# 7. Diffusion training loss
# ============================================================

def diffusion_loss(
    model: nn.Module,
    x0: torch.Tensor,
    y: torch.Tensor,
    schedule: DiffusionSchedule,
) -> torch.Tensor:
    """
    Compute the DDPM noise-prediction objective.

    1. Sample t ~ Uniform({0, ..., T-1}).
    2. Sample epsilon ~ N(0, I).
    3. Construct x_t using q_sample.
    4. Predict epsilon_theta(x_t, t, y).
    5. Minimize mean squared error.

    Shapes:
        x0:             (B, 3, 64, 64)
        y:              (B,)
        t:              (B,)
        noise:          (B, 3, 64, 64)
        predicted_noise:(B, 3, 64, 64)

    Returns:
        Scalar loss.
    """

    if x0.ndim != 4:
        raise ValueError("x0 must have shape (B, C, H, W).")

    batch_size = x0.shape[0]

    if y.shape != (batch_size,):
        raise ValueError("y must have shape (B,).")

    if y.dtype != torch.long:
        raise TypeError("y must have dtype torch.long.")

    y = y.to(x0.device)

    t = torch.randint(
        low=0,
        high=schedule.T,
        size=(batch_size,),
        device=x0.device,
        dtype=torch.long,
    )

    noise = torch.randn_like(x0)

    x_t = schedule.q_sample(
        x0=x0,
        t=t,
        noise=noise,
    )

    predicted_noise = model(
        x_t,
        t,
        y,
    )

    if predicted_noise.shape != noise.shape:
        raise ValueError(
            "Model prediction and target noise must have identical shapes."
        )

    return F.mse_loss(
        predicted_noise,
        noise,
        reduction="mean",
    )


# ============================================================
# 8. Exponential moving average
# ============================================================

class EMA:
    """
    Exponential Moving Average of model parameters.

    Update rule:

        theta_ema = decay * theta_ema
                    + (1 - decay) * theta

    Typical decay:
        0.999

    The EMA parameters can be temporarily copied into a model
    for sampling, then the original parameters restored.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
    ):
        if not (0.0 <= decay < 1.0):
            raise ValueError("decay must be in [0, 1).")

        self.decay = decay

        self.shadow: Dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

        self.collected_params: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update the EMA parameters from the current model."""

        for name, param in model.named_parameters():

            if not param.requires_grad:
                continue

            if name not in self.shadow:
                raise ValueError(
                    "Model parameters do not match EMA parameters."
                )

            self.shadow[name].mul_(self.decay)
            self.shadow[name].add_(
                param.detach(),
                alpha=1.0 - self.decay,
            )

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Copy EMA parameters into the model."""

        for name, param in model.named_parameters():

            if not param.requires_grad:
                continue

            param.copy_(
                self.shadow[name].to(
                    device=param.device,
                    dtype=param.dtype,
                )
            )

    @torch.no_grad()
    def store(self, model: nn.Module) -> None:
        """Save the model's current trainable parameters."""

        self.collected_params = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        """Restore parameters saved by store()."""

        if self.collected_params is None:
            raise RuntimeError(
                "Call store(model) before restore(model)."
            )

        for name, param in model.named_parameters():

            if not param.requires_grad:
                continue

            param.copy_(
                self.collected_params[name].to(
                    device=param.device,
                    dtype=param.dtype,
                )
            )

        self.collected_params = None

    def state_dict(self) -> dict:
        """Return EMA state for checkpoint serialization."""

        return {
            "decay": self.decay,
            "shadow": {
                name: tensor.detach().clone()
                for name, tensor in self.shadow.items()
            },
        }

    def load_state_dict(self, state: dict) -> None:
        """Load EMA state from a checkpoint."""

        if "decay" not in state or "shadow" not in state:
            raise ValueError("Invalid EMA state dictionary.")

        self.decay = float(state["decay"])

        self.shadow = {
            name: tensor.detach().clone()
            for name, tensor in state["shadow"].items()
        }

        self.collected_params = None


# ============================================================
# 9. DDIM timestep construction
# ============================================================

def make_ddim_timesteps(
    T: int,
    steps: int,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Construct a descending sequence of DDIM timesteps.

    Example:
        T = 1000
        steps = 4

        approximately:
            [999, 666, 333, 0]

    Returns:
        Long tensor of shape (steps,).
    """

    if T <= 0:
        raise ValueError("T must be positive.")

    if steps <= 0 or steps > T:
        raise ValueError("steps must satisfy 1 <= steps <= T.")
    if device is None:
        device = torch.device("cpu")
    timesteps = torch.linspace(
        T - 1,
        0,
        steps,
        device=device,
    ).round().long()

    if timesteps.unique().numel() != steps:
        raise RuntimeError("DDIM timesteps are not unique.")

    return timesteps


# ============================================================
# 10. One deterministic DDIM reverse step
# ============================================================

def ddim_step(
    x_t: torch.Tensor,
    predicted_noise: torch.Tensor,
    alpha_bar_t: torch.Tensor,
    alpha_bar_s: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Perform one deterministic DDIM step (eta = 0).

    Given x_t and predicted epsilon:

        x0_pred =
            (x_t - sqrt(1 - alpha_bar_t) * epsilon)
            / sqrt(alpha_bar_t)

        x_s =
            sqrt(alpha_bar_s) * x0_pred
            + sqrt(1 - alpha_bar_s) * epsilon

    alpha_bar_t and alpha_bar_s may be scalars or shape (B,).

    Returns:
        x_s:
            Images at the previous timestep.

        x0_pred:
            Estimated clean images.

    For the final reverse step, alpha_bar_s = 1,
    so x_s = x0_pred.
    """

    if x_t.shape != predicted_noise.shape:
        raise ValueError(
            "x_t and predicted_noise must have identical shapes."
        )

    if x_t.ndim != 4:
        raise ValueError("x_t must have shape (B, C, H, W).")

    batch_size = x_t.shape[0]

    def prepare_alpha(
        alpha: torch.Tensor,
        name: str,
    ) -> torch.Tensor:

        alpha = torch.as_tensor(
            alpha,
            device=x_t.device,
            dtype=x_t.dtype,
        )

        if torch.any(alpha <= 0) or torch.any(alpha > 1):
            raise ValueError(
                name + " must have values in (0, 1]."
            )

        if alpha.ndim == 0:
            return alpha.view(1, 1, 1, 1)

        if alpha.shape == (batch_size,):
            return alpha.view(batch_size, 1, 1, 1)

        raise ValueError(
            name + " must be a scalar or have shape (B,)."
        )

    alpha_t = prepare_alpha(
        alpha_bar_t,
        "alpha_bar_t",
    )

    alpha_s = prepare_alpha(
        alpha_bar_s,
        "alpha_bar_s",
    )

    x0_pred = (
        x_t - torch.sqrt(1.0 - alpha_t) * predicted_noise
    ) / torch.sqrt(alpha_t)


    x_s = (
        torch.sqrt(alpha_s) * x0_pred
        + torch.sqrt(1.0 - alpha_s) * predicted_noise
    )

    return x_s, x0_pred


# ============================================================
# 11. Complete DDIM sampler
# ============================================================

@torch.no_grad()
def ddim_sample(
    model: nn.Module,
    y: torch.Tensor,
    schedule: DiffusionSchedule,
    steps: int = 50,
    ema: Optional[EMA] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Generate images using deterministic DDIM sampling.

    Args:
        model:
            Trained ConditionalUNet.

        y:
            Class labels, shape (B,), dtype long.

        schedule:
            Diffusion schedule with T timesteps.

        steps:
            Number of DDIM reverse steps.

        ema:
            Optional EMA parameter set.

        seed:
            Optional random seed for deterministic generation.

    Returns:
        Generated images with shape (B, 3, 64, 64).

        Values are not clamped here. Clamp to [-1, 1] when
        converting generated tensors to image files.
    """

    if y.ndim != 1:
        raise ValueError("y must have shape (B,).")

    if y.numel() == 0:
        raise ValueError("y cannot be empty.")

    if y.dtype != torch.long:
        raise TypeError("y must have dtype torch.long.")

    if torch.any(y < 0) or torch.any(y >= model.num_classes):
        raise ValueError("Class label outside the valid range.")

    if steps <= 0 or steps > schedule.T:
        raise ValueError("Invalid number of DDIM steps.")

    try:
        device = next(model.parameters()).device
    except StopIteration:
        raise ValueError("Model has no parameters.")

    y = y.to(device)

    batch_size = y.shape[0]

    # Keep a device-local schedule without mutating the original.
    alpha_bars = schedule.alpha_bars.to(device)

    timesteps = make_ddim_timesteps(
        schedule.T,
        steps,
        device=device,
    )

    # Generator provides reproducibility.
    generator = torch.Generator(device=device)

    if seed is not None:
        generator.manual_seed(seed)

    x = torch.randn(
        (batch_size, 3, 64, 64),
        device=device,
        generator=generator,
    )

    was_training = model.training

    ema_stored = False

    try:
        if ema is not None:
            ema.store(model)
            ema_stored = True
            ema.copy_to(model)

        model.eval()

        for i, t in enumerate(timesteps):

            t_batch = torch.full(
                (batch_size,),
                int(t.item()),
                device=device,
                dtype=torch.long,
            )

            predicted_noise = model(
                x,
                t_batch,
                y,
            )

            alpha_bar_t = alpha_bars[t]

            if i + 1 < len(timesteps):
                s = timesteps[i + 1]
                alpha_bar_s = alpha_bars[s]
            else:
                # Final step: alpha_bar_s = 1.
                alpha_bar_s = torch.ones(
                    (),
                    device=device,
                    dtype=alpha_bars.dtype,
                )

            x, _ = ddim_step(
                x_t=x,
                predicted_noise=predicted_noise,
                alpha_bar_t=alpha_bar_t,
                alpha_bar_s=alpha_bar_s,
            )

        return x

    finally:
        if ema is not None and ema_stored:
            ema.restore(model)

        model.train(was_training)

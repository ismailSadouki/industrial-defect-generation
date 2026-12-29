import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalEncoder(nn.Module):
    def __init__(self, num_classes=6, latent_dim=128):
        super().__init__()

        self.num_classes = num_classes
        self.latent_dim = latent_dim

        self.conv = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fc = nn.Sequential(
            nn.Linear(256 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
        )

        self.fc_mu = nn.Linear(1024, latent_dim)
        self.fc_logvar = nn.Linear(1024, latent_dim)

    def forward(self, x, y):
        batch_size = x.size(0)

        y_onehot = F.one_hot(
            y.to(device=x.device, dtype=torch.long),
            num_classes=self.num_classes,
        ).to(dtype=x.dtype)

        y_map = y_onehot.view(batch_size, self.num_classes, 1, 1)
        y_map = y_map.expand(
            batch_size, self.num_classes, x.size(2), x.size(3)
        )

        x = torch.cat([x, y_map], dim=1)
        x = self.conv(x)
        x = torch.flatten(x, start_dim=1)
        x = self.fc(x)

        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu, logvar



class ConditionalDecoder(nn.Module):
    def __init__(self, num_classes=6, latent_dim=128, embedding_dim=64):
        super().__init__()

        self.label_embedding = nn.Embedding(num_classes, embedding_dim)

        self.fc = nn.Sequential(
            nn.Linear(latent_dim + embedding_dim, 256 * 4 * 4),
            nn.ReLU(inplace=True),
        )

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z, y):
        y = y.to(device=z.device, dtype=torch.long)

        y_embedding = self.label_embedding(y)
        z = torch.cat([z, y_embedding], dim=1)

        x = self.fc(z)
        x = x.view(-1, 256, 4, 4)
        x = self.deconv(x)

        return x



def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + std * eps


class ConditionalVAE(nn.Module):
    def __init__(self, num_classes=6, latent_dim=128):
        super().__init__()

        self.encoder = ConditionalEncoder(
            num_classes=num_classes,
            latent_dim=latent_dim,
        )

        self.decoder = ConditionalDecoder(
            num_classes=num_classes,
            latent_dim=latent_dim,
        )

        self.latent_dim = latent_dim
        self.num_classes = num_classes

    def forward(self, x, y):
        mu, logvar = self.encoder(x, y)
        z = reparameterize(mu, logvar)
        x_hat = self.decoder(z, y)

        return x_hat, mu, logvar



def kl_divergence(mu, logvar):
    """
    Compute KL(q(z|x,y) || p(z)) for each sample.

    Args:
        mu:     (B, latent_dim)
        logvar: (B, latent_dim)

    Returns:
        kl:     (B,)
    """
    kl = -0.5 * (
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return kl.sum(dim=1)


def reconstruction_loss(x_hat, x):
    """
    Sum squared reconstruction error over C, H, W.

    Args:
        x_hat: (B, C, H, W)
        x:     (B, C, H, W)

    Returns:
        recon: (B,)
    """
    squared_error = F.mse_loss(
        x_hat, x, reduction="none"
    )

    return squared_error.sum(dim=(1, 2, 3))


def vae_loss(x_hat, x, mu, logvar, beta=1.0):
    """
    Compute the beta-VAE objective.

    Returns:
        loss:  scalar
        recon: scalar
        kl:    scalar
    """
    recon_per_sample = reconstruction_loss(x_hat, x)
    kl_per_sample = kl_divergence(mu, logvar)

    recon = recon_per_sample.mean()
    kl = kl_per_sample.mean()

    loss = recon + beta * kl

    return loss, recon, kl
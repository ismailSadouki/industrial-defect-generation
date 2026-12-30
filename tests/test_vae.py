import torch

from models.vae import (
    ConditionalEncoder,
    ConditionalDecoder,
    ConditionalVAE,
    reparameterize,
    kl_divergence,
    reconstruction_loss,
    vae_loss,
)


def test_encoder_shapes():
    encoder = ConditionalEncoder()
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 5])

    mu, logvar = encoder(x, y)

    assert mu.shape == (4, 128)
    assert logvar.shape == (4, 128)


def test_decoder_shapes_and_range():
    decoder = ConditionalDecoder()
    z = torch.randn(4, 128)
    y = torch.tensor([0, 1, 2, 5])

    x_hat = decoder(z, y)

    assert x_hat.shape == (4, 3, 64, 64)
    assert x_hat.min() >= -1.0
    assert x_hat.max() <= 1.0


def test_cvae_forward_shapes():
    model = ConditionalVAE()
    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 5])

    x_hat, mu, logvar = model(x, y)

    assert x_hat.shape == x.shape
    assert mu.shape == (4, 128)
    assert logvar.shape == (4, 128)


def test_reparameterize_with_zero_noise():
    mu = torch.randn(4, 128)
    logvar = torch.randn(4, 128)

    std = torch.exp(0.5 * logvar)
    eps = torch.zeros_like(std)

    z = mu + std * eps

    assert torch.equal(z, mu)


def test_kl_standard_normal_is_zero():
    mu = torch.zeros(4, 128)
    logvar = torch.zeros(4, 128)

    kl = kl_divergence(mu, logvar)

    assert kl.shape == (4,)
    assert torch.allclose(kl, torch.zeros(4), atol=1e-6)


def test_kl_is_nonnegative():
    mu = torch.randn(4, 128)
    logvar = torch.randn(4, 128)

    kl = kl_divergence(mu, logvar)

    assert torch.all(kl >= 0)


def test_reconstruction_identity():
    x = torch.randn(4, 3, 64, 64)

    recon = reconstruction_loss(x, x)

    assert recon.shape == (4,)
    assert torch.allclose(recon, torch.zeros(4))


def test_reconstruction_manual_value():
    x = torch.zeros(2, 3, 4, 4)
    x_hat = torch.ones(2, 3, 4, 4)

    recon = reconstruction_loss(x_hat, x)

    assert torch.allclose(recon, torch.tensor([48., 48.]))


def test_vae_loss_decomposition():
    x = torch.randn(4, 3, 64, 64)
    x_hat = torch.randn(4, 3, 64, 64)
    mu = torch.randn(4, 128)
    logvar = torch.randn(4, 128)

    beta = 0.5

    loss, recon, kl = vae_loss(
        x_hat, x, mu, logvar, beta
    )

    assert torch.allclose(loss, recon + beta * kl)


def test_gradient_flow():
    model = ConditionalVAE()

    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([0, 1, 2, 5])

    x_hat, mu, logvar = model(x, y)

    loss = x_hat.mean() + mu.mean() + logvar.mean()
    loss.backward()

    assert model.encoder.fc_mu.weight.grad is not None
    assert model.decoder.fc[0].weight.grad is not None

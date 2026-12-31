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


def test_reparameterize_with_fixed_noise(monkeypatch):
    mu = torch.randn(4, 128)
    logvar = torch.randn(4, 128)
    eps = torch.full_like(mu, 0.5)

    monkeypatch.setattr(torch, "randn_like", lambda x: eps)

    z = reparameterize(mu, logvar)
    expected = mu + torch.exp(0.5 * logvar) * eps

    assert torch.allclose(z, expected)


def test_tiny_batch_overfit():
    torch.manual_seed(42)

    model = ConditionalVAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.rand(32, 3, 64, 64) * 2 - 1
    y = torch.arange(32) % 6

    model.train()

    with torch.no_grad():
        x_hat, _, _ = model(x, y)
        initial_recon = reconstruction_loss(x_hat, x).mean().item()

    for _ in range(150):
        optimizer.zero_grad()

        x_hat, mu, logvar = model(x, y)
        loss, _, _ = vae_loss(x_hat, x, mu, logvar, beta=0.0)

        loss.backward()
        optimizer.step()

    with torch.no_grad():
        x_hat, _, _ = model(x, y)
        final_recon = reconstruction_loss(x_hat, x).mean().item()

    assert final_recon <= initial_recon * 0.5


def test_checkpoint_save_load_and_conditional_generation(tmp_path):
    from models.vae_generator import VAEGenerator

    torch.manual_seed(42)

    model = ConditionalVAE()
    checkpoint_path = tmp_path / "vae_test.pt"

    checkpoint = {
        "model": model.state_dict(),
        "config": {
            "model": {
                "num_classes": 6,
                "latent_dim": 128,
            }
        },
    }

    torch.save(checkpoint, checkpoint_path)

    generator = VAEGenerator(checkpoint_path, device="cpu")

    X1, Y1 = generator.generate(range(6), n_per_label=2, seed=42)
    X2, Y2 = generator.generate(range(6), n_per_label=2, seed=42)

    assert X1.shape == (12, 3, 64, 64)
    assert Y1.shape == (12,)
    assert Y1.dtype == torch.long
    assert torch.equal(Y1, Y2)
    assert torch.allclose(X1, X2)
    assert torch.all((X1 >= -1) & (X1 <= 1))

    assert torch.equal(
        torch.bincount(Y1, minlength=6),
        torch.full((6,), 2),
    )

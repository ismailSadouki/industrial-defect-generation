

import torch
import torch.nn as nn
import pytest
from models.ddpm import (
    EMA,
    DiffusionSchedule,
    SinusoidalTimeEmbedding,
    ConditionEmbedding,
    ResBlock,
    Downsample,
    Upsample,
    ConditionalUNet,
    ddim_sample,
    ddim_step,
    diffusion_loss,
    make_ddim_timesteps,
)

def test_schedule_shapes_and_validity():
    schedule = DiffusionSchedule(T=1000)

    assert schedule.betas.shape == (1000,)
    assert schedule.alphas.shape == (1000,)
    assert schedule.alpha_bars.shape == (1000,)

    assert torch.all(schedule.betas > 0)
    assert torch.all(schedule.betas < 1)

    assert torch.all(schedule.alphas > 0)
    assert torch.all(schedule.alphas < 1)

    assert torch.all(schedule.alpha_bars > 0)
    assert torch.all(schedule.alpha_bars <= 1)

    # alpha_bar must decrease as t increases.
    assert torch.all(schedule.alpha_bars[1:] < schedule.alpha_bars[:-1])


def test_q_sample_matches_closed_form():
    torch.manual_seed(42)

    schedule = DiffusionSchedule(T=1000)

    x0 = torch.randn(4, 3, 64, 64)
    noise = torch.randn_like(x0)
    t = torch.tensor([0, 100, 500, 999])

    actual = schedule.q_sample(x0, t, noise)

    alpha_bar = schedule.alpha_bars[t].view(4, 1, 1, 1)

    expected = (
        torch.sqrt(alpha_bar) * x0
        + torch.sqrt(1.0 - alpha_bar) * noise
    )

    assert torch.allclose(actual, expected, atol=1e-6)


def test_q_sample_preserves_shape_and_broadcasts():
    schedule = DiffusionSchedule(T=1000)

    x0 = torch.randn(8, 3, 64, 64)
    noise = torch.randn_like(x0)

    # Different timestep for each image.
    t = torch.tensor([0, 10, 50, 100, 200, 400, 700, 999])

    xt = schedule.q_sample(x0, t, noise)

    assert xt.shape == x0.shape
    assert torch.isfinite(xt).all()



def test_q_sample_at_first_timestep_is_close_to_x0():
    torch.manual_seed(42)

    schedule = DiffusionSchedule(T=1000)

    x0 = torch.randn(4, 3, 64, 64)
    noise = torch.randn_like(x0)
    t = torch.zeros(4, dtype=torch.long)

    xt = schedule.q_sample(x0, t, noise)

    # The difference should be small on average.
    rmse = torch.sqrt(torch.mean((xt - x0) ** 2))

    assert rmse.item() < 0.02




def test_q_sample_monte_carlo_mean_and_variance():
    torch.manual_seed(42)

    schedule = DiffusionSchedule(T=1000)

    n_samples = 20_000
    timestep = 500

    # One scalar observation per independent sample.
    x0 = torch.zeros(n_samples, 1, 1, 1)
    noise = torch.randn_like(x0)

    t = torch.full(
        (n_samples,),
        timestep,
        dtype=torch.long,
    )

    xt = schedule.q_sample(x0, t, noise)

    empirical_mean = xt.mean()
    empirical_variance = xt.var(unbiased=False)

    alpha_bar_t = schedule.alpha_bars[timestep]

    theoretical_mean = torch.tensor(0.0)
    theoretical_variance = 1.0 - alpha_bar_t

    print("Empirical mean:", empirical_mean.item())
    print("Theoretical mean:", theoretical_mean.item())

    print("Empirical variance:", empirical_variance.item())
    print("Theoretical variance:", theoretical_variance.item())

    assert abs(empirical_mean.item()) < 0.02

    assert abs(
        empirical_variance.item() - theoretical_variance.item()
    ) < 0.03




from models.ddpm import SinusoidalTimeEmbedding


def test_time_embedding_shape():
    embedding = SinusoidalTimeEmbedding(dim=128)

    t = torch.tensor([0, 10, 100, 500, 999])

    result = embedding(t)

    assert result.shape == (5, 128)
    assert torch.isfinite(result).all()


def test_time_embedding_is_deterministic():
    embedding = SinusoidalTimeEmbedding(dim=128)

    t = torch.tensor([10, 100, 500])

    first = embedding(t)
    second = embedding(t)

    assert torch.equal(first, second)


def test_different_timesteps_have_different_embeddings():
    embedding = SinusoidalTimeEmbedding(dim=128)

    t = torch.tensor([0, 100, 500, 999])

    result = embedding(t)

    assert not torch.allclose(result[0], result[1])
    assert not torch.allclose(result[1], result[2])
    assert not torch.allclose(result[2], result[3])


def test_time_embedding_rejects_odd_dimension():
    try:
        SinusoidalTimeEmbedding(dim=127)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for odd dimension")



from models.ddpm import ConditionEmbedding


def test_condition_embedding_shape():
    condition = ConditionEmbedding()

    t = torch.tensor([0, 100, 500, 999])
    y = torch.tensor([0, 1, 2, 5])

    result = condition(t, y)

    assert result.shape == (4, 512)
    assert torch.isfinite(result).all()


def test_class_condition_changes_output():
    torch.manual_seed(42)

    condition = ConditionEmbedding()
    condition.eval()

    t = torch.tensor([500, 500])

    y = torch.tensor([0, 3])

    result = condition(t, y)

    assert not torch.allclose(result[0], result[1])


def test_condition_embedding_is_deterministic():
    condition = ConditionEmbedding()
    condition.eval()

    t = torch.tensor([100, 500])
    y = torch.tensor([1, 4])

    first = condition(t, y)
    second = condition(t, y)

    assert torch.equal(first, second)


def test_condition_embedding_receives_class_gradients():
    condition = ConditionEmbedding()

    t = torch.tensor([100, 500])
    y = torch.tensor([1, 4])

    result = condition(t, y)
    loss = result.square().mean()

    loss.backward()

    assert condition.class_embedding.weight.grad is not None
    assert condition.class_projection.weight.grad is not None



from models.ddpm import ResBlock


def test_resblock_preserves_shape():
    block = ResBlock(
        in_channels=64,
        out_channels=64,
        time_dim=512,
    )

    x = torch.randn(4, 64, 32, 32)
    temb = torch.randn(4, 512)

    output = block(x, temb)

    assert output.shape == (4, 64, 32, 32)


def test_resblock_channel_projection():
    block = ResBlock(
        in_channels=128,
        out_channels=256,
        time_dim=512,
    )

    x = torch.randn(4, 128, 32, 32)
    temb = torch.randn(4, 512)

    output = block(x, temb)

    assert output.shape == (4, 256, 32, 32)


def test_resblock_receives_condition_gradients():
    block = ResBlock(64, 64, time_dim=512)

    x = torch.randn(2, 64, 16, 16)
    temb = torch.randn(2, 512, requires_grad=True)

    output = block(x, temb)
    loss = output.mean()
    loss.backward()

    assert temb.grad is not None
    assert torch.isfinite(temb.grad).all()
    assert temb.grad.abs().sum() > 0


def test_resblock_rejects_invalid_group_channels():
    try:
        ResBlock(63, 64, time_dim=512)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")
from models.ddpm import Downsample, Upsample


def test_downsample_halves_spatial_dimensions():
    layer = Downsample(128)
    x = torch.randn(4, 128, 64, 64)

    output = layer(x)

    assert output.shape == (4, 128, 32, 32)


def test_upsample_doubles_spatial_dimensions():
    layer = Upsample(128)
    x = torch.randn(4, 128, 32, 32)

    output = layer(x)

    assert output.shape == (4, 128, 64, 64)




from models.ddpm import ConditionalUNet


def test_unet_output_shape():
    model = ConditionalUNet()

    x = torch.randn(2, 3, 64, 64)
    t = torch.randint(0, 1000, (2,))
    y = torch.tensor([0, 3])

    output = model(x, t, y)

    assert output.shape == (2, 3, 64, 64)
def test_unet_stem_supports_different_classes():
    model = ConditionalUNet()

    x = torch.randn(2, 3, 64, 64)
    t = torch.tensor([100, 500])
    y = torch.tensor([1, 4])

    output = model(x, t, y)

    assert torch.isfinite(output).all()


def test_unet_stem_receives_gradients():
    model = ConditionalUNet()

    x = torch.randn(2, 3, 64, 64)
    t = torch.randint(0, 1000, (2,))
    y = torch.tensor([1, 2])

    output = model(x, t, y)
    loss = output.mean()
    loss.backward()

    assert model.stem_conv.weight.grad is not None
    assert model.condition_embedding.class_embedding.weight.grad is not None



def test_diffusion_loss_is_finite_scalar():
    model = ConditionalUNet()
    schedule = DiffusionSchedule(T=1000)

    x0 = torch.randn(2, 3, 64, 64)
    y = torch.tensor([0, 3])

    loss = diffusion_loss(model, x0, y, schedule)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_diffusion_loss_backpropagates():
    model = ConditionalUNet()
    schedule = DiffusionSchedule(T=1000)

    x0 = torch.randn(2, 3, 64, 64)
    y = torch.tensor([0, 3])

    loss = diffusion_loss(model, x0, y, schedule)
    loss.backward()

    # At least one parameter must receive a nonzero gradient.
    gradients = [
        p.grad for p in model.parameters()
        if p.grad is not None
    ]

    assert len(gradients) > 0
    assert any(torch.any(g != 0) for g in gradients)



def test_diffusion_loss_backpropagates_through_conditioning():
    model = ConditionalUNet()
    schedule = DiffusionSchedule(T=1000)

    x0 = torch.randn(2, 3, 64, 64)
    y = torch.tensor([0, 3])

    loss = diffusion_loss(model, x0, y, schedule)
    loss.backward()

    # Class embedding must receive gradients
    class_grad = model.condition_embedding.class_embedding.weight.grad
    assert class_grad is not None
    assert torch.isfinite(class_grad).all()
    assert class_grad.abs().sum() > 0

    # Timestep embedding pathway must receive gradients
    time_grad = model.condition_embedding.class_projection.weight.grad
    assert time_grad is not None
    assert torch.isfinite(time_grad).all()
    assert time_grad.abs().sum() > 0
def test_ema_initializes_from_model():
    model = ConditionalUNet()
    ema = EMA(model)

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert torch.equal(ema.shadow[name], param)


def test_ema_update_moves_toward_new_parameters():
    model = nn.Linear(2, 2, bias=False)

    with torch.no_grad():
        model.weight.fill_(0.0)

    ema = EMA(model, decay=0.9)

    with torch.no_grad():
        model.weight.fill_(10.0)

    ema.update(model)

    expected = torch.full_like(model.weight, 1.0)
    assert torch.allclose(ema.shadow["weight"], expected)

def test_ema_copy_to_model():
    model = nn.Linear(2, 2, bias=False)
    ema = EMA(model, decay=0.9)

    ema.shadow["weight"].fill_(5.0)
    ema.copy_to(model)

    assert torch.allclose(
        model.weight,
        torch.full_like(model.weight, 5.0),
    )



def test_ema_store_and_restore():
    model = nn.Linear(2, 2, bias=False)

    with torch.no_grad():
        model.weight.fill_(3.0)

    ema = EMA(model, decay=0.9)
    ema.shadow["weight"].fill_(7.0)

    ema.store(model)
    ema.copy_to(model)

    assert torch.allclose(
        model.weight,
        torch.full_like(model.weight, 7.0),
    )

    ema.restore(model)

    assert torch.allclose(
        model.weight,
        torch.full_like(model.weight, 3.0),
    )



def test_ddim_timesteps_shape_and_endpoints():
    timesteps = make_ddim_timesteps(T=1000, steps=50)

    assert timesteps.shape == (50,)
    assert timesteps[0].item() == 999
    assert timesteps[-1].item() == 0


def test_ddim_timesteps_are_strictly_decreasing():
    timesteps = make_ddim_timesteps(T=1000, steps=50)

    assert torch.all(timesteps[:-1] > timesteps[1:])


def test_ddim_timesteps_are_unique():
    timesteps = make_ddim_timesteps(T=1000, steps=50)

    assert torch.unique(timesteps).numel() == 50


def test_ddim_timesteps_reject_invalid_steps():
    with pytest.raises(ValueError):
        make_ddim_timesteps(T=1000, steps=0)

    with pytest.raises(ValueError):
        make_ddim_timesteps(T=1000, steps=1001)


def test_ddim_step_preserves_shapes():
    x_t = torch.randn(4, 3, 64, 64)
    noise = torch.randn_like(x_t)

    x_s, x0_pred = ddim_step(
        x_t, noise, alpha_bar_t=0.8, alpha_bar_s=0.9
    )

    assert x_s.shape == x_t.shape
    assert x0_pred.shape == x_t.shape


def test_ddim_final_step_returns_predicted_x0():
    x_t = torch.randn(2, 3, 64, 64)
    noise = torch.randn_like(x_t)

    _, x0_pred = ddim_step(
        x_t, noise, alpha_bar_t=0.5, alpha_bar_s=1.0
    )

    x_s, _ = ddim_step(
        x_t, noise, alpha_bar_t=0.5, alpha_bar_s=1.0
    )

    assert torch.allclose(x_s, x0_pred)


def test_ddim_step_supports_batch_alpha_bars():
    x_t = torch.randn(4, 3, 8, 8)
    noise = torch.randn_like(x_t)

    alpha_t = torch.tensor([0.9, 0.8, 0.7, 0.6])
    alpha_s = torch.tensor([0.95, 0.9, 0.8, 0.7])

    x_s, x0_pred = ddim_step(x_t, noise, alpha_t, alpha_s)

    assert x_s.shape == x_t.shape
    assert x0_pred.shape == x_t.shape


def test_ddim_step_rejects_invalid_alpha_bar():
    x_t = torch.randn(2, 3, 8, 8)
    noise = torch.randn_like(x_t)

    with pytest.raises(ValueError):
        ddim_step(x_t, noise, alpha_bar_t=0.0, alpha_bar_s=0.9)


def test_ddim_sample_output_shape():
    model = ConditionalUNet(base_channels=32)
    schedule = DiffusionSchedule(T=1000)

    y = torch.tensor([0, 1], dtype=torch.long)

    samples = ddim_sample(
        model, y, schedule, steps=5, seed=42
    )

    assert samples.shape == (2, 3, 64, 64)
    assert torch.isfinite(samples).all()


def test_ddim_sample_is_deterministic():
    model = ConditionalUNet(base_channels=32)
    schedule = DiffusionSchedule(T=1000)

    y = torch.tensor([2], dtype=torch.long)

    samples1 = ddim_sample(
        model, y, schedule, steps=5, seed=123
    )
    samples2 = ddim_sample(
        model, y, schedule, steps=5, seed=123
    )

    assert torch.allclose(samples1, samples2)


def test_ddim_sample_supports_ema():
    model = ConditionalUNet(base_channels=32)
    schedule = DiffusionSchedule(T=1000)
    ema = EMA(model)

    original = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
    }

    y = torch.tensor([0], dtype=torch.long)

    ddim_sample(
        model, y, schedule, steps=3, ema=ema, seed=42
    )

    for name, param in model.named_parameters():
        assert torch.equal(param, original[name])


def test_ddim_sample_rejects_invalid_labels():
    model = ConditionalUNet(base_channels=32)
    schedule = DiffusionSchedule(T=1000)

    y = torch.tensor([6], dtype=torch.long)

    with pytest.raises(ValueError):
        ddim_sample(model, y, schedule, steps=5)


def test_ddpm_tiny_overfit():
    torch.manual_seed(42)

    model = ConditionalUNet(base_channels=32)
    schedule = DiffusionSchedule(T=1000)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Fixed tiny dataset: 16 images, 6 possible classes.
    x0 = torch.randn(16, 3, 64, 64).clamp(-1, 1)
    y = torch.arange(16, dtype=torch.long) % 6

    # Fixed evaluation noise and timesteps.
    eval_t = torch.randint(0, schedule.T, (16,))
    eval_noise = torch.randn_like(x0)

    def evaluate_loss():
        model.eval()
        with torch.no_grad():
            xt = schedule.q_sample(x0, eval_t, eval_noise)
            pred = model(xt, eval_t, y)
            loss = torch.nn.functional.mse_loss(pred, eval_noise)
        model.train()
        return loss.item()

    initial_loss = evaluate_loss()

    model.train()
    for _ in range(300):
        optimizer.zero_grad(set_to_none=True)

        loss = diffusion_loss(model, x0, y, schedule)
        loss.backward()
        optimizer.step()

    final_loss = evaluate_loss()

    assert final_loss <= 0.5 * initial_loss, (
        "Tiny overfit failed: "
        f"initial={initial_loss:.4f}, final={final_loss:.4f}"
    )


def test_ddim_conditional_generation_all_classes():
    torch.manual_seed(42)

    model = ConditionalUNet(base_channels=32)
    schedule = DiffusionSchedule(T=1000)

    labels = torch.arange(6, dtype=torch.long)

    samples = ddim_sample(
        model=model,
        y=labels,
        schedule=schedule,
        steps=5,
        seed=42,
    )

    assert samples.shape == (6, 3, 64, 64)
    assert torch.isfinite(samples).all()


def test_ddpm_save_load_reproduces_predictions(tmp_path):
    torch.manual_seed(42)

    model = ConditionalUNet(base_channels=32)
    model.eval()

    x = torch.randn(2, 3, 64, 64)
    t = torch.tensor([100, 500], dtype=torch.long)
    y = torch.tensor([0, 3], dtype=torch.long)

    with torch.no_grad():
        original_output = model(x, t, y)

    checkpoint_path = tmp_path / "ddpm_test.pt"

    torch.save(
        {"model": model.state_dict()},
        checkpoint_path,
    )

    restored_model = ConditionalUNet(base_channels=32)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    restored_model.load_state_dict(checkpoint["model"], strict=True)
    restored_model.eval()

    with torch.no_grad():
        restored_output = restored_model(x, t, y)

    assert torch.allclose(original_output, restored_output)
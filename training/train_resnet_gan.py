"""Train a conditional ResNet GAN with projection discriminator."""

import argparse
import copy
import json
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from common.core import get_device, load_checkpoint, save_checkpoint, seed_everything
from data_pipeline.loaders import create_dataloader
from models.resnet_gan import (
    ConditionalResNetGenerator,
    ProjectionDiscriminator,
    diff_augment,
)


CLASSES = [
    "No Defect",
    "Spaghetti",
    "Stringing",
    "Warping",
    "Layer Shifting",
    "Under Extrusion",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/resnet_gan.yaml")
    parser.add_argument("--size", type=int, choices=[20, 100], required=True)
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def update_ema(ema_model, model, decay):
    """EMA update, including buffers such as BatchNorm statistics."""
    model_params = dict(model.named_parameters())
    ema_params = dict(ema_model.named_parameters())

    for name, ema_param in ema_params.items():
        ema_param.mul_(decay).add_(model_params[name], alpha=1.0 - decay)

    model_buffers = dict(model.named_buffers())
    ema_buffers = dict(ema_model.named_buffers())

    for name, ema_buffer in ema_buffers.items():
        source = model_buffers[name]
        if torch.is_floating_point(ema_buffer):
            ema_buffer.mul_(decay).add_(source, alpha=1.0 - decay)
        else:
            ema_buffer.copy_(source)


@torch.no_grad()
def save_samples(generator, device, output_dir, epoch, seed, n_per_class):
    generator.eval()
    output_dir = Path(output_dir) / f"epoch_{epoch:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    for class_id, class_name in enumerate(CLASSES):
        labels = torch.full(
            (n_per_class,), class_id, dtype=torch.long, device=device
        )
        z = torch.randn(
            n_per_class, generator.latent_dim,
            generator=rng, device=device,
        )

        images = generator(z, labels)
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for index, image in enumerate(images):
            image = ((image.cpu().clamp(-1, 1) + 1.0) * 127.5).byte()
            image = image.permute(1, 2, 0).numpy()
            Image.fromarray(image).save(class_dir / f"{index:03d}.png")


def save_training_checkpoint(
    path, generator, ema_generator, discriminator,
    g_optimizer, d_optimizer, config, size, epoch, seed, metrics,
):
    save_checkpoint({
        "generator": generator.state_dict(),
        "ema_generator": ema_generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "g_optimizer": g_optimizer.state_dict(),
        "d_optimizer": d_optimizer.state_dict(),
        "config": copy.deepcopy(config),
        "size": size,
        "epoch": epoch,
        "seed": seed,
        "metrics": metrics,
        "git_commit": get_git_commit(),
    }, path)


def main():
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = get_device()

    mc = config["model"]
    tc = config["training"]
    lc = config["logging"]

    generator = ConditionalResNetGenerator(
        num_classes=mc["num_classes"],
        latent_dim=mc["latent_dim"],
        embedding_dim=mc["embedding_dim"],
        image_channels=mc["image_channels"],
    ).to(device)

    ema_generator = copy.deepcopy(generator).to(device)
    ema_generator.eval()
    for parameter in ema_generator.parameters():
        parameter.requires_grad_(False)

    discriminator = ProjectionDiscriminator(
        num_classes=mc["num_classes"],
        image_channels=mc["image_channels"],
    ).to(device)

    g_optimizer = torch.optim.Adam(
        generator.parameters(),
        lr=tc["learning_rate"],
        betas=tuple(tc["betas"]),
    )
    d_optimizer = torch.optim.Adam(
        discriminator.parameters(),
        lr=tc["learning_rate"],
        betas=tuple(tc["betas"]),
    )

    start_epoch = 1

    if args.resume:
        checkpoint = load_checkpoint(args.resume, device=device)
        generator.load_state_dict(checkpoint["generator"])
        ema_generator.load_state_dict(checkpoint["ema_generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        g_optimizer.load_state_dict(checkpoint["g_optimizer"])
        d_optimizer.load_state_dict(checkpoint["d_optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from epoch {checkpoint['epoch']}")

    train_loader = create_dataloader(
        list_file=f"data_prep/train{args.size}.csv",
        batch_size=tc["batch_size"],
        shuffle=True,
        data_root=config["data"]["train_root"],
        num_workers=tc.get("num_workers", 0),
        seed=seed,
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"resnet_gan__size{args.size}__seed{seed}__{timestamp}"

    checkpoint_dir = Path(lc["checkpoint_dir"]) / run_name
    results_dir = Path(lc["results_dir"]) / run_name
    samples_dir = results_dir / "samples"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "metrics.jsonl"

    print("===== CONDITIONAL RESNET GAN =====")
    print("Device:", device)
    print("Training images:", len(train_loader.dataset))
    print("Classes:", mc["num_classes"])
    print("Latent dimension:", mc["latent_dim"])
    print("Batch size:", tc["batch_size"])
    print("Epochs:", tc["epochs"])
    print("DiffAugment:", tc["augment"])
    print("Checkpoint directory:", checkpoint_dir)

    for epoch in range(start_epoch, tc["epochs"] + 1):
        generator.train()
        discriminator.train()

        d_loss_sum = 0.0
        g_loss_sum = 0.0
        d_real_sum = 0.0
        d_fake_sum = 0.0
        batches = 0

        for real_images, labels in train_loader:
            real_images = real_images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch_size = real_images.size(0)

            # ---------------------------------
            # Discriminator update
            # ---------------------------------
            for _ in range(tc.get("d_steps", 1)):
                d_optimizer.zero_grad(set_to_none=True)

                z = torch.randn(batch_size, mc["latent_dim"], device=device)
                with torch.no_grad():
                    fake_images = generator(z, labels)

                if tc.get("augment", True):
                    real_input = diff_augment(
                        real_images, tc["augment_policy"]
                    )
                    fake_input = diff_augment(
                        fake_images, tc["augment_policy"]
                    )
                else:
                    real_input, fake_input = real_images, fake_images

                real_scores = discriminator(real_input, labels)
                fake_scores = discriminator(fake_input, labels)

                d_loss = (
                    F.relu(1.0 - real_scores).mean()
                    + F.relu(1.0 + fake_scores).mean()
                )

                d_loss.backward()
                d_optimizer.step()

            # ---------------------------------
            # Generator update
            # ---------------------------------
            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)

            g_optimizer.zero_grad(set_to_none=True)

            z = torch.randn(batch_size, mc["latent_dim"], device=device)
            generated = generator(z, labels)

            if tc.get("augment", True):
                generated_input = diff_augment(
                    generated, tc["augment_policy"]
                )
            else:
                generated_input = generated

            generated_scores = discriminator(generated_input, labels)
            g_loss = -generated_scores.mean()

            g_loss.backward()
            g_optimizer.step()

            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

            update_ema(ema_generator, generator, tc["ema_decay"])

            d_loss_sum += d_loss.item()
            g_loss_sum += g_loss.item()
            d_real_sum += real_scores.mean().item()
            d_fake_sum += fake_scores.mean().item()
            batches += 1

        metrics = {
            "epoch": epoch,
            "discriminator_loss": d_loss_sum / batches,
            "generator_loss": g_loss_sum / batches,
            "real_score": d_real_sum / batches,
            "fake_score": d_fake_sum / batches,
        }

        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")

        print(
            f"Epoch {epoch:03d}/{tc['epochs']} | "
            f"D={metrics['discriminator_loss']:.4f} | "
            f"G={metrics['generator_loss']:.4f} | "
            f"D(real)={metrics['real_score']:.3f} | "
            f"D(fake)={metrics['fake_score']:.3f}"
        )

        save_last = lc.get("save_last", True)
        save_every = lc.get("save_every", 20)

        if save_last:
            save_training_checkpoint(
                checkpoint_dir / "ckpt_last.pt",
                generator, ema_generator, discriminator,
                g_optimizer, d_optimizer,
                config, args.size, epoch, seed, metrics,
            )

        if epoch % save_every == 0 or epoch == 1:
            save_training_checkpoint(
                checkpoint_dir / f"ckpt_epoch_{epoch:03d}.pt",
                generator, ema_generator, discriminator,
                g_optimizer, d_optimizer,
                config, args.size, epoch, seed, metrics,
            )
            save_samples(
                ema_generator, device, samples_dir,
                epoch, seed, lc.get("samples_per_class", 8),
            )

    print("\nConditional ResNet GAN training complete.")
    print("Checkpoints:", checkpoint_dir)
    print("Samples:", samples_dir)


if __name__ == "__main__":
    main()

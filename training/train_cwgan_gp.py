"""Train a Conditional WGAN-GP for industrial defect generation."""

import argparse
import copy
import json
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import yaml
from PIL import Image

from common.core import (
    get_device,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)
from data_pipeline.loaders import create_dataloader
from models.cwgan_gp import (
    ConditionalGenerator,
    ConditionalCritic,
    compute_gradient_penalty,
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
    parser.add_argument("--config", default="configs/cwgan_gp.yaml")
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


def save_samples(generator, device, output_dir, epoch, seed=42):
    """Save eight fixed-seed samples for each class."""

    generator.eval()
    output_dir = Path(output_dir) / f"epoch_{epoch:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    with torch.inference_mode():
        for class_id, class_name in enumerate(CLASSES):
            labels = torch.full(
                (8,), class_id, dtype=torch.long, device=device
            )
            z = torch.randn(
                8, generator.latent_dim,
                generator=rng, device=device,
            )

            images = generator(z, labels)
            class_dir = output_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            for index, image in enumerate(images):
                image = (
                    (image.cpu().clamp(-1, 1) + 1) * 127.5
                ).byte()
                image = image.permute(1, 2, 0).numpy()

                Image.fromarray(image).save(
                    class_dir / f"{index:03d}.png"
                )

    generator.train()


def save_training_checkpoint(
    path, generator, critic, g_optimizer, d_optimizer,
    config, size, epoch, seed, metrics,
):
    checkpoint = {
        "generator": generator.state_dict(),
        "critic": critic.state_dict(),
        "g_optimizer": g_optimizer.state_dict(),
        "d_optimizer": d_optimizer.state_dict(),
        "config": copy.deepcopy(config),
        "size": size,
        "epoch": epoch,
        "seed": seed,
        "metrics": metrics,
        "git_commit": get_git_commit(),
    }
    save_checkpoint(checkpoint, path)


def main():
    args = parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    seed = int(config.get("seed", 42))
    seed_everything(seed)

    device = get_device()

    model_config = config["model"]
    train_config = config["training"]
    logging_config = config["logging"]

    generator = ConditionalGenerator(
        num_classes=model_config["num_classes"],
        latent_dim=model_config["latent_dim"],
        embedding_dim=model_config["generator_embedding_dim"],
        image_channels=model_config["image_channels"],
    ).to(device)

    critic = ConditionalCritic(
        num_classes=model_config["num_classes"],
        embedding_dim=model_config["critic_embedding_dim"],
        image_channels=model_config["image_channels"],
    ).to(device)

    g_optimizer = torch.optim.Adam(
        generator.parameters(),
        lr=train_config["learning_rate"],
        betas=tuple(train_config["betas"]),
    )

    d_optimizer = torch.optim.Adam(
        critic.parameters(),
        lr=train_config["learning_rate"],
        betas=tuple(train_config["betas"]),
    )

    start_epoch = 1

    if args.resume:
        checkpoint = load_checkpoint(args.resume, device=device)
        generator.load_state_dict(checkpoint["generator"])
        critic.load_state_dict(checkpoint["critic"])
        g_optimizer.load_state_dict(checkpoint["g_optimizer"])
        d_optimizer.load_state_dict(checkpoint["d_optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from epoch {checkpoint['epoch']}")

    train_manifest = f"data_prep/train{args.size}.csv"

    train_loader = create_dataloader(
        list_file=train_manifest,
        batch_size=train_config["batch_size"],
        shuffle=True,
        data_root=config["data"]["train_root"],
        num_workers=train_config.get("num_workers", 0),
        seed=seed,
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"cwgan_gp__size{args.size}__seed{seed}__{timestamp}"

    checkpoint_dir = Path(logging_config["checkpoint_dir"]) / run_name
    results_dir = Path(logging_config["results_dir"]) / run_name
    samples_dir = results_dir / "samples"

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = results_dir / "metrics.jsonl"

    print("===== CONDITIONAL WGAN-GP =====")
    print("Device:", device)
    print("Training images:", len(train_loader.dataset))
    print("Classes:", model_config["num_classes"])
    print("Latent dimension:", model_config["latent_dim"])
    print("Batch size:", train_config["batch_size"])
    print("Epochs:", train_config["epochs"])
    print("Critic updates:", train_config["n_critic"])
    print("Gradient penalty:", train_config["lambda_gp"])
    print("Checkpoint directory:", checkpoint_dir)

    epochs = train_config["epochs"]
    n_critic = train_config["n_critic"]
    lambda_gp = train_config["lambda_gp"]

    for epoch in range(start_epoch, epochs + 1):
        generator.train()
        critic.train()

        d_loss_sum = 0.0
        g_loss_sum = 0.0
        gp_sum = 0.0
        batches = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            batch_size = images.size(0)

            # -----------------------------------------
            # Train critic
            # -----------------------------------------
            for _ in range(n_critic):
                d_optimizer.zero_grad(set_to_none=True)

                z = torch.randn(
                    batch_size,
                    model_config["latent_dim"],
                    device=device,
                )

                with torch.no_grad():
                    fake = generator(z, labels)

                real_scores = critic(images, labels)
                fake_scores = critic(fake, labels)

                gp = compute_gradient_penalty(
                    critic, images, fake, labels
                )

                d_loss = (
                    fake_scores.mean()
                    - real_scores.mean()
                    + lambda_gp * gp
                )

                d_loss.backward()
                d_optimizer.step()

            # -----------------------------------------
            # Train generator
            # -----------------------------------------
            for parameter in critic.parameters():
                parameter.requires_grad_(False)

            g_optimizer.zero_grad(set_to_none=True)

            z = torch.randn(
                batch_size,
                model_config["latent_dim"],
                device=device,
            )

            generated = generator(z, labels)
            g_loss = -critic(generated, labels).mean()

            g_loss.backward()
            g_optimizer.step()

            for parameter in critic.parameters():
                parameter.requires_grad_(True)

            d_loss_sum += d_loss.item()
            g_loss_sum += g_loss.item()
            gp_sum += gp.item()
            batches += 1

        metrics = {
            "epoch": epoch,
            "critic_loss": d_loss_sum / batches,
            "generator_loss": g_loss_sum / batches,
            "gradient_penalty": gp_sum / batches,
        }

        with log_path.open("a") as f:
            f.write(json.dumps(metrics) + "\n")

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"D={metrics['critic_loss']:.4f} | "
            f"G={metrics['generator_loss']:.4f} | "
            f"GP={metrics['gradient_penalty']:.4f}"
        )

        save_last = logging_config.get("save_last", True)
        save_every = logging_config.get("save_every", 20)

        if save_last:
            save_training_checkpoint(
                checkpoint_dir / "ckpt_last.pt",
                generator, critic, g_optimizer, d_optimizer,
                config, args.size, epoch, seed, metrics,
            )

        if epoch % save_every == 0 or epoch == 1:
            save_training_checkpoint(
                checkpoint_dir / f"ckpt_epoch_{epoch:03d}.pt",
                generator, critic, g_optimizer, d_optimizer,
                config, args.size, epoch, seed, metrics,
            )
            save_samples(
                generator, device, samples_dir, epoch, seed
            )

    print("\nConditional WGAN-GP training complete.")
    print("Checkpoints:", checkpoint_dir)
    print("Samples:", samples_dir)


if __name__ == "__main__":
    main()

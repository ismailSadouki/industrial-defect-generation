
"""Train the Residual Spatial Conditional VAE."""

import argparse
import copy
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml


# Ensure the project root is available when running this file directly.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.core import (
    AverageMeter,
    JSONLLogger,
    amp_train_step,
    get_device,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)
from data_pipeline.loaders import create_dataloader
from models.rescvae import ResidualConditionalVAE


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Residual Spatial Conditional VAE."
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/rescvae.yaml",
        help="Path to the ResCVAE configuration file.",
    )

    parser.add_argument(
        "--size",
        type=int,
        choices=[20, 100],
        required=True,
        help="Number of real training images per class.",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path for resuming training.",
    )

    return parser.parse_args()


def beta_for_epoch(epoch, warmup_epochs, beta_max):
    """Linear KL warmup."""
    if warmup_epochs <= 0:
        return beta_max

    return beta_max * min(epoch / warmup_epochs, 1.0)


def compute_loss(x_hat, x, mu, logvar, beta):
    """
    Compute the ResCVAE objective.

    Reconstruction:
        Sum over C, H, W; average over batch.

    KL:
        Sum over latent channels and spatial dimensions;
        average over batch.

    Loss calculations are performed in float32 for AMP stability.
    """

    reconstruction = F.mse_loss(
        x_hat.float(),
        x.float(),
        reduction="none",
    ).flatten(start_dim=1).sum(dim=1).mean()

    mu = mu.float()
    logvar = logvar.float()

    kl = -0.5 * (
        1.0 + logvar - mu.square() - logvar.exp()
    ).flatten(start_dim=1).sum(dim=1).mean()

    total = reconstruction + beta * kl

    return total, reconstruction, kl


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    scaler=None,
    beta=1.0,
    amp_enabled=False,
    gradient_clip=1.0,
):
    """Run one training or validation epoch."""

    training = optimizer is not None
    model.train(training)

    total_meter = AverageMeter()
    recon_meter = AverageMeter()
    kl_meter = AverageMeter()

    context = torch.enable_grad if training else torch.no_grad

    with context():
        for images, labels in loader:

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                x_hat, mu, logvar = model(images, labels)

            # Compute the objective outside autocast in float32.
            loss, recon, kl = compute_loss(
                x_hat,
                images,
                mu,
                logvar,
                beta,
            )

            if training:
                amp_train_step(
                    loss=loss,
                    optimizer=optimizer,
                    scaler=scaler,
                    model=model,
                    max_grad_norm=gradient_clip,
                )

            batch_size = images.size(0)

            total_meter.update(loss, batch_size)
            recon_meter.update(recon, batch_size)
            kl_meter.update(kl, batch_size)

    return {
        "loss": total_meter.avg,
        "reconstruction": recon_meter.avg,
        "kl": kl_meter.avg,
    }


def get_git_commit():
    """Return the current Git commit hash."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def main():
    args = parse_args()

    # --------------------------------------------------------
    # Configuration and reproducibility
    # --------------------------------------------------------

    with open(args.config, "r") as file:
        config = yaml.safe_load(file)

    seed = int(config.get("seed", 42))
    seed_everything(seed)

    device = get_device()

    model_config = config["model"]
    train_config = config["training"]
    logging_config = config["logging"]

    amp_enabled = (
        bool(train_config.get("amp", True))
        and device.type == "cuda"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = ResidualConditionalVAE(
        num_classes=model_config["num_classes"],
        latent_channels=model_config["latent_channels"],
        embedding_dim=model_config["embedding_dim"],
    ).to(device)

    num_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    # --------------------------------------------------------
    # Optimizer and AMP scaler
    # --------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=config["optimizer"].get("weight_decay", 0.0),
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=amp_enabled
    )

    # --------------------------------------------------------
    # Data loaders
    # --------------------------------------------------------

    loader_args = {
        "batch_size": train_config["batch_size"],
        "data_root": config["data"]["train_root"],
        "num_workers": train_config.get("num_workers", 0),
        "seed": seed,
    }

    train_manifest = f"data_prep/train{args.size}.csv"
    val_manifest = "data_prep/val.csv"

    train_loader = create_dataloader(
        train_manifest,
        shuffle=True,
        **loader_args,
    )

    val_loader = create_dataloader(
        val_manifest,
        shuffle=False,
        **loader_args,
    )

    # --------------------------------------------------------
    # Output directories and logging
    # --------------------------------------------------------

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    run_name = (
        f"rescvae__size{args.size}__seed{seed}__{timestamp}"
    )

    checkpoint_dir = (
        Path(logging_config["checkpoint_dir"]) / run_name
    )

    results_dir = (
        Path(logging_config["results_dir"]) / run_name
    )

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger = JSONLLogger(
        results_dir / "metrics.jsonl"
    )

    # --------------------------------------------------------
    # Resume support
    # --------------------------------------------------------

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0

    if args.resume:

        checkpoint = load_checkpoint(
            args.resume,
            device=device,
        )

        model.load_state_dict(
            checkpoint["model"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer"]
        )

        if "scaler" in checkpoint:
            scaler.load_state_dict(
                checkpoint["scaler"]
            )

        start_epoch = checkpoint["epoch"] + 1

        best_val_loss = checkpoint.get(
            "best_val_loss",
            float("inf"),
        )

        best_epoch = checkpoint.get(
            "best_epoch",
            0,
        )

        print(
            f"Resumed from epoch {checkpoint['epoch']}"
        )

    # --------------------------------------------------------
    # Training information
    # --------------------------------------------------------

    print("=" * 65)
    print("Residual Spatial Conditional VAE")
    print("=" * 65)

    print(f"Device: {device}")
    print(f"AMP: {amp_enabled}")
    print(f"Parameters: {num_parameters:,}")
    print(f"Dataset size: {args.size} images/class")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Batch size: {train_config['batch_size']}")
    print(f"Epochs: {train_config['epochs']}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    print("=" * 65)

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    epochs = train_config["epochs"]
    warmup = train_config["beta_warmup_epochs"]
    beta_max = train_config["beta_max"]

    for epoch in range(start_epoch, epochs + 1):

        beta = beta_for_epoch(
            epoch,
            warmup,
            beta_max,
        )

        # Training
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            beta=beta,
            amp_enabled=amp_enabled,
            gradient_clip=train_config["gradient_clip"],
        )

        # Validation
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            beta=beta,
            amp_enabled=amp_enabled,
        )

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        record = {
            "epoch": epoch,
            "beta": beta,
            "train": train_metrics,
            "validation": val_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }

        logger.log(record)

        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"beta={beta:.3f} | "
            f"train={train_metrics['loss']:.4f} "
            f"(recon={train_metrics['reconstruction']:.4f}, "
            f"kl={train_metrics['kl']:.4f}) | "
            f"val={val_metrics['loss']:.4f} "
            f"(recon={val_metrics['reconstruction']:.4f}, "
            f"kl={val_metrics['kl']:.4f})"
        )

        # ----------------------------------------------------
        # Checkpoints
        # ----------------------------------------------------

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": copy.deepcopy(config),
            "model_name": "rescvae",
            "size": args.size,
            "epoch": epoch,
            "metrics": record,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "seed": seed,
            "git_commit": get_git_commit(),
        }

        # Best checkpoint
        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]
            best_epoch = epoch

            checkpoint["best_val_loss"] = best_val_loss
            checkpoint["best_epoch"] = best_epoch

            if logging_config.get("save_best", True):
                save_checkpoint(
                    checkpoint,
                    checkpoint_dir / "ckpt_best.pt",
                )

        # Latest checkpoint
        if logging_config.get("save_last", True):

            checkpoint["best_val_loss"] = best_val_loss
            checkpoint["best_epoch"] = best_epoch

            save_checkpoint(
                checkpoint,
                checkpoint_dir / "ckpt_last.pt",
            )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    summary = {
        "model": "rescvae",
        "size": args.size,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "checkpoint_dir": str(checkpoint_dir),
    }

    with (results_dir / "summary.json").open("w") as file:
        json.dump(summary, file, indent=2)

    print("\nResCVAE training complete.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

import argparse
import copy
import json
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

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
from models.vae import ConditionalVAE


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a Conditional VAE for defect generation."
    )
    parser.add_argument("--config", type=str, default="configs/vae.yaml")
    parser.add_argument("--size", type=int, choices=[20, 100], required=True)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def beta_for_epoch(epoch, warmup_epochs, beta_max):
    if warmup_epochs <= 0:
        return beta_max
    return beta_max * min(epoch / warmup_epochs, 1.0)


def compute_loss(x_hat, x, mu, logvar, beta):
    # Sum reconstruction error over image dimensions, then average over batch.
    reconstruction = F.mse_loss(
        x_hat, x, reduction="none"
    ).flatten(start_dim=1).sum(dim=1).mean()

    # KL divergence per sample, summed over latent dimensions.
    kl = -0.5 * (
        1 + logvar - mu.pow(2) - logvar.exp()
    ).sum(dim=1).mean()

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
                loss, recon, kl = compute_loss(
                    x_hat, images, mu, logvar, beta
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


def main():
    args = parse_args()
    config = load_config(args.config)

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

    model = ConditionalVAE(
        num_classes=model_config["num_classes"],
        latent_dim=model_config["latent_dim"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config["learning_rate"],
        weight_decay=config["optimizer"].get("weight_decay", 0.0),
    )

    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    train_manifest = f"data_prep/train{args.size}.csv"
    val_manifest = "data_prep/val.csv"

    common_loader_args = {
        "batch_size": train_config["batch_size"],
        "data_root": config["data"]["train_root"],
        "num_workers": train_config.get("num_workers", 0),
        "seed": seed,
    }

    train_loader = create_dataloader(
        list_file=train_manifest,
        shuffle=True,
        **common_loader_args,
    )

    val_loader = create_dataloader(
        list_file=val_manifest,
        shuffle=False,
        **common_loader_args,
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"cvae__size{args.size}__seed{seed}__{timestamp}"

    checkpoint_dir = Path(logging_config["checkpoint_dir"]) / run_name
    results_dir = Path(logging_config["results_dir"]) / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    logger = JSONLLogger(results_dir / "metrics.jsonl")

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0

    if args.resume:
        checkpoint = load_checkpoint(args.resume, device=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        best_epoch = checkpoint.get("best_epoch", 0)

        print(f"Resumed from epoch {checkpoint['epoch']}")

    print(f"Device: {device}")
    print(f"AMP: {amp_enabled}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Checkpoint directory: {checkpoint_dir}")

    epochs = train_config["epochs"]
    warmup = train_config["beta_warmup_epochs"]
    beta_max = train_config["beta_max"]

    for epoch in range(start_epoch, epochs + 1):
        beta = beta_for_epoch(epoch, warmup, beta_max)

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

        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            device=device,
            beta=beta,
            amp_enabled=amp_enabled,
        )

        record = {
            "epoch": epoch,
            "beta": beta,
            "train": train_metrics,
            "validation": val_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        logger.log(record)

        print(
            f"Epoch {epoch:03d}/{epochs} | beta={beta:.3f} | "
            f"train={train_metrics['loss']:.4f} "
            f"(recon={train_metrics['reconstruction']:.4f}, "
            f"kl={train_metrics['kl']:.4f}) | "
            f"val={val_metrics['loss']:.4f} "
            f"(recon={val_metrics['reconstruction']:.4f}, "
            f"kl={val_metrics['kl']:.4f})"
        )

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": copy.deepcopy(config),
            "size": args.size,
            "epoch": epoch,
            "metrics": record,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "seed": seed,
            "git_commit": get_git_commit(),
        }

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            checkpoint["best_val_loss"] = best_val_loss
            checkpoint["best_epoch"] = best_epoch
            save_checkpoint(checkpoint, checkpoint_dir / "ckpt_best.pt")

        if logging_config.get("save_last", True):
            checkpoint["best_val_loss"] = best_val_loss
            checkpoint["best_epoch"] = best_epoch
            save_checkpoint(checkpoint, checkpoint_dir / "ckpt_last.pt")

    summary = {
        "size": args.size,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "checkpoint_dir": str(checkpoint_dir),
    }

    with (results_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print("\nCVAE training complete.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

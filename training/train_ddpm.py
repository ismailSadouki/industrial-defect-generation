"""Train a conditional DDPM on industrial defect images."""

import argparse
import copy
import subprocess
from datetime import datetime
from pathlib import Path

import torch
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
from common.viz import plot_losses, save_grid
from data_pipeline import create_dataloader
from models.ddpm import (
    ConditionalUNet,
    DiffusionSchedule,
    EMA,
    ddim_sample,
    diffusion_loss,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a conditional DDPM."
    )
    parser.add_argument(
        "--config",
        default="configs/ddpm.yaml",
    )
    parser.add_argument(
        "--size",
        type=int,
        choices=[20, 100],
        required=True,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the seed defined in the configuration.",
    )
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def train_one_epoch(
    model,
    loader,
    optimizer,
    schedule,
    ema,
    device,
    scaler,
    amp_enabled,
    gradient_clip,
):
    model.train()
    meter = AverageMeter()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=amp_enabled,
        ):
            loss = diffusion_loss(
                model=model,
                x0=images,
                y=labels,
                schedule=schedule,
            )

        amp_train_step(
            loss=loss,
            optimizer=optimizer,
            scaler=scaler,
            model=model,
            max_grad_norm=gradient_clip,
        )

        ema.update(model)
        meter.update(loss, images.size(0))

    if meter.count == 0:
        raise ValueError("Training dataloader is empty.")

    return meter.avg


@torch.no_grad()
def validate(
    model,
    loader,
    schedule,
    device,
    amp_enabled,
):
    model.eval()
    meter = AverageMeter()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=amp_enabled,
        ):
            loss = diffusion_loss(
                model=model,
                x0=images,
                y=labels,
                schedule=schedule,
            )

        meter.update(loss, images.size(0))

    if meter.count == 0:
        raise ValueError("Validation dataloader is empty.")

    return meter.avg


@torch.no_grad()
def save_preview(
    model,
    schedule,
    ema,
    device,
    path,
    num_classes,
    steps,
    seed,
):
    labels = torch.arange(
        num_classes,
        dtype=torch.long,
        device=device,
    )

    images = ddim_sample(
        model=model,
        y=labels,
        schedule=schedule,
        steps=steps,
        ema=ema,
        seed=seed,
    )

    save_grid(
        images.clamp(-1, 1),
        path,
        nrow=num_classes,
    )


def main():
    args = parse_args()
    config = load_config(args.config)

    seed = config["seed"] if args.seed is None else args.seed
    config["seed"] = seed
    seed_everything(seed)

    device = get_device()

    model_config = config["model"]
    diffusion_config = config["diffusion"]
    training_config = config["training"]
    data_config = config["data"]
    logging_config = config["logging"]

    num_classes = model_config["num_classes"]
    batch_size = training_config["batch_size"]
    amp_enabled = training_config["amp"] and device.type == "cuda"

    print("=" * 65)
    print("Conditional DDPM training")
    print("Dataset size:", args.size)
    print("Device:", device)
    print("Batch size:", batch_size)
    print("AMP:", amp_enabled)
    print("=" * 65)

    train_loader = create_dataloader(
        list_file="data_prep/train{}.csv".format(args.size),
        batch_size=batch_size,
        shuffle=True,
        data_root=data_config["train_root"],
        num_workers=training_config["num_workers"],
        seed=seed,
    )

    val_loader = create_dataloader(
        list_file="data_prep/val.csv",
        batch_size=batch_size,
        shuffle=False,
        data_root=data_config["val_root"],
        num_workers=training_config["num_workers"],
        seed=seed,
    )

    model = ConditionalUNet(
        num_classes=num_classes,
        base_channels=model_config["base_channels"],
        time_dim=model_config["time_dim"],
        condition_dim=model_config["condition_dim"],
    ).to(device)

    schedule = DiffusionSchedule(
        T=diffusion_config["timesteps"],
        beta_start=diffusion_config["beta_start"],
        beta_end=diffusion_config["beta_end"],
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=config["optimizer"]["weight_decay"],
    )

    ema = EMA(
        model,
        decay=config["ema"]["decay"],
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )









    if args.resume:
        resume_path = Path(args.resume).resolve()
        checkpoint_dir = resume_path.parent
        run_name = checkpoint_dir.name

        results_dir = Path(logging_config["results_dir"]) / run_name

        if not resume_path.is_file():
            raise FileNotFoundError(
                "Resume checkpoint not found: {}".format(resume_path)
            )

        if not results_dir.is_dir():
            raise FileNotFoundError(
                "Results directory for resumed run not found: {}".format(
                    results_dir
                )
            )

    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_name = "ddpm__size{}__seed{}__{}".format(
            args.size,
            seed,
            timestamp,
        )

        checkpoint_dir = Path(logging_config["checkpoint_dir"]) / run_name
        results_dir = Path(logging_config["results_dir"]) / run_name

        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        results_dir.mkdir(parents=True, exist_ok=False)

    preview_dir = results_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    if not args.resume:
        with (checkpoint_dir / "config.yaml").open(
            "w", encoding="utf-8"
        ) as file:
            yaml.safe_dump(config, file, sort_keys=False)

    logger = JSONLLogger(results_dir / "metrics.jsonl")











    start_epoch = 1
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    early_stopping_config = training_config["early_stopping"]
    early_stopping_enabled = early_stopping_config["enabled"]
    early_stopping_patience = early_stopping_config["patience"]
    early_stopping_min_delta = early_stopping_config["min_delta"]

    train_losses = []
    val_losses = []

    git_commit = get_git_commit()

    if args.resume:
        checkpoint = load_checkpoint(args.resume, device=device)

        if checkpoint["size"] != args.size:
            raise ValueError(
                "Checkpoint size {} does not match requested size {}.".format(
                    checkpoint["size"],
                    args.size,
                )
            )

        if checkpoint["seed"] != seed:
            raise ValueError(
                "Checkpoint seed {} does not match configured seed {}.".format(
                    checkpoint["seed"],
                    seed,
                )
            )

        if checkpoint["config"] != config:
            raise ValueError(
                "Checkpoint configuration does not match current configuration."
            )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        ema.load_state_dict(checkpoint["ema_state_dict"])

        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        epochs_without_improvement = checkpoint.get(
            "epochs_without_improvement", 0
        )
        train_losses = checkpoint.get("train_losses", [])
        val_losses = checkpoint.get("val_losses", [])

        print("Resuming from epoch:", checkpoint["epoch"])

    epochs = training_config["epochs"]

    for epoch in range(start_epoch, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            schedule=schedule,
            ema=ema,
            device=device,
            scaler=scaler,
            amp_enabled=amp_enabled,
            gradient_clip=training_config["gradient_clip"],
        )

        val_loss = validate(
            model=model,
            loader=val_loader,
            schedule=schedule,
            device=device,
            amp_enabled=amp_enabled,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        improved = val_loss < (best_val_loss - early_stopping_min_delta)

        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "config": config,
            "size": args.size,
            "epoch": epoch,
            "metrics": {
                "train_loss": train_loss,
                "val_loss": val_loss,
            },
            "best_val_loss": best_val_loss,
            "epochs_without_improvement": epochs_without_improvement,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "seed": seed,
            "git_commit": git_commit,
        }

        if improved and logging_config["save_best"]:
            save_checkpoint(
                checkpoint,
                checkpoint_dir / "ckpt_best.pt",
            )

        if logging_config["save_last"]:
            save_checkpoint(
                checkpoint,
                checkpoint_dir / "ckpt_last.pt",
            )

        logger.log({
            "epoch": epoch,
            "size": args.size,
            "seed": seed,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
        })

        print(
            "Epoch [{}/{}] train_loss={:.6f} val_loss={:.6f}".format(
                epoch,
                epochs,
                train_loss,
                val_loss,
            )
        )

        sample_every = logging_config["sample_every"]

        if epoch % sample_every == 0:
            save_preview(
                model=model,
                schedule=schedule,
                ema=ema,
                device=device,
                path=preview_dir / "epoch_{:04d}.png".format(epoch),
                num_classes=num_classes,
                steps=diffusion_config["sampling"]["preview_steps"],
                seed=seed + epoch,
            )
            print("  -> EMA preview saved.")

        plot_losses(
            train_losses,
            val_losses,
            path=results_dir / "loss_curve.png",
            title="DDPM training - size {}".format(args.size),
        )
        if (
            early_stopping_enabled
            and epochs_without_improvement >= early_stopping_patience
        ):
            print(
                "Early stopping at epoch {}. "
                "No meaningful validation improvement for {} epochs.".format(
                    epoch,
                    epochs_without_improvement,
                )
            )
            break
    print("\nTraining completed.")
    print("Checkpoints:", checkpoint_dir)
    print("Results:", results_dir)


if __name__ == "__main__":
    main()

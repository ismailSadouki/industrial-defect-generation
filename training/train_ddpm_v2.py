"""Train the experimental conditional DDPM v2."""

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
    get_device,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)
from common.viz import plot_losses, save_grid
from data_pipeline import create_dataloader
from models.ddpm_v2 import ConditionalUNetV2, DiffusionSchedule


class EMA:
    """Exponential moving average of model parameters and buffers."""

    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model).eval()
        self.model.requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, source):
        source_state = source.state_dict()
        target_state = self.model.state_dict()

        for name, target in target_state.items():
            source_tensor = source_state[name].detach()
            if target.is_floating_point():
                target.lerp_(source_tensor, 1.0 - self.decay)
            else:
                target.copy_(source_tensor)

    def state_dict(self):
        return {
            "decay": self.decay,
            "model_state_dict": self.model.state_dict(),
        }

    def load_state_dict(self, state):
        if state["decay"] != self.decay:
            raise ValueError("EMA decay does not match checkpoint.")
        self.model.load_state_dict(state["model_state_dict"])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train conditional DDPM v2."
    )
    parser.add_argument("--config", default="configs/ddpm_v2.yaml")
    parser.add_argument(
        "--size", type=int, choices=[20, 100], required=True
    )
    parser.add_argument("--seed", type=int, default=None)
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
    accumulation_steps,
):
    model.train()
    meter = AverageMeter()
    optimizer.zero_grad(set_to_none=True)

    total_batches = len(loader)

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        group_start = (batch_idx // accumulation_steps) * accumulation_steps
        group_size = min(
            accumulation_steps, total_batches - group_start
        )

        with torch.amp.autocast(
            device_type=device.type,
            enabled=amp_enabled,
        ):
            loss = schedule.loss(model, images, labels)
            scaled_loss = loss / group_size

        scaler.scale(scaled_loss).backward()
        meter.update(loss.detach(), images.size(0))

        should_step = (
            (batch_idx + 1) % accumulation_steps == 0
            or batch_idx + 1 == total_batches
        )

        if should_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), gradient_clip
            )

            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            current_scale = scaler.get_scale()

            # A reduced scale means GradScaler skipped the optimizer step.
            if current_scale >= previous_scale:
                ema.update(model)

            optimizer.zero_grad(set_to_none=True)

    if meter.count == 0:
        raise ValueError("Training dataloader is empty.")

    return meter.avg


@torch.no_grad()
def validate(model, loader, schedule, device, amp_enabled):
    model.eval()
    meter = AverageMeter()

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            enabled=amp_enabled,
        ):
            loss = schedule.loss(model, images, labels)

        meter.update(loss, images.size(0))

    if meter.count == 0:
        raise ValueError("Validation dataloader is empty.")

    return meter.avg


@torch.no_grad()
def save_preview(
    ema,
    schedule,
    device,
    path,
    num_classes,
    steps,
    eta,
    seed,
):
    labels = torch.arange(
        num_classes, dtype=torch.long, device=device
    )

    # Isolate preview randomness from the training RNG.
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    images = schedule.ddim_sample(
        model=ema.model,
        labels=labels,
        steps=steps,
        eta=eta,
        generator=generator,
    )

    save_grid(images.clamp(-1, 1), path, nrow=num_classes)


def main():
    args = parse_args()
    config = load_config(args.config)

    seed = config["seed"] if args.seed is None else args.seed
    config["seed"] = seed
    seed_everything(seed)

    device = get_device()

    mc = config["model"]
    dc = config["diffusion"]
    tc = config["training"]
    data_config = config["data"]
    lc = config["logging"]

    num_classes = mc["num_classes"]
    batch_size = tc["batch_size"]
    accumulation_steps = tc["gradient_accumulation_steps"]
    amp_enabled = tc["amp"] and device.type == "cuda"

    print("=" * 65)
    print("Conditional DDPM v2 training")
    print("Dataset size:", args.size)
    print("Device:", device)
    print("Microbatch size:", batch_size)
    print("Gradient accumulation:", accumulation_steps)
    print("Effective batch size:", batch_size * accumulation_steps)
    print("AMP:", amp_enabled)
    print("=" * 65)

    train_loader = create_dataloader(
        list_file="data_prep/train{}.csv".format(args.size),
        batch_size=batch_size,
        shuffle=True,
        data_root=data_config["train_root"],
        num_workers=tc["num_workers"],
        seed=seed,
    )

    val_loader = create_dataloader(
        list_file="data_prep/val.csv",
        batch_size=batch_size,
        shuffle=False,
        data_root=data_config["val_root"],
        num_workers=tc["num_workers"],
        seed=seed,
    )

    model = ConditionalUNetV2(
        num_classes=mc["num_classes"],
        image_channels=mc["image_channels"],
        time_dim=mc["time_dim"],
        class_dim=mc["class_dim"],
        cond_dim=mc["condition_dim"],
        channels=tuple(mc["channels"]),
    ).to(device)

    schedule = DiffusionSchedule(
        timesteps=dc["timesteps"],
        beta_start=dc["beta_start"],
        beta_end=dc["beta_end"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=tc["learning_rate"],
        betas=tuple(config["optimizer"]["betas"]),
        weight_decay=config["optimizer"]["weight_decay"],
    )

    ema = EMA(model, decay=config["ema"]["decay"])

    scaler = torch.amp.GradScaler(
        "cuda", enabled=amp_enabled
    )

    if args.resume:
        resume_path = Path(args.resume).resolve()
        checkpoint_dir = resume_path.parent
        run_name = checkpoint_dir.name
        results_dir = Path(lc["results_dir"]) / run_name

        if not resume_path.is_file():
            raise FileNotFoundError(
                "Resume checkpoint not found: {}".format(resume_path)
            )
        if not results_dir.is_dir():
            raise FileNotFoundError(
                "Results directory not found: {}".format(results_dir)
            )
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_name = "ddpm_v2__size{}__seed{}__{}".format(
            args.size, seed, timestamp
        )

        checkpoint_dir = Path(lc["checkpoint_dir"]) / run_name
        results_dir = Path(lc["results_dir"]) / run_name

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
    train_losses = []
    val_losses = []

    early = tc["early_stopping"]
    git_commit = get_git_commit()

    if args.resume:
        checkpoint = load_checkpoint(args.resume, device=device)

        if checkpoint["size"] != args.size:
            raise ValueError("Checkpoint dataset size mismatch.")
        if checkpoint["seed"] != seed:
            raise ValueError("Checkpoint seed mismatch.")
        if checkpoint["config"] != config:
            raise ValueError("Checkpoint configuration mismatch.")
        if checkpoint.get("model_name") != "cddpm_v2":
            raise ValueError("Not a DDPM v2 checkpoint.")

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        ema.load_state_dict(checkpoint["ema_state_dict"])

        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get(
            "best_val_loss", float("inf")
        )
        epochs_without_improvement = checkpoint.get(
            "epochs_without_improvement", 0
        )
        train_losses = checkpoint.get("train_losses", [])
        val_losses = checkpoint.get("val_losses", [])

        print("Resuming from epoch:", checkpoint["epoch"])

    for epoch in range(start_epoch, tc["epochs"] + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            schedule=schedule,
            ema=ema,
            device=device,
            scaler=scaler,
            amp_enabled=amp_enabled,
            gradient_clip=tc["gradient_clip"],
            accumulation_steps=accumulation_steps,
        )

        val_loss = validate(
            model=ema.model,
            loader=val_loader,
            schedule=schedule,
            device=device,
            amp_enabled=amp_enabled,
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        improved = val_loss < (
            best_val_loss - early["min_delta"]
        )

        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        checkpoint = {
            "model_name": "cddpm_v2",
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

        if improved and lc["save_best"]:
            save_checkpoint(
                checkpoint, checkpoint_dir / "ckpt_best.pt"
            )

        if lc["save_last"]:
            save_checkpoint(
                checkpoint, checkpoint_dir / "ckpt_last.pt"
            )

        logger.log({
            "epoch": epoch,
            "model": "cddpm_v2",
            "size": args.size,
            "seed": seed,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
        })

        print(
            "Epoch [{}/{}] train_loss={:.6f} val_loss={:.6f}".format(
                epoch, tc["epochs"], train_loss, val_loss
            )
        )

        if epoch % lc["sample_every"] == 0:
            sampling = dc["sampling"]
            save_preview(
                ema=ema,
                schedule=schedule,
                device=device,
                path=preview_dir / "epoch_{:04d}.png".format(epoch),
                num_classes=num_classes,
                steps=sampling["preview_steps"],
                eta=sampling["eta"],
                seed=seed + epoch,
            )
            print("  -> EMA preview saved.")

        plot_losses(
            train_losses,
            val_losses,
            path=results_dir / "loss_curve.png",
            title="DDPM v2 training - size {}".format(args.size),
        )

        if (
            early["enabled"]
            and epochs_without_improvement >= early["patience"]
        ):
            print("Early stopping at epoch {}.".format(epoch))
            break

    print("\nDDPM v2 training completed.")
    print("Checkpoints:", checkpoint_dir)
    print("Results:", results_dir)


if __name__ == "__main__":
    main()

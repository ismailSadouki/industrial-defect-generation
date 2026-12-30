"""Train a ResNet-18 classifier on industrial defect images."""

import argparse
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from common.core import (
    AverageMeter,
    JSONLLogger,
    amp_train_step,
    get_device,
    save_checkpoint,
    seed_everything,
)
from data_pipeline import create_dataloader
from data_pipeline.augmentation import create_condition_dataloader
from evaluation.classifier import DefectClassifier, evaluate_classifier


def get_git_commit():
    """Return the current Git commit, if available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_class_names(classes_file):
    """Return class names ordered by their integer indices."""
    with Path(classes_file).open("r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    return [
        name
        for name, index in sorted(
            class_to_idx.items(),
            key=lambda item: item[1],
        )
    ]


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    scaler,
    amp_enabled,
):
    """Perform one complete training epoch."""
    model.train()

    loss_meter = AverageMeter()
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        amp_train_step(
            loss=loss,
            optimizer=optimizer,
            scaler=scaler,
        )

        predictions = torch.argmax(logits.detach(), dim=1)

        batch_size = labels.size(0)
        loss_meter.update(loss, batch_size)

        correct += (predictions == labels).sum().item()
        total += batch_size

    if total == 0:
        raise ValueError("Training dataloader is empty.")

    return {
        "loss": loss_meter.avg,
        "accuracy": correct / total,
    }


def train_one_run(
    size,
    seed,
    config,
    class_names,
    args,
):
    """Train and evaluate one classifier experiment."""

    seed_everything(seed)

    device = get_device()
    num_classes = len(class_names)

    training_config = config["training"]
    data_config = config["data"]

    batch_size = training_config["batch_size"]
    num_workers = data_config["num_workers"]

    amp_enabled = (
        training_config["amp"]
        and device.type == "cuda"
    )

    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    print("\n" + "=" * 65)
    print("Classifier experiment")
    print("Training size:", size)
    print("Seed:", seed)
    print("Device:", device)
    print("AMP:", amp_enabled)
    print("=" * 65)

    train_loader = create_condition_dataloader(
        list_file="data_prep/train{}.csv".format(size),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        seed=seed,

        condition=args.condition,
        size=size,)

    val_loader = create_dataloader(
        list_file=data_config["validation_file"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=42,
    )

    model = DefectClassifier(
        num_classes=num_classes,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    run_dir = Path(args.output_dir) / (
        "classifier__size{}__seed{}__{}".format(
            size,
            seed,
            timestamp,
        )
    )

    run_dir.mkdir(parents=True, exist_ok=False)

    # Save the effective configuration used in this experiment.
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    logger = JSONLLogger(run_dir / "metrics.jsonl")

    max_epochs = training_config["max_epochs"]
    patience = training_config["patience"]

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    git_commit = get_git_commit()

    for epoch in range(1, max_epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            amp_enabled=amp_enabled,
        )

        val_metrics = evaluate_classifier(
            model=model,
            dataloader=val_loader,
            device=device,
            class_names=class_names,
        )

        current_macro_f1 = val_metrics["macro_f1"]

        print(
            "Epoch [{}/{}] | "
            "Train loss: {:.4f} | "
            "Train acc: {:.4f} | "
            "Val loss: {:.4f} | "
            "Val acc: {:.4f} | "
            "Val macro-F1: {:.4f} | "
            "Val balanced acc: {:.4f}".format(
                epoch,
                max_epochs,
                train_metrics["loss"],
                train_metrics["accuracy"],
                val_metrics["loss"],
                val_metrics["accuracy"],
                current_macro_f1,
                val_metrics["balanced_accuracy"],
            )
        )

        improved = current_macro_f1 > best_macro_f1

        if improved:
            best_macro_f1 = current_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0

            best_checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "config": config,
                "size": size,
                "epoch": epoch,
                "metrics": val_metrics,
                "seed": seed,
                "git_commit": git_commit,
            }

            save_checkpoint(
                best_checkpoint,
                run_dir / "ckpt_best.pt",
            )

            print("  -> New best checkpoint saved.")

        else:
            epochs_without_improvement += 1

        # Save the latest state, even if it is not the best.
        last_checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "config": config,
            "size": size,
            "epoch": epoch,
            "metrics": val_metrics,
            "seed": seed,
            "git_commit": git_commit,
        }

        save_checkpoint(
            last_checkpoint,
            run_dir / "ckpt_last.pt",
        )

        log_record = {
            "epoch": epoch,
            "size": size,
            "seed": seed,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_per_class": val_metrics["per_class"],
            "val_confusion_matrix": val_metrics["confusion_matrix"],
            "best_macro_f1": best_macro_f1,
            "best_epoch": best_epoch,
        }

        logger.log(log_record)

        if epochs_without_improvement >= patience:
            print(
                "Early stopping: no macro-F1 improvement for {} epochs."
                .format(patience)
            )
            break

    print("\nExperiment finished.")
    print("Best epoch:", best_epoch)
    print("Best validation macro-F1:", round(best_macro_f1, 4))
    print("Run directory:", run_dir)

    return {
        "size": size,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_macro_f1,
        "run_dir": str(run_dir),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train a ResNet-18 defect classifier."
    )

    parser.add_argument(
        "--condition",
        choices=["real", "vae", "ddpm", "oversample"],
        default="real",
        help="Training data condition.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/classifier.yaml",
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        choices=[20, 100],
        default=[20, 100],
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override maximum epochs for a sanity run.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="runs",
    )

    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.epochs is not None:
        config["training"]["max_epochs"] = args.epochs

    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size

    seeds = args.seeds if args.seeds is not None else config["seeds"]

    class_names = load_class_names("configs/classes.json")

    if len(class_names) != config["model"]["num_classes"]:
        raise ValueError("Class count does not match the configuration.")

    results = []

    for size in args.sizes:
        for seed in seeds:
            result = train_one_run(
                size=size,
                seed=seed,
                config=config,
                class_names=class_names,
                args=args,
            )
            results.append(result)

    print("\n" + "=" * 65)
    print("EXPERIMENT SUMMARY")
    print("=" * 65)

    for result in results:
        print(result)


if __name__ == "__main__":
    main()

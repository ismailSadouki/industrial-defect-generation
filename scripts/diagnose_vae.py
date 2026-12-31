"""Visual diagnostics for existing CVAE checkpoints. CPU-only; no training."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.core import load_checkpoint
from data_pipeline.dataset import DefectDataset
from models.vae import ConditionalVAE


CHECKPOINTS = {
    20: ROOT / "checkpoints/cvae__size20__seed42__20261230-191903/ckpt_best.pt",
    100: ROOT / "checkpoints/cvae__size100__seed42__20261230-191932/ckpt_best.pt",
}

CLASSES_PATH = ROOT / "configs/classes.json"
OUTPUT_DIR = ROOT / "results/cvae_diagnostics"


def save_grid(images, path, nrow):
    """Save CHW images in [-1, 1] as an RGB PNG grid."""
    if not images:
        raise ValueError("Cannot save an empty image grid.")

    image_size = images[0].shape[-1]
    ncol = nrow
    nrows = math.ceil(len(images) / ncol)
    padding = 4

    canvas = Image.new(
        "RGB",
        (
            ncol * image_size + (ncol + 1) * padding,
            nrows * image_size + (nrows + 1) * padding,
        ),
        color=(35, 35, 35),
    )

    for index, tensor in enumerate(images):
        tensor = tensor.detach().cpu().float().clamp(-1, 1)
        array = ((tensor + 1) * 127.5).round().byte()
        array = array.permute(1, 2, 0).numpy()
        image = Image.fromarray(array, mode="RGB")

        row, col = divmod(index, ncol)
        x = padding + col * (image_size + padding)
        y = padding + row * (image_size + padding)
        canvas.paste(image, (x, y))

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def collect_examples(dataset, n_per_class, num_classes):
    """Select the first n_per_class examples from each class."""
    buckets = [[] for _ in range(num_classes)]

    for index in range(len(dataset)):
        image, label = dataset[index]
        label = int(label)

        if len(buckets[label]) < n_per_class:
            buckets[label].append(image)

        if all(len(bucket) == n_per_class for bucket in buckets):
            break

    missing = [
        class_idx
        for class_idx, bucket in enumerate(buckets)
        if len(bucket) < n_per_class
    ]
    if missing:
        raise ValueError(
            f"Not enough examples for classes {missing}; "
            f"requested {n_per_class} per class."
        )

    images = torch.stack(
        [image for bucket in buckets for image in bucket]
    )
    labels = torch.tensor(
        [
            class_idx
            for class_idx, bucket in enumerate(buckets)
            for _ in bucket
        ],
        dtype=torch.long,
    )

    return images, labels


@torch.inference_mode()
def save_reconstructions(model, dataset, output_path, n_per_class):
    real, labels = collect_examples(
        dataset,
        n_per_class=n_per_class,
        num_classes=model.num_classes,
    )

    mu, logvar = model.encoder(real, labels)

    # Deterministic reconstruction: use posterior mean, not sampled z.
    reconstructed = model.decoder(mu, labels)

    paired = []
    for original, reconstruction in zip(real, reconstructed):
        paired.extend([original, reconstruction])

    save_grid(paired, output_path, nrow=8)

    mse = torch.mean((real - reconstructed) ** 2).item()
    print(f"  {output_path.name}: reconstruction MSE = {mse:.6f}")


@torch.inference_mode()
def save_prior_samples(model, output_path, n_per_class=8, seed=42):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    images = []

    # Each row corresponds to one class.
    for class_idx in range(model.num_classes):
        labels = torch.full((n_per_class,), class_idx, dtype=torch.long)
        z = torch.randn(
            n_per_class,
            model.latent_dim,
            generator=generator,
        )
        generated = model.decoder(z, labels)
        images.extend(generated)

    save_grid(images, output_path, nrow=n_per_class)


@torch.inference_mode()
def save_conditioning(model, output_path, n_latents=8, seed=123):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    # The same latent vector is decoded under every class label.
    z = torch.randn(
        n_latents,
        model.latent_dim,
        generator=generator,
    )

    images = []
    for latent in z:
        for class_idx in range(model.num_classes):
            label = torch.tensor([class_idx], dtype=torch.long)
            generated = model.decoder(latent.unsqueeze(0), label)
            images.append(generated[0])

    # Each row = one latent vector; each column = one class.
    save_grid(images, output_path, nrow=model.num_classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-class", type=int, default=4)
    parser.add_argument("--n-prior", type=int, default=8)
    args = parser.parse_args()

    if args.n_per_class <= 0 or args.n_prior <= 0:
        raise ValueError("Sample counts must be positive.")

    with CLASSES_PATH.open("r", encoding="utf-8") as file:
        class_to_idx = json.load(file)

    num_classes = len(class_to_idx)
    device = torch.device("cpu")

    print("CVAE diagnostics — CPU-only")
    print(f"Output: {OUTPUT_DIR}")

    for size, checkpoint_path in CHECKPOINTS.items():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint_path}"
            )

        print(f"\n===== CVAE train{size} =====")

        checkpoint = load_checkpoint(checkpoint_path, device="cpu")
        model_config = checkpoint["config"]["model"]

        model = ConditionalVAE(
            num_classes=model_config["num_classes"],
            latent_dim=model_config["latent_dim"],
        ).to(device)

        model.load_state_dict(checkpoint["model"])
        model.eval()

        if model.num_classes != num_classes:
            raise ValueError("Checkpoint and classes.json disagree.")

        output = OUTPUT_DIR / f"size{size}"
        output.mkdir(parents=True, exist_ok=True)

        metadata = {
            "training_size": size,
            "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_epoch": checkpoint.get("epoch"),
            "best_epoch": checkpoint.get("best_epoch"),
            "best_val_loss": checkpoint.get("best_val_loss"),
            "device": str(device),
            "class_to_idx": class_to_idx,
        }

        for split, manifest in [
            ("train", ROOT / f"data_prep/train{size}.csv"),
            ("val", ROOT / "data_prep/val.csv"),
        ]:
            dataset = DefectDataset(
                list_file=str(manifest),
                data_root=str(ROOT / "data"),
                classes_file=str(CLASSES_PATH),
                image_size=64,
            )

            save_reconstructions(
                model,
                dataset,
                output / f"recon_{split}.png",
                args.n_per_class,
            )

        save_prior_samples(
            model,
            output / "prior_samples.png",
            n_per_class=args.n_prior,
        )

        save_conditioning(
            model,
            output / "conditioning.png",
        )

        with (output / "metadata.json").open("w") as file:
            json.dump(metadata, file, indent=2)

        del model, checkpoint

    print("\nDiagnostics complete.")
    print(f"Inspect: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

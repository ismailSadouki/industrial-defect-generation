"""Generate class-conditional synthetic defect images using CVAE or DDPM."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image

from common.core import get_device, load_checkpoint, seed_everything
from models.vae_generator import VAEGenerator
from models.rescvae_generator import ResCVAEGenerator
from models.ddpm_generator import DDPMGenerator
from models.ddpm_v2_generator import DDPMV2Generator


ROOT = Path(__file__).resolve().parents[1]
CLASSES_PATH = ROOT / "configs" / "classes.json"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate synthetic 3D-printing defect images."
    )

    parser.add_argument(
        "--model",
        choices=["vae", "rescvae", "ddpm", "ddpm_v2"],
        required=True,
    )
    parser.add_argument(
        "--size",
        type=int,
        choices=[20, 100],
        required=True,
        help="Training-set size used for the checkpoint.",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="Path to the trained checkpoint.",
    )
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="DDPM sampling batch size.",
    )

    return parser.parse_args()


def load_classes():
    with CLASSES_PATH.open("r", encoding="utf-8") as f:
        class_to_idx = json.load(f)

    ordered = sorted(class_to_idx.items(), key=lambda item: item[1])

    indices = [idx for _, idx in ordered]
    if indices != list(range(len(ordered))):
        raise ValueError("Class indices must be contiguous and start at zero.")

    return ordered


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def config_hash(config):
    serialized = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def save_image(tensor, path):
    """Convert one CHW image in [-1, 1] into an RGB PNG."""
    image = tensor.detach().cpu().float().clamp(-1, 1)

    image = ((image + 1.0) / 2.0 * 255.0).round()
    image = image.to(torch.uint8)
    image = image.permute(1, 2, 0).numpy()

    Image.fromarray(image, mode="RGB").save(path)


def main():
    args = parse_args()

    if args.n_per_class <= 0:
        raise ValueError("--n-per-class must be positive.")

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    ckpt_path = args.ckpt.expanduser()
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(args.device) if args.device else get_device()
    seed_everything(args.seed)

    ordered_classes = load_classes()
    class_names = [name for name, _ in ordered_classes]
    labels = [idx for _, idx in ordered_classes]

    checkpoint = load_checkpoint(ckpt_path, device="cpu")
    checkpoint_config = checkpoint["config"]
    del checkpoint

    if args.model == "vae":
        generator = VAEGenerator(ckpt_path, device=device)
    elif args.model == "rescvae":
        generator = ResCVAEGenerator(ckpt_path, device=device)
    elif args.model == "ddpm_v2":
        generator = DDPMV2Generator(
            ckpt_path,
            device=device,
            batch_size=args.batch_size,
        )
    else:
        generator = DDPMGenerator(
            ckpt_path,
            device=device,
            batch_size=args.batch_size,
        )

    if generator.num_classes != len(ordered_classes):
        raise ValueError(
            f"Checkpoint has {generator.num_classes} classes, "
            f"but classes.json defines {len(ordered_classes)}."
        )

    print(f"Model:       {args.model}")
    print(f"Checkpoint:  {ckpt_path}")
    print(f"Device:      {device}")
    print(f"Classes:     {len(labels)}")
    print(f"Per class:   {args.n_per_class}")
    print(f"Total:       {len(labels) * args.n_per_class}")
    print("Generating...")

    X, Y = generator.generate(
        labels=labels,
        n_per_label=args.n_per_class,
        seed=args.seed,
    )

    expected_count = len(labels) * args.n_per_class

    if X.shape != (expected_count, 3, 64, 64):
        raise ValueError(f"Unexpected image shape: {tuple(X.shape)}")

    if Y.shape != (expected_count,):
        raise ValueError(f"Unexpected label shape: {tuple(Y.shape)}")

    if X.dtype != torch.float32:
        raise TypeError(f"Expected float32 images, got {X.dtype}")

    if Y.dtype != torch.long:
        raise TypeError(f"Expected int64 labels, got {Y.dtype}")

    if not torch.isfinite(X).all():
        raise ValueError("Generated images contain NaN or Inf.")

    if X.min().item() < -1.0001 or X.max().item() > 1.0001:
        raise ValueError("Generated images are outside [-1, 1].")

    expected_labels = torch.tensor(
        labels,
        dtype=torch.long,
    ).repeat_interleave(args.n_per_class)

    if not torch.equal(Y, expected_labels):
        raise ValueError("Generated labels do not match the expected class order.")

    output_dir = args.out_dir or (
        ROOT / "synth" / f"{args.model}_{args.size}"
    )

    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    output_dir = output_dir.resolve()

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}\n"
            "Choose another --out-dir to avoid overwriting existing samples."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving images to: {output_dir}")

    for class_name, class_idx in ordered_classes:
        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        indices = torch.where(Y == class_idx)[0]

        if len(indices) != args.n_per_class:
            raise ValueError(
                f"Expected {args.n_per_class} images for {class_name}, "
                f"got {len(indices)}."
            )

        for sample_idx, tensor_idx in enumerate(indices.tolist()):
            image_path = class_dir / f"{sample_idx:05d}.png"
            save_image(X[tensor_idx], image_path)

        print(f"  {class_name}: {len(indices)} images")

    metadata = {
        "model": args.model,
        "training_size": args.size,
        "checkpoint": str(ckpt_path),
        "seed": args.seed,
        "n_per_class": args.n_per_class,
        "num_classes": len(labels),
        "total_images": expected_count,
        "image_shape": [3, 64, 64],
        "image_range": [-1, 1],
        "class_to_idx": dict(ordered_classes),
        "config_sha256": config_hash(checkpoint_config),
        "git_commit": get_git_commit(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_path = output_dir / "meta.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\nGeneration completed successfully.")
    print(f"Images:   {expected_count}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()

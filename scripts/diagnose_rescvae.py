"""CPU-only visual diagnostics for a trained ResCVAE checkpoint."""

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
from models.rescvae import ResidualConditionalVAE


def save_grid(images, path, nrow):
    image_size = images[0].shape[-1]
    nrows = math.ceil(len(images) / nrow)
    padding = 4

    canvas = Image.new(
        "RGB",
        (
            nrow * image_size + (nrow + 1) * padding,
            nrows * image_size + (nrows + 1) * padding,
        ),
        color=(35, 35, 35),
    )

    for index, tensor in enumerate(images):
        tensor = tensor.detach().cpu().float().clamp(-1, 1)
        array = ((tensor + 1) * 127.5).round().byte()
        image = Image.fromarray(array.permute(1, 2, 0).numpy(), mode="RGB")

        row, col = divmod(index, nrow)
        canvas.paste(
            image,
            (
                padding + col * (image_size + padding),
                padding + row * (image_size + padding),
            ),
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def collect_examples(dataset, n_per_class, num_classes):
    buckets = [[] for _ in range(num_classes)]

    for index in range(len(dataset)):
        image, label = dataset[index]
        label = int(label)

        if len(buckets[label]) < n_per_class:
            buckets[label].append(image)

        if all(len(bucket) == n_per_class for bucket in buckets):
            break

    if any(len(bucket) < n_per_class for bucket in buckets):
        raise ValueError("Insufficient examples in one or more classes.")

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
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the ResCVAE checkpoint.",
    )
    parser.add_argument("--n-per-class", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.n_per_class <= 0:
        raise ValueError("--n-per-class must be positive.")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = load_checkpoint(checkpoint_path, device="cpu")
    config = checkpoint["config"]["model"]

    model = ResidualConditionalVAE(
        num_classes=config["num_classes"],
        latent_channels=config["latent_channels"],
        embedding_dim=config["embedding_dim"],
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    dataset = DefectDataset(
        list_file=str(ROOT / "data_prep/train20.csv"),
        data_root=str(ROOT / "data"),
        classes_file=str(ROOT / "configs/classes.json"),
        image_size=64,
    )

        # Measure aggregate posterior statistics over the full training set.
    all_images = torch.stack(
        [dataset[i][0] for i in range(len(dataset))]
    )
    all_labels = torch.tensor(
        [int(dataset[i][1]) for i in range(len(dataset))],
        dtype=torch.long,
    )

    posterior_means = []
    posterior_logvars = []

    for start in range(0, len(all_images), 16):
        batch_x = all_images[start:start + 16]
        batch_y = all_labels[start:start + 16]

        mu_batch, logvar_batch = model.encode(batch_x, batch_y)
        posterior_means.append(mu_batch)
        posterior_logvars.append(logvar_batch)

    all_mu = torch.cat(posterior_means, dim=0)
    all_logvar = torch.cat(posterior_logvars, dim=0)

        # Correlations between flattened posterior-mean dimensions.
    flat_mu = all_mu.flatten(start_dim=1).double()

    centered = flat_mu - flat_mu.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / (flat_mu.shape[0] - 1)

    variance = covariance.diag().clamp_min(1e-12)
    std = variance.sqrt()

    correlation = covariance / (std[:, None] * std[None, :])
    correlation = correlation.clamp(-1.0, 1.0)

    off_diagonal = ~torch.eye(
        correlation.shape[0], dtype=torch.bool
    )
    abs_corr = correlation[off_diagonal].abs()

    print("\n===== LATENT MEAN CORRELATIONS =====")
    print(f"Mean absolute correlation: {abs_corr.mean().item():.4f}")
    print(f"Maximum absolute correlation: {abs_corr.max().item():.4f}")
    print(
        f"Fraction |r| > 0.5: "
        f"{(abs_corr > 0.5).double().mean().item():.4%}"
    )


        # Per-channel aggregate posterior statistics.
    channel_mean = all_mu.mean(dim=(0, 2, 3))

    channel_variance = (
        (all_logvar.exp() + all_mu.square()).mean(dim=(0, 2, 3))
        - channel_mean.square()
    )

    channel_std = channel_variance.clamp_min(0).sqrt()

    print("\n===== PER-CHANNEL LATENT STATISTICS =====")
    for channel in range(model.latent_channels):
        print(
            f"Channel {channel:02d}: "
            f"mean={channel_mean[channel].item():+.4f}, "
            f"std={channel_std[channel].item():.4f}"
        )

    aggregate_mean = all_mu.mean()

        # Posterior variance diagnostics.
    posterior_var = all_logvar.exp()

    print("\n===== POSTERIOR VARIANCE STATISTICS =====")
    print(f"Mean variance     : {posterior_var.mean().item():.6f}")
    print(f"Median variance   : {posterior_var.median().item():.6f}")
    print(f"Minimum variance  : {posterior_var.min().item():.6f}")
    print(f"Maximum variance  : {posterior_var.max().item():.6f}")
    print(f"Mean std          : {posterior_var.sqrt().mean().item():.6f}")
    print(f"Fraction var < 0.1: {(posterior_var < 0.1).float().mean().item():.2%}")
    print(f"Fraction var > 1.0: {(posterior_var > 1.0).float().mean().item():.2%}")
    aggregate_variance = (
        (all_logvar.exp() + all_mu.square()).mean()
        - aggregate_mean.square()
    )

    mean_kl = 0.5 * (
        all_mu.square() + all_logvar.exp()
        - 1.0 - all_logvar
    ).mean()



    print("\n===== PER-CLASS LATENT STATISTICS =====")

    for class_idx in range(model.num_classes):
        mask = all_labels == class_idx
        class_mu = all_mu[mask]
        class_logvar = all_logvar[mask]

        class_mean = class_mu.mean()
        class_std = (
            (class_logvar.exp() + class_mu.square()).mean()
            - class_mean.square()
        ).sqrt()

        print(
            f"Class {class_idx}: "
            f"mean={class_mean.item():.4f}, "
            f"std={class_std.item():.4f}"
        )


    print("\n===== LATENT DISTRIBUTION =====")
    print(f"Posterior aggregate mean : {aggregate_mean.item():.4f}")
    print(f"Posterior aggregate std  : {aggregate_variance.sqrt().item():.4f}")
    print(f"Mean posterior KL/dim    : {mean_kl.item():.4f}")
    print(f"Prior mean               : 0.0000")
    print(f"Prior std                : 1.0000")

    real, labels = collect_examples(
        dataset,
        args.n_per_class,
        model.num_classes,
    )

    # Deterministic posterior-mean reconstruction.
    mu, logvar = model.encode(real, labels)

    # Posterior mean reconstruction.
    reconstructed = model.decode(mu, labels)

    # Stochastic posterior samples.
    posterior_z = model.reparameterize(mu, logvar)
    posterior_samples = model.decode(posterior_z, labels)


        # Interpolate between posterior means and standard-normal prior.
    output_dir = ROOT / "results/rescvae_diagnostics/size20"
    interpolation_dir = output_dir / "latent_interpolation"
    interpolation_dir.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)

    epsilon = torch.randn(
        mu.shape,
        generator=generator,
        dtype=mu.dtype,
    )

    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]

    for alpha in alphas:
        z_alpha = (1.0 - alpha) * mu + alpha * epsilon
        images_alpha = model.decode(z_alpha, labels)

        save_grid(
            list(images_alpha),
            interpolation_dir / f"alpha_{alpha:.2f}.png",
            nrow=args.n_per_class,
        )

    print(f"Latent interpolation saved to: {interpolation_dir}")

    paired = []
    for original, reconstruction in zip(real, reconstructed):
        paired.extend([original, reconstruction])

    
    save_grid(paired, output_dir / "reconstructions.png", nrow=8)

    save_grid(
        list(posterior_samples),
        output_dir / "posterior_samples.png",
        nrow=args.n_per_class,
    )

    reconstruction_mse = torch.mean((real - reconstructed) ** 2).item()

    # Generate from the standard-normal prior.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)

    prior_images = []
    for class_idx in range(model.num_classes):
        y = torch.full(
            (args.n_per_class,),
            class_idx,
            dtype=torch.long,
        )
        z = torch.randn(
            args.n_per_class,
            model.latent_channels,
            model.latent_size,
            model.latent_size,
            generator=generator,
        )
        prior_images.extend(model.decode(z, y))

    save_grid(
        prior_images,
        output_dir / "prior_samples.png",
        nrow=args.n_per_class,
    )

    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_epoch": checkpoint.get("best_epoch"),
        "best_val_loss": checkpoint.get("best_val_loss"),
        "device": "cpu",
        "latent_shape_per_image": [
            model.latent_channels,
            model.latent_size,
            model.latent_size,
        ],
        "n_per_class": args.n_per_class,
        "reconstruction_mse": reconstruction_mse,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metadata.json").open("w") as file:
        json.dump(metadata, file, indent=2)

    print("ResCVAE diagnostics completed (CPU).")
    print(f"Reconstruction MSE: {reconstruction_mse:.6f}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()

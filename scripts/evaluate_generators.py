"""Evaluate generated defect datasets using KID and coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data_pipeline.loaders import create_dataloader
from evaluation.classifier import DefectClassifier
from evaluation.metrics import kid_score, compute_generative_metrics


CLASSES = [
    "No Defect",
    "Spaghetti",
    "Stringing",
    "Warping",
    "Layer Shifting",
    "Under Extrusion",
]

GENERATORS = {
    "vae_20": "synth/full/vae_20",
    "ddpm_20": "synth/full/ddpm_20",
    "vae_100": "synth/full/vae_100",
    "ddpm_100": "synth/full/ddpm_100",
}


def load_classifier(checkpoint_path, device):
    model = DefectClassifier(num_classes=len(CLASSES)).to(device)
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def extract_loader_features(model, loader, device):
    features_by_class = {i: [] for i in range(len(CLASSES))}

    with torch.no_grad():
        for images, labels in loader:
            features = model.extract_features(images.to(device))
            features = features.cpu().numpy()

            for feature, label in zip(features, labels.numpy()):
                features_by_class[int(label)].append(feature)

    return {
        cls: np.asarray(values, dtype=np.float64)
        for cls, values in features_by_class.items()
    }


def extract_csv_features(model, csv_path, device, batch_size, data_root):
    loader = create_dataloader(
        list_file=csv_path,
        batch_size=batch_size,
        shuffle=False,
        data_root=data_root,
        num_workers=2,
    )
    return extract_loader_features(model, loader, device)


def extract_generated_features(model, dataset_dir, device, batch_size):
    """Load PNGs from class-named folders using DefectDataset preprocessing."""
    dataset_dir = Path(dataset_dir)
    features_by_class = {i: [] for i in range(len(CLASSES))}

    for class_id, class_name in enumerate(CLASSES):
        class_dir = dataset_dir / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                "Missing class directory: {}".format(class_dir)
            )

        image_paths = sorted(class_dir.glob("*.png"))

        if not image_paths:
            raise ValueError("No PNG images found in {}".format(class_dir))

        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start:start + batch_size]
            images = []

            for path in batch_paths:
                image = Image.open(path).convert("RGB")
                image = image.resize((64, 64), Image.Resampling.BICUBIC)
                array = np.asarray(image, dtype=np.float32)
                tensor = torch.from_numpy(array).permute(2, 0, 1)
                tensor = tensor / 127.5 - 1.0
                images.append(tensor)

            batch = torch.stack(images).to(device)

            with torch.no_grad():
                features = model.extract_features(batch)

            features_by_class[class_id].append(
                features.cpu().numpy()
            )

        features_by_class[class_id] = np.concatenate(
            features_by_class[class_id], axis=0
        )

        if len(features_by_class[class_id]) != 200:
            raise ValueError(
                "{} has {} images; expected 200.".format(
                    class_name, len(features_by_class[class_id])
                )
            )

    return features_by_class


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test", default="data_prep/test.csv")
    parser.add_argument("--val", default="data_prep/val.csv")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--output",
        default="evaluation/results/generative_metrics.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = load_classifier(args.checkpoint, device)

    print("Extracting real test features...")
    real_test = extract_csv_features(
        model, args.test, device, args.batch_size, args.data_root
    )

    print("Extracting real validation features...")
    real_val = extract_csv_features(
        model, args.val, device, args.batch_size, args.data_root
    )

    results = {
        "feature_extractor": args.checkpoint,
        "feature_dimension": 512,
        "classes": CLASSES,
        "generators": {},
        "real_test_vs_validation_kid": {},
    }

    all_test = np.concatenate(
        [real_test[i] for i in range(len(CLASSES))]
    )
    all_val = np.concatenate(
        [real_val[i] for i in range(len(CLASSES))]
    )

    print("Computing real test vs validation KID...")
    results["real_test_vs_validation_kid"]["overall"] = kid_score(
        all_test, all_val, seed=args.seed
    )

    for class_id, class_name in enumerate(CLASSES):
        results["real_test_vs_validation_kid"][class_name] = kid_score(
            real_test[class_id], real_val[class_id], seed=args.seed
        )

    for generator_name, dataset_dir in GENERATORS.items():
        print("\nEvaluating:", generator_name)

        generated = extract_generated_features(
            model, dataset_dir, device, args.batch_size
        )

        generator_results = {"per_class": {}}

        for class_id, class_name in enumerate(CLASSES):
            metrics = compute_generative_metrics(
                real_test_features=real_test[class_id],
                generated_features=generated[class_id],
                real_validation_features=real_val[class_id],
                seed=args.seed,
            )
            generator_results["per_class"][class_name] = metrics

            print(
                "{}: KID={:.6f} +/- {:.6f}, Coverage={:.4f}".format(
                    class_name,
                    metrics["kid_mean"],
                    metrics["kid_std"],
                    metrics["coverage"],
                )
            )

        generator_results["macro_coverage"] = float(np.mean([
            generator_results["per_class"][name]["coverage"]
            for name in CLASSES
        ]))

        all_generated = np.concatenate(
            [generated[i] for i in range(len(CLASSES))]
        )

        overall_kid = kid_score(
            all_test, all_generated, seed=args.seed
        )
        generator_results["overall_kid"] = overall_kid
        results["generators"][generator_name] = generator_results

        print("Macro coverage:", generator_results["macro_coverage"])
        print(
            "Overall KID: {:.6f} +/- {:.6f}".format(
                overall_kid["mean"], overall_kid["std"]
            )
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        json.dump(results, file, indent=2)

    print("\nSaved results to:", output_path)


if __name__ == "__main__":
    main()

"""Evaluate feature-space and exact-pixel memorization for generated datasets."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data_pipeline.loaders import create_dataloader
from evaluation.classifier import DefectClassifier
from evaluation.memorization import analyze_memorization


CLASSES = [
    "No Defect",
    "Spaghetti",
    "Stringing",
    "Warping",
    "Layer Shifting",
    "Under Extrusion",
]

GENERATORS = {
    "vae_20": ("synth/full/vae_20", "data_prep/train20.csv"),
    "ddpm_20": ("synth/full/ddpm_20", "data_prep/train20.csv"),
    "vae_100": ("synth/full/vae_100", "data_prep/train100.csv"),
    "ddpm_100": ("synth/full/ddpm_100", "data_prep/train100.csv"),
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
            for feature, label in zip(features.cpu().numpy(), labels.numpy()):
                features_by_class[int(label)].append(feature)

    return {
        cls: np.asarray(values, dtype=np.float64)
        for cls, values in features_by_class.items()
    }


def resolve_real_paths(csv_path, data_root):
    """Return image paths grouped by class, preserving CSV order."""
    paths_by_class = {i: [] for i in range(len(CLASSES))}
    class_to_id = {name: i for i, name in enumerate(CLASSES)}

    with open(csv_path, newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            class_name = row["cls"]
            if class_name not in class_to_id:
                raise ValueError("Unknown class in CSV: " + class_name)

            path = Path(row["path"])
            if not path.is_absolute():
                path = Path(data_root) / path

            if not path.is_file():
                raise FileNotFoundError(path)

            paths_by_class[class_to_id[class_name]].append(path)

    return paths_by_class


def extract_generated_features_and_paths(model, dataset_dir, device, batch_size):
    dataset_dir = Path(dataset_dir)
    features_by_class = {}
    paths_by_class = {}

    for class_id, class_name in enumerate(CLASSES):
        class_dir = dataset_dir / class_name
        image_paths = sorted(class_dir.glob("*.png"))

        if not image_paths:
            raise ValueError("No PNG images found in {}".format(class_dir))

        batches = []
        for start in range(0, len(image_paths), batch_size):
            tensors = []

            for path in image_paths[start:start + batch_size]:
                with Image.open(path) as image:
                    image = image.convert("RGB").resize(
                        (64, 64), Image.Resampling.BICUBIC
                    )
                    array = np.asarray(image, dtype=np.float32)

                tensor = torch.from_numpy(array).permute(2, 0, 1)
                tensors.append(tensor / 127.5 - 1.0)

            batch = torch.stack(tensors).to(device)

            with torch.no_grad():
                batches.append(model.extract_features(batch).cpu().numpy())

        features_by_class[class_id] = np.concatenate(batches, axis=0)
        paths_by_class[class_id] = image_paths

        if len(image_paths) != 200:
            raise ValueError(
                "{} has {} images; expected 200.".format(
                    class_name, len(image_paths)
                )
            )

    return features_by_class, paths_by_class


def pixel_hash(path):
    """Hash decoded RGB pixels after the common 64x64 preprocessing."""
    with Image.open(path) as image:
        image = image.convert("RGB").resize(
            (64, 64), Image.Resampling.BICUBIC
        )
        return hashlib.sha256(image.tobytes()).hexdigest()


def exact_duplicate_report(real_paths, generated_paths):
    real_hashes = {}
    for index, path in enumerate(real_paths):
        real_hashes.setdefault(pixel_hash(path), []).append(index)

    duplicate_pairs = []
    for generated_index, path in enumerate(generated_paths):
        digest = pixel_hash(path)
        if digest in real_hashes:
            for real_index in real_hashes[digest]:
                duplicate_pairs.append({
                    "generated_index": generated_index,
                    "real_train_index": real_index,
                    "generated_path": str(path),
                    "real_train_path": str(real_paths[real_index]),
                    "sha256": digest,
                })

    return duplicate_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--output",
        default="evaluation/results/memorization_metrics.json",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = load_classifier(args.checkpoint, device)
    results = {
        "feature_extractor": args.checkpoint,
        "feature_dimension": 512,
        "threshold_definition": "1st percentile of real train-to-train nearest-neighbor distances, excluding self",
        "classes": CLASSES,
        "generators": {},
    }

    real_cache = {}

    for generator_name, (generated_dir, train_csv) in GENERATORS.items():
        size = 20 if generator_name.endswith("_20") else 100
        print("\nEvaluating:", generator_name)

        if size not in real_cache:
            loader = create_dataloader(
                list_file=train_csv,
                batch_size=args.batch_size,
                shuffle=False,
                data_root=args.data_root,
                num_workers=2,
            )
            real_cache[size] = extract_loader_features(model, loader, device)

        real_features = real_cache[size]

        real_paths = resolve_real_paths(train_csv, args.data_root)
        generated_features, generated_paths = (
            extract_generated_features_and_paths(
                model, generated_dir, device, args.batch_size
            )
        )

        generator_result = {"per_class": {}, "exact_duplicates": {}, "flagged_pairs": {}}
        all_pairs = []

        for class_id, class_name in enumerate(CLASSES):
            analysis = analyze_memorization(
                real_features[class_id],
                generated_features[class_id],
            )

            nearest_indices = analysis.pop("nearest_train_indices")
            generated_distances = analysis.pop("generated_nn_distances")

            generator_result["per_class"][class_name] = analysis

            threshold = analysis["threshold_tau"]
            generator_result["flagged_pairs"][class_name] = [
                {
                    "generated_path": str(generated_paths[class_id][i]),
                    "real_train_path": str(real_paths[class_id][int(nearest_indices[i])]),
                    "distance": float(generated_distances[i]),
                    "threshold": threshold,
                }
                for i in range(len(generated_distances))
                if generated_distances[i] < threshold
            ]

            duplicates = exact_duplicate_report(
                real_paths[class_id], generated_paths[class_id]
            )
            generator_result["exact_duplicates"][class_name] = {
                "count": len(duplicates),
                "pairs": duplicates,
            }

            for gen_index, (real_index, distance) in enumerate(
                zip(nearest_indices, generated_distances)
            ):
                all_pairs.append({
                    "class": class_name,
                    "distance": float(distance),
                    "generated_path": str(
                        generated_paths[class_id][gen_index]
                    ),
                    "real_train_path": str(
                        real_paths[class_id][int(real_index)]
                    ),
                })

            print(
                "{}: tau={:.6f}, below_tau={:.2%}, min_distance={:.6f}, exact_duplicates={}".format(
                    class_name,
                    analysis["threshold_tau"],
                    analysis["fraction_below_tau"],
                    analysis["generated_nn_min"],
                    len(duplicates),
                )
            )

        all_pairs.sort(key=lambda item: item["distance"])
        generator_result["top_10_closest_pairs"] = all_pairs[:10]

        results["generators"][generator_name] = generator_result

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as file:
        json.dump(results, file, indent=2)

    print("\nSaved results to:", output_path)


if __name__ == "__main__":
    main()

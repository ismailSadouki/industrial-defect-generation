import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

import torch
import yaml

from common.core import get_device
from data_pipeline import create_dataloader
from evaluation.classifier import DefectClassifier, evaluate_classifier


# Explicit mapping reconstructed from the sequential training batches.
RUNS = {
    ("real", 20): [
        "20261230-184015",
        "20261230-184254",
        "20261230-184452",
    ],
    ("real", 100): [
        "20261230-184537",
        "20261230-184708",
        "20261230-184852",
    ],
    ("vae", 20): [
        "20261230-213343",
        "20261230-213536",
        "20261230-213738",
    ],
    ("ddpm", 20): [
        "20261230-214005",
        "20261230-214239",
        "20261230-214443",
    ],
    ("oversample", 20): [
        "20261230-214827",
        "20261230-215223",
        "20261230-215514",
    ],
    ("vae", 100): [
        "20261230-215955",
        "20261230-220151",
        "20261230-220416",
    ],
    ("ddpm", 100): [
        "20261230-220611",
        "20261230-220837",
        "20261230-221036",
    ],
    ("oversample", 100): [
        "20261230-221312",
        "20261230-221612",
        "20261230-221901",
    ],
}


def load_class_names(path="configs/classes.json"):
    mapping = json.loads(Path(path).read_text())
    return [
        name for name, _ in sorted(
            mapping.items(), key=lambda item: item[1]
        )
    ]


def resolve_runs():
    resolved = []

    for (condition, size), timestamps in RUNS.items():
        for seed, timestamp in enumerate(timestamps):
            run_name = (
                f"classifier__size{size}__seed{seed}__{timestamp}"
            )
            run_dir = Path("runs") / run_name
            checkpoint = run_dir / "ckpt_best.pt"

            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"Missing checkpoint: {checkpoint}"
                )

            resolved.append({
                "condition": condition,
                "size": size,
                "seed": seed,
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint),
            })

    if len(resolved) != 24:
        raise RuntimeError(
            f"Expected 24 classifiers, found {len(resolved)}."
        )

    return resolved


def main():
    output_dir = Path("results") / (
        "classifier_test_" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    device = get_device()
    class_names = load_class_names()

    # Resolve and validate every checkpoint before accessing the test set.
    experiments = resolve_runs()

    print(f"Validated {len(experiments)} checkpoints.")
    print("Device:", device)
    print("Test set: data_prep/test.csv")
    print("Output:", output_dir)

    with open("configs/classifier.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    test_loader = create_dataloader(
        list_file="data_prep/test.csv",
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"],
        seed=42,
    )

    results = []

    for i, experiment in enumerate(experiments, start=1):
        print(
            f"\n[{i}/{len(experiments)}] "
            f"{experiment['condition']} | "
            f"size={experiment['size']} | "
            f"seed={experiment['seed']}"
        )

        checkpoint = torch.load(
            experiment["checkpoint"],
            map_location="cpu",
            weights_only=False,
        )

        if checkpoint["size"] != experiment["size"]:
            raise ValueError("Checkpoint size does not match run mapping.")
        if checkpoint["seed"] != experiment["seed"]:
            raise ValueError("Checkpoint seed does not match run mapping.")

        model = DefectClassifier(
            num_classes=len(class_names)
        ).to(device)

        model.load_state_dict(checkpoint["model_state_dict"])

        metrics = evaluate_classifier(
            model=model,
            dataloader=test_loader,
            device=device,
            class_names=class_names,
        )

        record = {
            **experiment,
            "best_epoch": checkpoint["epoch"],
            "best_val_macro_f1": checkpoint["metrics"]["macro_f1"],
            "test_metrics": metrics,
        }
        results.append(record)

        print(
            f"Test accuracy={metrics['accuracy']:.4f} | "
            f"macro-F1={metrics['macro_f1']:.4f} | "
            f"balanced accuracy={metrics['balanced_accuracy']:.4f}"
        )

        del model
        del checkpoint

    # Save individual experiment results.
    with (output_dir / "per_run_results.json").open("w") as f:
        json.dump(results, f, indent=2)

    # Aggregate the three independent seeds for each condition and size.
    metric_names = [
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "loss",
    ]

    aggregate = []

    for condition in ("real", "vae", "ddpm", "oversample"):
        for size in (20, 100):
            group = [
                r for r in results
                if r["condition"] == condition and r["size"] == size
            ]

            if len(group) != 3:
                raise RuntimeError(
                    f"Expected 3 seeds for {condition}, size={size}; "
                    f"found {len(group)}."
                )

            row = {
                "condition": condition,
                "size": size,
                "n_seeds": len(group),
            }

            for metric in metric_names:
                values = [
                    r["test_metrics"][metric] for r in group
                ]
                row[f"{metric}_mean"] = statistics.mean(values)
                row[f"{metric}_std"] = statistics.stdev(values)

            aggregate.append(row)

    with (output_dir / "aggregate_results.json").open("w") as f:
        json.dump(aggregate, f, indent=2)

    with (output_dir / "aggregate_results.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(aggregate[0].keys())
        )
        writer.writeheader()
        writer.writerows(aggregate)

    with (output_dir / "per_run_results.csv").open(
        "w", newline=""
    ) as f:
        fields = [
            "condition", "size", "seed", "best_epoch",
            "best_val_macro_f1", "accuracy", "macro_f1",
            "balanced_accuracy", "loss",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for r in results:
            writer.writerow({
                "condition": r["condition"],
                "size": r["size"],
                "seed": r["seed"],
                "best_epoch": r["best_epoch"],
                "best_val_macro_f1": r["best_val_macro_f1"],
                **{
                    metric: r["test_metrics"][metric]
                    for metric in metric_names
                },
            })

    print("\n" + "=" * 75)
    print("FINAL TEST RESULTS: MEAN ± STD OVER 3 SEEDS")
    print("=" * 75)

    for row in aggregate:
        print(
            f"{row['condition']:10s} | size={row['size']:3d} | "
            f"accuracy={row['accuracy_mean']:.4f} ± "
            f"{row['accuracy_std']:.4f} | "
            f"macro-F1={row['macro_f1_mean']:.4f} ± "
            f"{row['macro_f1_std']:.4f} | "
            f"balanced-acc={row['balanced_accuracy_mean']:.4f} ± "
            f"{row['balanced_accuracy_std']:.4f}"
        )

    print("\nEvaluation completed.")
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()

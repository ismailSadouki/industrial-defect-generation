import json
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np

SOURCE = Path("results/classifier_test_20261230-222726/per_run_results.json")
OUT = Path("results/classifier_test_20261230-222726/per_class_analysis")
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "No Defect", "Spaghetti", "Stringing",
    "Warping", "Layer Shifting", "Under Extrusion",
]
CONDITIONS = ["real", "vae", "ddpm", "oversample"]
SIZES = [20, 100]

results = json.loads(SOURCE.read_text())

rows = []

for size in SIZES:
    for condition in CONDITIONS:
        group = [
            r for r in results
            if r["size"] == size and r["condition"] == condition
        ]
        assert len(group) == 3, (
            f"Expected 3 seeds for {condition}, size={size}; "
            f"found {len(group)}"
        )

        for cls in CLASSES:
            for metric in ("precision", "recall", "f1"):
                values = [
                    r["test_metrics"]["per_class"][cls][metric]
                    for r in group
                ]
                rows.append({
                    "size": size,
                    "condition": condition,
                    "class": cls,
                    "metric": metric,
                    "mean": mean(values),
                    "std": stdev(values),
                })

        # Mean confusion matrix across seeds; rows=true, columns=predicted.
        matrices = np.array([
            r["test_metrics"]["confusion_matrix"] for r in group
        ], dtype=float)
        avg_matrix = matrices.mean(axis=0)

        np.savetxt(
            OUT / f"confusion_{condition}_{size}.csv",
            avg_matrix,
            delimiter=",",
            fmt="%.3f",
        )

        if size == 20:
            fig, ax = plt.subplots(figsize=(8, 7))
            im = ax.imshow(avg_matrix, cmap="Blues")
            ax.set(
                xticks=range(6), yticks=range(6),
                xticklabels=CLASSES, yticklabels=CLASSES,
                xlabel="Predicted class",
                ylabel="True class",
                title=f"{condition.upper()} — size 20 (mean over 3 seeds)",
            )
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
            for i in range(6):
                for j in range(6):
                    ax.text(j, i, f"{avg_matrix[i, j]:.1f}",
                            ha="center", va="center")
            fig.colorbar(im, ax=ax, label="Mean sample count")
            fig.tight_layout()
            fig.savefig(OUT / f"confusion_{condition}_20.png", dpi=180)
            plt.close(fig)

with (OUT / "per_class_metrics.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=[
        "size", "condition", "class", "metric", "mean", "std"
    ])
    writer.writeheader()
    writer.writerows(rows)

print("\nPER-CLASS TEST METRICS: SIZE 20")
print("=" * 95)

for cls in CLASSES:
    print(f"\n{cls}")
    for condition in CONDITIONS:
        values = {
            r["metric"]: r
            for r in rows
            if r["size"] == 20
            and r["condition"] == condition
            and r["class"] == cls
        }
        print(
            f"{condition:10s} | "
            f"P={values['precision']['mean']:.3f}±{values['precision']['std']:.3f} "
            f"R={values['recall']['mean']:.3f}±{values['recall']['std']:.3f} "
            f"F1={values['f1']['mean']:.3f}±{values['f1']['std']:.3f}"
        )

print("\nSaved analysis to:", OUT)

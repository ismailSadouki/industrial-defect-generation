import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results/classifier_test_20261230-222726"
PER_RUN_JSON = RESULTS_DIR / "per_run_results.json"
PER_CLASS_DIR = RESULTS_DIR / "per_class_analysis"

REPORT_DIR = ROOT / "reports"
FIGURE_DIR = ROOT / "figures"

CONDITIONS = ["real", "vae", "ddpm", "oversample"]
SIZES = [20, 100]
CLASSES = [
    "No Defect",
    "Spaghetti",
    "Stringing",
    "Warping",
    "Layer Shifting",
    "Under Extrusion",
]
METRICS = [
    ("macro_f1", "Macro-F1"),
    ("balanced_accuracy", "Balanced Accuracy"),
    ("accuracy", "Accuracy"),
]


def load_json(path):
    with path.open() as f:
        return json.load(f)


def load_best_validation_metrics(record):
    """Read validation metrics at the checkpoint's best epoch."""
    run_dir = Path(record["run_dir"])

    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir

    log_path = run_dir / "metrics.jsonl"

    if not log_path.exists():
        raise FileNotFoundError(f"Missing training log: {log_path}")

    best_epoch = record.get("best_epoch")
    if best_epoch is None:
        raise ValueError(f"Missing best_epoch for {run_dir}")

    matching_record = None

    with log_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            epoch_record = json.loads(line)

            if int(epoch_record["epoch"]) == int(best_epoch):
                matching_record = epoch_record
                break

    if matching_record is None:
        raise ValueError(
            f"Best epoch {best_epoch} not found in {log_path}"
        )

    return {
        "macro_f1": matching_record["val_macro_f1"],
        "balanced_accuracy": matching_record["val_balanced_accuracy"],
        "accuracy": matching_record["val_accuracy"],
    }


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def fmt(values):
    mean, std = mean_std(values)
    return f"{mean:.4f} ± {std:.4f}"


def load_confusion_matrix(condition, size):
    path = PER_CLASS_DIR / f"confusion_{condition}_{size}.csv"

    if not path.exists():
        return None

    return np.loadtxt(path, delimiter=",", dtype=float)


def save_confusion_plot(matrix, condition, size):
    if matrix is None:
        return None

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Confusion Matrix — {condition.upper()}, train{size}",
    )

    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")

    threshold = matrix.max() / 2 if matrix.size else 0

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, f"{matrix[i, j]:.1f}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
                fontsize=8,
            )

    fig.tight_layout()

    output = FIGURE_DIR / f"confusion_{condition}_{size}.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)

    return output


def save_metric_plots(groups):
    for metric_key, metric_label in METRICS:
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(CONDITIONS))
        width = 0.34

        for i, size in enumerate(SIZES):
            means = []
            stds = []

            for condition in CONDITIONS:
                values = [
                    r["test"][metric_key]
                    for r in groups[(condition, size)]
                ]
                mean, std = mean_std(values)
                means.append(mean)
                stds.append(std)

            positions = x + (i - 0.5) * width

            ax.bar(
                positions,
                means,
                width,
                yerr=stds,
                capsize=4,
                label=f"train{size}",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(CONDITIONS)
        ax.set_ylabel(metric_label)
        ax.set_title(f"Test {metric_label} by Training Condition")
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            FIGURE_DIR / f"classification_test_{metric_key}.png",
            dpi=180,
        )
        plt.close(fig)


def main():
    if not PER_RUN_JSON.exists():
        raise FileNotFoundError(PER_RUN_JSON)

    records = load_json(PER_RUN_JSON)

    if len(records) != 24:
        raise ValueError(
            f"Expected 24 evaluated runs, found {len(records)}. "
            "Check the input before generating the report."
        )

    groups = defaultdict(list)
    seeds_seen = defaultdict(set)

    for record in records:
        condition = record["condition"]
        size = int(record["size"])
        seed = int(record["seed"])

        if condition not in CONDITIONS or size not in SIZES:
            raise ValueError(
                f"Unexpected experiment: {condition}, size={size}"
            )

        key = (condition, size)

        if seed in seeds_seen[key]:
            raise ValueError(f"Duplicate seed {seed} for {key}")

        seeds_seen[key].add(seed)

        val = load_best_validation_metrics(record)
        test = record["test_metrics"]

        groups[key].append({
            "seed": seed,
            "val": val,
            "test": {
                "macro_f1": test["macro_f1"],
                "balanced_accuracy": test["balanced_accuracy"],
                "accuracy": test["accuracy"],
            },
            "per_class": test["per_class"],
        })

    for key, runs in groups.items():
        if len(runs) != 3:
            raise ValueError(
                f"Expected 3 seeds for {key}, found {len(runs)}"
            )

    # Save an aggregated CSV.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "classification_summary.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "condition", "size", "metric",
            "val_mean", "val_std", "test_mean", "test_std",
        ])

        for condition in CONDITIONS:
            for size in SIZES:
                runs = groups[(condition, size)]

                for metric_key, metric_label in METRICS:
                    val_values = [
                        r["val"][metric_key] for r in runs
                    ]
                    test_values = [
                        r["test"][metric_key] for r in runs
                    ]

                    val_mean, val_std = mean_std(val_values)
                    test_mean, test_std = mean_std(test_values)

                    writer.writerow([
                        condition, size, metric_key,
                        val_mean, val_std,
                        test_mean, test_std,
                    ])

    # Generate plots.
    save_metric_plots(groups)

    # Build the Markdown report.
    lines = [
        "# Classification Experiment Results",
        "",
        "## Experimental protocol",
        "",
        "- Classifier: ResNet-18.",
        "- Classes: six defect categories.",
        "- Training subsets: 20 or 100 real images per class.",
        "- Conditions: real, VAE augmentation, DDPM augmentation, "
        "and size-matched oversampling.",
        "- Three random seeds per condition and training size.",
        "- Primary metric: macro-F1.",
        "- Results are reported as mean ± sample standard deviation "
        "across the three seeds.",
        "- Test metrics are read from the existing evaluation results. "
        "No test evaluation or model training was performed by this script.",
        "",
        "## Aggregate results",
        "",
        "| Condition | Size | Val Macro-F1 | Test Macro-F1 | "
        "Val Balanced Acc. | Test Balanced Acc. | "
        "Val Accuracy | Test Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for condition in CONDITIONS:
        for size in SIZES:
            runs = groups[(condition, size)]

            values = {}
            for split in ("val", "test"):
                for metric_key, _ in METRICS:
                    values[(split, metric_key)] = fmt([
                        r[split][metric_key] for r in runs
                    ])

            lines.append(
                f"| {condition} | {size} "
                f"| {values[('val', 'macro_f1')]} "
                f"| {values[('test', 'macro_f1')]} "
                f"| {values[('val', 'balanced_accuracy')]} "
                f"| {values[('test', 'balanced_accuracy')]} "
                f"| {values[('val', 'accuracy')]} "
                f"| {values[('test', 'accuracy')]} |"
            )

    # Per-class test recall for scarce-data setting.
    lines += [
        "",
        "## Per-class test recall — train20",
        "",
        "| Class | Real | VAE | DDPM | Oversample |",
        "|---|---:|---:|---:|---:|",
    ]

    for class_name in CLASSES:
        row = [class_name]

        for condition in CONDITIONS:
            recalls = [
                r["per_class"][class_name]["recall"]
                for r in groups[(condition, 20)]
            ]
            row.append(fmt(recalls))

        lines.append("| " + " | ".join(row) + " |")

    # Confusion matrices.
    lines += [
        "",
        "## Confusion matrices",
        "",
        "The following matrices are aggregated across the three seeds.",
        "Values are mean cell counts, so they may be fractional.",
        "",
    ]

    for size in SIZES:
        lines += [f"### train{size}", ""]

        for condition in CONDITIONS:
            matrix = load_confusion_matrix(condition, size)
            if matrix is None:
                lines.append(
                    f"- {condition}: confusion matrix file not found."
                )
                continue

            plot_path = save_confusion_plot(matrix, condition, size)
            relative_path = (
                Path("..") / plot_path.relative_to(ROOT)
            )

            lines.append(
                f"**{condition.upper()}**"
                f"\n\n![{condition} confusion matrix]({relative_path.as_posix()})"
                f"\n"
            )

    # Metric figures.
    lines += [
        "",
        "## Test metric plots",
        "",
    ]

    for metric_key, metric_label in METRICS:
        image_path = f"../figures/classification_test_{metric_key}.png"
        lines.append(
            f"### {metric_label}\n\n"
            f"![Test {metric_label}]({image_path})\n"
        )

    # Interpretation based on the already-computed test results.
    lines += [
        "",
        "## Interpretation",
        "",
        "The comparison between synthetic augmentation and oversampling "
        "is essential. Oversampling controls for the effect of increasing "
        "the number of training examples without introducing generated images.",
        "",
        "At train20, compare each generator against both the real-only "
        "baseline and the size-matched oversampling control. At train100, "
        "check whether the same effects persist when more real data is available.",
        "",
        "Do not interpret small differences as statistically significant: "
        "only three seeds were used. These results are descriptive.",
        "",
        "## Limitations",
        "",
        "- Results are based on three random seeds.",
        "- The test set was evaluated in the existing dedicated evaluation "
        "run; this aggregation script does not evaluate it again.",
        "- Classification performance alone does not establish the visual "
        "quality or diversity of generated images.",
        "- Duplicate checks may not detect all transformed or semantic duplicates.",
        "",
    ]

    report_path = REPORT_DIR / "results_classification.md"
    report_path.write_text("\n".join(lines))

    print("Aggregation completed.")
    print(f"Report: {report_path.relative_to(ROOT)}")
    print(f"CSV:    {csv_path.relative_to(ROOT)}")
    print(f"Figures: {FIGURE_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

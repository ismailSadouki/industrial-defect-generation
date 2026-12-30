
"""Classification and generative metrics for industrial defect evaluation."""

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.metrics import pairwise_distances


def _to_numpy(values):
    """Convert a NumPy array or PyTorch tensor to a NumPy array."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def compute_classification_metrics(
    y_true,
    y_pred,
    num_classes=6,
    class_names=None,
):
    """Compute aggregate and per-class classification metrics."""
    y_true = _to_numpy(y_true)
    y_pred = _to_numpy(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must both have shape (N,).")
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on an empty dataset.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    labels = list(range(num_classes))

    if not np.isin(y_true, labels).all():
        raise ValueError("y_true contains labels outside the valid range.")
    if not np.isin(y_pred, labels).all():
        raise ValueError("y_pred contains labels outside the valid range.")

    if class_names is None:
        class_names = ["class_{}".format(i) for i in labels]
    if len(class_names) != num_classes:
        raise ValueError("class_names must contain num_classes names.")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
    }


def _validate_features(features, name):
    """Validate a finite, nonempty feature matrix of shape (N, D)."""
    features = _to_numpy(features).astype(np.float64, copy=False)

    if features.ndim != 2:
        raise ValueError("{} must have shape (N, D).".format(name))
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("{} cannot be empty.".format(name))
    if not np.isfinite(features).all():
        raise ValueError("{} contains NaN or infinite values.".format(name))

    return features


def _polynomial_kernel(x, y):
    """Degree-3 polynomial kernel: k(x,y) = (1 + x.y / D)^3."""
    dimension = x.shape[1]
    return (1.0 + (x @ y.T) / dimension) ** 3


def kid_score(
    real_features,
    generated_features,
    n_subsets=10,
    subset_size=None,
    seed=42,
):
    """
    Compute unbiased polynomial-kernel KID (MMD squared).

    Args:
        real_features: Array/tensor (N, D).
        generated_features: Array/tensor (M, D).
        n_subsets: Number of random subset estimates.
        subset_size: Samples per distribution per estimate.
            Defaults to min(N, M).
        seed: Random seed.

    Returns:
        Dictionary with mean, std, and individual subset scores.
    """
    real = _validate_features(real_features, "real_features")
    generated = _validate_features(
        generated_features, "generated_features"
    )

    if real.shape[1] != generated.shape[1]:
        raise ValueError("Feature dimensions must match.")
    if n_subsets < 1:
        raise ValueError("n_subsets must be positive.")

    if subset_size is None:
        subset_size = min(len(real), len(generated))
    subset_size = int(subset_size)

    if subset_size < 2:
        raise ValueError("KID requires at least two samples per subset.")
    if subset_size > min(len(real), len(generated)):
        raise ValueError("subset_size exceeds available samples.")

    rng = np.random.default_rng(seed)
    scores = []

    for _ in range(n_subsets):
        x = real[
            rng.choice(len(real), subset_size, replace=False)
        ]
        y = generated[
            rng.choice(len(generated), subset_size, replace=False)
        ]

        k_xx = _polynomial_kernel(x, x)
        k_yy = _polynomial_kernel(y, y)
        k_xy = _polynomial_kernel(x, y)

        # Unbiased estimate: exclude diagonal self-similarities.
        term_xx = (
            k_xx.sum() - np.trace(k_xx)
        ) / (subset_size * (subset_size - 1))

        term_yy = (
            k_yy.sum() - np.trace(k_yy)
        ) / (subset_size * (subset_size - 1))

        term_xy = 2.0 * k_xy.mean()

        scores.append(float(term_xx + term_yy - term_xy))

    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "scores": scores,
        "subset_size": subset_size,
        "n_subsets": n_subsets,
    }


def _normalize_features(features):
    """L2-normalize each feature vector."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def calibrate_coverage_radius(
    reference_features,
    k=3,
):
    """
    Estimate a class-specific radius from real validation features.

    For every validation sample, find its k-th nearest OTHER
    validation sample. The radius is the mean of these distances.

    Args:
        reference_features: Validation features, shape (N, D).
        k: Neighbor rank (default 3).

    Returns:
        Scalar radius in normalized feature space.
    """
    reference = _validate_features(
        reference_features, "reference_features"
    )

    if len(reference) <= k:
        raise ValueError(
            "Need more than {} reference samples.".format(k)
        )

    reference = _normalize_features(reference)
    distances = pairwise_distances(reference, metric="euclidean")

    # Exclude each point's zero-distance self-match.
    np.fill_diagonal(distances, np.inf)

    kth_distances = np.partition(
        distances, kth=k - 1, axis=1
    )[:, k - 1]

    return float(kth_distances.mean())


def coverage_score(
    real_features,
    generated_features,
    radius,
):
    """
    Compute real-sample coverage by generated samples.

    A real feature is covered if its nearest generated feature
    is within the supplied radius.

    All features are L2-normalized before Euclidean distances.

    Args:
        real_features: Real test features, shape (N, D).
        generated_features: Generated features, shape (M, D).
        radius: Radius calibrated on real validation features.

    Returns:
        Coverage fraction in [0, 1].
    """
    real = _validate_features(real_features, "real_features")
    generated = _validate_features(
        generated_features, "generated_features"
    )

    if real.shape[1] != generated.shape[1]:
        raise ValueError("Feature dimensions must match.")
    if radius < 0:
        raise ValueError("radius must be non-negative.")

    real = _normalize_features(real)
    generated = _normalize_features(generated)

    distances = pairwise_distances(
        real, generated, metric="euclidean"
    )
    nearest_generated = distances.min(axis=1)

    return float(np.mean(nearest_generated <= radius))


def compute_generative_metrics(
    real_test_features,
    generated_features,
    real_validation_features,
    n_subsets=10,
    seed=42,
    k=3,
):
    """
    Compute KID and coverage for one class or a complete dataset.

    KID compares test-real vs generated features.
    Coverage uses a radius calibrated on validation-real features.
    """
    real_test = _validate_features(
        real_test_features, "real_test_features"
    )
    generated = _validate_features(
        generated_features, "generated_features"
    )
    real_validation = _validate_features(
        real_validation_features, "real_validation_features"
    )

    radius = calibrate_coverage_radius(
        real_validation, k=k
    )

    kid = kid_score(
        real_test,
        generated,
        n_subsets=n_subsets,
        seed=seed,
    )

    coverage = coverage_score(
        real_test,
        generated,
        radius=radius,
    )

    return {
        "kid_mean": kid["mean"],
        "kid_std": kid["std"],
        "kid_scores": kid["scores"],
        "coverage": coverage,
        "coverage_radius": radius,
        "n_real_test": len(real_test),
        "n_generated": len(generated),
        "n_real_validation": len(real_validation),
    }

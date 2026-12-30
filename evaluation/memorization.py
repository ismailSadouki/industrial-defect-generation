"""Nearest-neighbor memorization analysis in ResNet feature space."""

import numpy as np
from scipy.spatial.distance import cdist


def normalize_features(features):
    features = np.asarray(features, dtype=np.float64)

    if features.ndim != 2 or len(features) == 0:
        raise ValueError("Features must be a non-empty (N, D) matrix.")

    if not np.isfinite(features).all():
        raise ValueError("Features contain NaN or infinity.")

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def nearest_neighbor_distances(query_features, reference_features):
    """Return each query's distance to its nearest reference feature."""
    query = normalize_features(query_features)
    reference = normalize_features(reference_features)

    if query.shape[1] != reference.shape[1]:
        raise ValueError("Feature dimensions do not match.")

    distances = cdist(query, reference, metric="euclidean")
    indices = np.argmin(distances, axis=1)

    return distances[np.arange(len(query)), indices], indices


def analyze_memorization(real_train_features, generated_features):
    """Compare generated features against same-class real training features."""
    real = normalize_features(real_train_features)
    generated = normalize_features(generated_features)

    if len(real) < 2:
        raise ValueError("At least two real training samples are required.")

    if real.shape[1] != generated.shape[1]:
        raise ValueError("Feature dimensions do not match.")

    real_distances = cdist(real, real, metric="euclidean")
    np.fill_diagonal(real_distances, np.inf)

    real_nn = real_distances.min(axis=1)
    threshold = float(np.percentile(real_nn, 1))

    generated_nn, nearest_indices = nearest_neighbor_distances(
        generated, real
    )

    return {
        "generated_nn_mean": float(np.mean(generated_nn)),
        "generated_nn_median": float(np.median(generated_nn)),
        "generated_nn_q05": float(np.percentile(generated_nn, 5)),
        "generated_nn_min": float(np.min(generated_nn)),
        "threshold_tau": threshold,
        "fraction_below_tau": float(np.mean(generated_nn < threshold)),
        "n_generated": int(len(generated)),
        "n_real_train": int(len(real)),
        "real_nn_mean": float(np.mean(real_nn)),
        "real_nn_median": float(np.median(real_nn)),
        "nearest_train_indices": nearest_indices,
        "generated_nn_distances": generated_nn,
    }

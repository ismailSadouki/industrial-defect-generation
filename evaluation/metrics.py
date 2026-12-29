"""Classification metrics for industrial defect evaluation."""

import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def _to_numpy(values):
    """Convert a NumPy array or PyTorch tensor to a 1D NumPy array."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()

    return np.asarray(values)


def compute_classification_metrics(
    y_true,
    y_pred,
    num_classes=6,
    class_names=None,
):
    """
    Compute classification metrics.

    Args:
        y_true: Ground-truth labels, shape (N,).
        y_pred: Predicted labels, shape (N,).
        num_classes: Number of classes.
        class_names: Optional list of class names, length num_classes.

    Returns:
        Dictionary containing aggregate and per-class metrics.
    """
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
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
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
            y_true,
            y_pred,
            labels=labels,
        ).tolist(),
    }

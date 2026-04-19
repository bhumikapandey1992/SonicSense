"""
Metric helpers for the training loop.

All functions operate on plain Python lists or NumPy arrays so they work
identically whether called inside a training loop or a standalone eval script.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_metrics(
    preds: List[int],
    labels: List[int],
    class_names: List[str],
) -> Dict[str, float]:
    """
    Returns a flat dict of scalar metrics suitable for MLflow logging.

    Keys:
        accuracy          overall accuracy
        f1_macro          unweighted macro-average F1
        f1_weighted       label-frequency-weighted F1
        f1_<class>        per-class F1 for each emotion
    """
    preds_arr  = np.array(preds)
    labels_arr = np.array(labels)

    acc         = accuracy_score(labels_arr, preds_arr)
    f1_macro    = f1_score(labels_arr, preds_arr, average="macro",    zero_division=0)
    f1_weighted = f1_score(labels_arr, preds_arr, average="weighted", zero_division=0)
    f1_per_class = f1_score(
        labels_arr, preds_arr, average=None,
        labels=list(range(len(class_names))),
        zero_division=0,
    )

    metrics: Dict[str, float] = {
        "accuracy":    float(acc),
        "f1_macro":    float(f1_macro),
        "f1_weighted": float(f1_weighted),
    }
    for name, f1 in zip(class_names, f1_per_class):
        metrics[f"f1_{name}"] = float(f1)

    return metrics


def compute_confusion_matrix(
    preds: List[int],
    labels: List[int],
    class_names: List[str],
) -> np.ndarray:
    """Returns a (num_classes × num_classes) confusion matrix (raw counts)."""
    return confusion_matrix(
        labels, preds,
        labels=list(range(len(class_names))),
    )


def classification_report_str(
    preds: List[int],
    labels: List[int],
    class_names: List[str],
) -> str:
    """Human-readable sklearn classification report."""
    return classification_report(
        labels, preds,
        target_names=class_names,
        zero_division=0,
    )


# ── running accumulators ──────────────────────────────────────────────────────

class RunningMeter:
    """Accumulates a scalar over steps; reports mean at epoch end."""

    def __init__(self, name: str):
        self.name = name
        self._sum   = 0.0
        self._count = 0

    def update(self, value: float, n: int = 1) -> None:
        self._sum   += value * n
        self._count += n

    @property
    def avg(self) -> float:
        return self._sum / max(self._count, 1)

    def reset(self) -> None:
        self._sum   = 0.0
        self._count = 0


class PredictionStore:
    """Accumulates per-batch predictions and labels across an epoch."""

    def __init__(self):
        self._preds:  List[int] = []
        self._labels: List[int] = []

    def update(self, preds: List[int], labels: List[int]) -> None:
        self._preds.extend(preds)
        self._labels.extend(labels)

    @property
    def preds(self) -> List[int]:
        return self._preds

    @property
    def labels(self) -> List[int]:
        return self._labels

    def reset(self) -> None:
        self._preds  = []
        self._labels = []

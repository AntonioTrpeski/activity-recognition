"""Classification metrics and bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(accuracy_score(y_true, y_pred))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn=macro_f1,
    n_boot: int = 1000,
    seed: int = 0,
) -> list[float]:
    """Percentile bootstrap CI over samples."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats.append(metric_fn(y_true[idx], y_pred[idx]))
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def subject_bootstrap_ci(
    manifest,
    split,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn=macro_f1,
    n_boot: int = 1000,
    seed: int = 0,
) -> list[float]:
    """Percentile bootstrap CI over held-out subjects.

    Each iteration resamples the test subjects with replacement and computes the
    metric on their samples. This is the correct CI for a cross-subject claim.
    """
    subjects = manifest.iloc[split.test]["subject"].astype(str).to_numpy()
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    unique = np.unique(subjects)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        chosen = rng.choice(unique, len(unique), replace=True)
        mask = np.isin(subjects, chosen)
        if len(np.unique(y_true[mask])) < 2:
            continue
        stats.append(metric_fn(y_true[mask], y_pred[mask]))
    if not stats:
        return [float("nan"), float("nan")]
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]

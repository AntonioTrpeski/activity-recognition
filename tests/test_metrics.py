"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np

from skeleton_actions.evaluation.metrics import (
    accuracy,
    bootstrap_ci,
    macro_f1,
    subject_bootstrap_ci,
)


def test_macro_f1_perfect():
    y = np.array([0, 0, 1, 1])
    assert macro_f1(y, y) == 1.0


def test_accuracy():
    y = np.array([0, 1, 1])
    p = np.array([0, 1, 0])
    assert accuracy(y, p) == 2 / 3


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    ci = bootstrap_ci(y, y.copy(), n_boot=100, seed=0)
    assert len(ci) == 2
    assert ci[0] <= 1.0 <= ci[1]


def _split_with_few_test_subjects():
    """A manifest and split where the test set has one subject per class."""
    import pandas as pd

    from skeleton_actions.splits.subject import SplitIndices

    rows = []
    for subject in ("S001", "S002", "S003", "S004"):
        for label in (0, 1):
            for i in range(5):
                rows.append(
                    {
                        "path": f"{subject}_A{i}.skeleton",
                        "subject": subject,
                        "action": "A001",
                        "class_name": "x",
                        "label": label,
                        "n_frames": 70,
                    }
                )
    manifest = pd.DataFrame(rows)
    split = SplitIndices(
        train=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        val=np.array([10, 11, 12, 13, 14, 15, 16, 17, 18, 19]),
        test=np.array([20, 21, 22, 23, 24, 25, 26, 27, 28, 29]),
        train_subjects=["S001"],
        val_subjects=["S002"],
        test_subjects=["S003", "S004"],
    )
    return manifest, split


def test_subject_bootstrap_ci_finite_with_few_subjects():
    """The stratified bootstrap stays finite even with one subject per class."""
    manifest, split = _split_with_few_test_subjects()
    y_true = manifest.iloc[split.test]["label"].to_numpy()
    rng = np.random.default_rng(1)
    y_pred = rng.integers(0, 2, len(y_true))
    ci = subject_bootstrap_ci(manifest, split, y_true, y_pred, n_boot=100, seed=0)
    assert np.isfinite(ci).all()
    assert ci[0] <= ci[1]

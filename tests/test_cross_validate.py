"""Tests for cross-subject evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from skeleton_actions.evaluation.cross_validate import cross_validate_classical
from skeleton_actions.splits.subject import subject_split


def _separable_data():
    rng = np.random.default_rng(0)
    rows = []
    features = []
    labels = []
    for subject_idx in range(1, 11):
        subject = f"S{subject_idx:03d}"
        for label in (0, 1):
            for _ in range(5):
                rows.append(
                    {
                        "path": f"{subject}_A001.skeleton",
                        "subject": subject,
                        "action": "A001",
                        "class_name": "x",
                        "label": label,
                        "n_frames": 70,
                    }
                )
                features.append(
                    [label * 1.0 + rng.normal(0, 0.1), rng.normal(0, 0.1)]
                )
                labels.append(label)
    return pd.DataFrame(rows), np.asarray(features), np.asarray(labels)


def test_cross_validate_classical():
    manifest, features, labels = _separable_data()
    split = subject_split(manifest, test_fraction=0.2, val_fraction=0.1, seed=0)
    result = cross_validate_classical(
        features, labels, manifest, split, "logreg", n_boot=50, seed=0
    )
    assert result["macro_f1"] > 0.8
    assert len(result["macro_f1_ci"]) == 2
    assert result["macro_f1_ci"][0] <= result["macro_f1"] <= result["macro_f1_ci"][1]

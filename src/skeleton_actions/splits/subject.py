"""Subject-wise splits for cross-subject evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitIndices:
    """Row indices and subject ids for each split."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    train_subjects: list[str]
    val_subjects: list[str]
    test_subjects: list[str]

    def to_dict(self) -> dict:
        return {
            "train": self.train.tolist(),
            "val": self.val.tolist(),
            "test": self.test.tolist(),
            "train_subjects": self.train_subjects,
            "val_subjects": self.val_subjects,
            "test_subjects": self.test_subjects,
        }


def subject_split(
    manifest: pd.DataFrame,
    test_fraction: float = 0.2,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> SplitIndices:
    """Split by subject, never by sample.

    The test subjects are disjoint from the training and validation subjects.
    Every split is required to contain both classes; a single-class split
    would make a binary evaluation meaningless, so it is an error rather than
    a silent warning.
    """
    subjects = sorted(manifest["subject"].astype(str).unique().tolist())
    if len(subjects) < 2:
        raise ValueError("Need at least two subjects for a subject-wise split")

    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    n_test = max(1, int(round(n * test_fraction)))
    n_test = min(n_test, n - 1)
    n_val = max(1, int(round(n * val_fraction))) if n - n_test >= 2 else 0
    if n - n_test - n_val < 1:
        n_val = max(0, n - n_test - 1)

    test_subjects = subjects[:n_test]
    val_subjects = subjects[n_test : n_test + n_val]
    train_subjects = subjects[n_test + n_val :]

    subject_series = manifest["subject"].astype(str)
    train = np.flatnonzero(subject_series.isin(train_subjects).to_numpy())
    val = np.flatnonzero(subject_series.isin(val_subjects).to_numpy())
    test = np.flatnonzero(subject_series.isin(test_subjects).to_numpy())

    for name, idx in (("train", train), ("val", val), ("test", test)):
        if idx.size == 0:
            raise ValueError(
                f"Split {name} is empty; reduce the test/val fractions"
            )
        labels = manifest.iloc[idx]["label"].unique()
        if len(labels) < 2:
            raise ValueError(
                f"Split {name} contains only one class: {labels}. "
                "A subject-wise binary evaluation needs both classes in every "
                "split; this subject-to-class mapping does not allow it."
            )

    return SplitIndices(
        train=train,
        val=val,
        test=test,
        train_subjects=train_subjects,
        val_subjects=val_subjects,
        test_subjects=test_subjects,
    )

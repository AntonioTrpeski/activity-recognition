"""Tests for subject-wise splits."""

from __future__ import annotations

import pandas as pd

from skeleton_actions.splits.subject import subject_split


def _manifest() -> pd.DataFrame:
    rows = []
    for subject_idx in range(1, 11):
        subject = f"S{subject_idx:03d}"
        for label in (0, 1):
            for i in range(3):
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
    return pd.DataFrame(rows)


def test_subject_split_disjoint_and_balanced():
    manifest = _manifest()
    split = subject_split(manifest, test_fraction=0.2, val_fraction=0.1, seed=0)

    assert set(split.train_subjects).isdisjoint(split.val_subjects)
    assert set(split.train_subjects).isdisjoint(split.test_subjects)
    assert set(split.val_subjects).isdisjoint(split.test_subjects)
    assert split.train.size > 0
    assert split.val.size > 0
    assert split.test.size > 0

    for indices in (split.train, split.val, split.test):
        labels = set(manifest.iloc[indices]["label"])
        assert labels == {0, 1}

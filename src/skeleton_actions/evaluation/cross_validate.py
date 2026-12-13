"""Cross-subject evaluation.

The evaluation fits a model on the training subjects, predicts on the held-out
test subjects, and reports macro-F1 with a subject-level bootstrap CI. The
validation subjects are used for early stopping of the CNN and are never part
of the test evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

from ..models.classical import build_classifier
from ..models.raw_cnn import predict_raw_cnn
from ..splits.subject import SplitIndices
from .metrics import accuracy, macro_f1, subject_bootstrap_ci


def _metrics_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    manifest: pd.DataFrame,
    split: SplitIndices,
    n_boot: int,
    seed: int,
) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_ci": subject_bootstrap_ci(
            manifest, split, y_true, y_pred, n_boot=n_boot, seed=seed
        ),
        "per_class_recall": recall_score(
            y_true, y_pred, average=None, zero_division=0
        ).tolist(),
    }


def cross_validate_classical(
    features: np.ndarray,
    labels: np.ndarray,
    manifest: pd.DataFrame,
    split: SplitIndices,
    model_kind: str = "logreg",
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Fit a classical classifier on the train subjects and evaluate on test."""
    model = build_classifier(model_kind, seed)
    model.fit(features[split.train], labels[split.train])
    y_pred = model.predict(features[split.test])
    return _metrics_dict(
        labels[split.test], y_pred, manifest, split, n_boot, seed
    )


def evaluate_raw_cnn(
    model,
    sequences: np.ndarray,
    labels: np.ndarray,
    manifest: pd.DataFrame,
    split: SplitIndices,
    n_boot: int = 1000,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """Evaluate a trained raw CNN on the test subjects."""
    scores = predict_raw_cnn(model, sequences[split.test], device=device)
    y_pred = (scores >= 0.5).astype(int)
    return _metrics_dict(
        labels[split.test], y_pred, manifest, split, n_boot, seed
    )

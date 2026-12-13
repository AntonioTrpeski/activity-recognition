"""Classical classifiers for the graph and baseline features."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def build_classifier(kind: str, seed: int = 0):
    """Build a scikit-learn classifier.

    ``logreg`` and ``svm`` are scaled linear models; ``rf`` is a random forest.
    """
    kind = kind.lower()
    if kind == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
    if kind == "svm":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LinearSVC(
                        dual=True,
                        class_weight="balanced",
                        max_iter=10000,
                        tol=1e-3,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    if kind == "centroid":
        # Training-free: class centroids are just averages over the training
        # subjects. Inference is a nearest-centroid distance computation.
        return NearestCentroid()
    raise ValueError(f"Unknown classifier kind: {kind!r}")


def predict_scores(model, X: np.ndarray) -> np.ndarray:
    """Return a positive-class score for each row."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X).astype(float)

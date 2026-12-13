"""Cross-subject evaluation.

The final implementation will:

* take a manifest, a feature matrix, and a subject split;
* fit the classifier on the training subjects;
* select the threshold on the validation subjects;
* evaluate on the held-out test subjects;
* return macro-F1, accuracy, per-class recall, and bootstrap CIs.

This is a stub in this commit.
"""

from __future__ import annotations

import numpy as np


def cross_validate(
    features: np.ndarray,
    labels: np.ndarray,
    split,
    model_kind: str = "logreg",
    seed: int = 0,
) -> dict:
    raise NotImplementedError("Cross-subject evaluation will be implemented next.")

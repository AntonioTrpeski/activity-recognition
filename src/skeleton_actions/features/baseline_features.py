"""Non-graph baseline features.

These are the same temporal statistics without the graph aggregation. They are
the control that isolates the contribution of the graph structure.

The function is a stub in this commit.
"""

from __future__ import annotations

import numpy as np

from ..config import FeatureConfig


def extract_baseline_features(
    sequence: np.ndarray, config: FeatureConfig
) -> np.ndarray:
    """Return a flat non-graph feature vector for one sequence."""
    raise NotImplementedError("Baseline feature extraction will be implemented next.")


def baseline_feature_names(n_joints: int, config: FeatureConfig) -> list[str]:
    """Names of the features returned by :func:`extract_baseline_features`."""
    raise NotImplementedError("Feature names will be implemented next.")

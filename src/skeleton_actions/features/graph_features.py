"""Hand-crafted spatio-temporal graph features.

The features are computed analytically from a skeleton sequence and a graph
adjacency. They are the representation under test in the primary claim.

Planned feature blocks:

* per-joint kinematic statistics (mean, std, min, max of position, velocity,
  acceleration);
* graph aggregation of those statistics over the bone adjacency;
* temporal-window statistics (e.g., 5-frame and 10-frame windows);
* graph-level descriptors (degree, clustering, centrality).

The function is a stub in this commit; the feature blocks will be filled in
next.
"""

from __future__ import annotations

import numpy as np

from ..config import FeatureConfig


def extract_graph_features(
    sequence: np.ndarray,
    adjacency: np.ndarray,
    config: FeatureConfig,
) -> np.ndarray:
    """Return a flat graph-feature vector for one sequence.

    Parameters
    ----------
    sequence:
        Array of shape ``(frames, joints, 3)``.
    adjacency:
        Array of shape ``(joints, joints)``.
    config:
        Feature settings.
    """
    raise NotImplementedError("Graph feature extraction will be implemented next.")


def graph_feature_names(n_joints: int, config: FeatureConfig) -> list[str]:
    """Names of the features returned by :func:`extract_graph_features`."""
    raise NotImplementedError("Feature names will be implemented next.")

"""Hand-crafted spatio-temporal graph features.

The features are computed analytically from a skeleton sequence and a graph
adjacency. They are the representation under test in the primary claim.

Blocks:

* per-joint kinematic statistics (position mean/std/min/max, velocity
  mean/std, acceleration mean/std);
* the mean of each statistic over the graph neighbours of each joint;
* temporal-window statistics (5- and 10-frame windows);
* graph-level descriptors (mean/std of the correlation adjacency, mean degree).

The graph features are the baseline features plus the neighbour aggregation and
the graph-level descriptors. Comparing the two isolates the contribution of the
graph structure.
"""

from __future__ import annotations

import numpy as np

from ..config import FeatureConfig
from .baseline_features import (
    _STAT_NAMES,
    _COORD_NAMES,
    baseline_feature_names,
    per_joint_stats,
    windowed_stats,
)
from .graph import correlation_adjacency


def extract_graph_features(
    sequence: np.ndarray,
    adjacency: np.ndarray,
    config: FeatureConfig,
) -> np.ndarray:
    """Return a flat graph-feature vector for one sequence."""
    adjacency = np.asarray(adjacency, dtype=np.float64)
    per_joint = per_joint_stats(sequence)
    windowed = np.concatenate(
        [windowed_stats(sequence, w) for w in config.temporal_windows], axis=1
    )

    degree = adjacency.sum(axis=1, keepdims=True)
    degree[degree < 1.0] = 1.0
    neighbour = (adjacency @ per_joint) / degree

    corr = correlation_adjacency(sequence)
    off_diag = corr[~np.eye(corr.shape[0], dtype=bool)]
    mean_degree = float(adjacency.sum() / adjacency.shape[0])
    graph_level = np.asarray(
        [off_diag.mean(), off_diag.std(), mean_degree], dtype=np.float32
    )

    flat = np.concatenate([per_joint, windowed, neighbour], axis=1).ravel()
    return np.concatenate([flat, graph_level])


def graph_feature_names(n_joints: int, config: FeatureConfig) -> list[str]:
    names = baseline_feature_names(n_joints, config)
    for joint in range(n_joints):
        for stat in _STAT_NAMES:
            for coord in _COORD_NAMES:
                names.append(f"j{joint}_neigh_{stat}_{coord}")
    names.extend(["corr_mean", "corr_std", "mean_degree"])
    return names

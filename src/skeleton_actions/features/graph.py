"""Skeleton graph construction.

The primary graph is the NTU kinematic tree (bone connectivity). A
correlation graph is provided as an alternative.
"""

from __future__ import annotations

import numpy as np

# NTU RGB+D 25-joint kinematic tree.
NTU_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (2, 20),
    (20, 4),
    (20, 8),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 21),
    (7, 22),
    (8, 9),
    (9, 10),
    (10, 11),
    (11, 23),
    (11, 24),
    (0, 12),
    (0, 16),
    (12, 13),
    (13, 14),
    (14, 15),
    (16, 17),
    (17, 18),
    (18, 19),
)


def bone_adjacency(n_joints: int = 25) -> np.ndarray:
    """Return the symmetric binary bone-connectivity adjacency."""
    adjacency = np.zeros((n_joints, n_joints), dtype=np.float32)
    for i, j in NTU_EDGES:
        if i < n_joints and j < n_joints:
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0
    return adjacency


def normalize_adjacency(
    adjacency: np.ndarray, add_self_loops: bool = True
) -> np.ndarray:
    """Symmetric normalization ``D^{-1/2} (A + I) D^{-1/2}``."""
    a = np.asarray(adjacency, dtype=np.float64)
    if add_self_loops:
        a = a + np.eye(a.shape[0])
    degree = a.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    nonzero = degree > 0
    inv_sqrt[nonzero] = 1.0 / np.sqrt(degree[nonzero])
    return (inv_sqrt[:, None] * a * inv_sqrt[None, :]).astype(np.float32)


def correlation_adjacency(sequence: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Correlation between joint trajectories.

    Parameters
    ----------
    sequence:
        Array of shape ``(frames, joints, 3)``.
    """
    sequence = np.asarray(sequence, dtype=np.float64)
    frames, joints, channels = sequence.shape
    trajectories = sequence.transpose(1, 0, 2).reshape(joints, frames * channels)
    centered = trajectories - trajectories.mean(axis=1, keepdims=True)
    std = centered.std(axis=1, keepdims=True)
    std[std < eps] = eps
    standardized = centered / std
    corr = (standardized @ standardized.T) / trajectories.shape[1]
    corr = np.clip(corr, -1.0, 1.0)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr.astype(np.float32)

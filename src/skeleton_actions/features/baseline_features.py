"""Non-graph baseline features.

These are the same per-joint kinematic statistics as the graph features, minus
the graph aggregation. They are the control that isolates the contribution of
the graph structure.
"""

from __future__ import annotations

import numpy as np

from ..config import FeatureConfig
from .wavelet import wavelet_power_features

_STAT_NAMES = (
    ["pos_mean", "pos_std", "pos_min", "pos_max"]
    + ["vel_mean", "vel_std"]
    + ["acc_mean", "acc_std"]
)
_COORD_NAMES = ["x", "y", "z"]


def per_joint_stats(sequence: np.ndarray) -> np.ndarray:
    """Return per-joint kinematic statistics of shape ``(joints, 24)``."""
    sequence = np.asarray(sequence, dtype=np.float64)
    pos = sequence
    vel = np.diff(sequence, axis=0)
    acc = np.diff(vel, axis=0)

    stats = [
        pos.mean(axis=0),
        pos.std(axis=0),
        pos.min(axis=0),
        pos.max(axis=0),
        vel.mean(axis=0),
        vel.std(axis=0),
        acc.mean(axis=0),
        acc.std(axis=0),
    ]
    return np.concatenate(stats, axis=1).astype(np.float32)


def windowed_stats(sequence: np.ndarray, window: int) -> np.ndarray:
    """Mean/std of position within each window, aggregated over windows.

    Returns an array of shape ``(joints, 6)``.
    """
    sequence = np.asarray(sequence, dtype=np.float64)
    n_windows = max(1, sequence.shape[0] // window)
    means = []
    for i in range(n_windows):
        chunk = sequence[i * window : (i + 1) * window]
        if len(chunk) == 0:
            continue
        means.append(chunk.mean(axis=0))
    if not means:
        return np.zeros((sequence.shape[1], 6), dtype=np.float32)
    stacked = np.stack(means, axis=0)
    return np.concatenate([stacked.mean(axis=0), stacked.std(axis=0)], axis=1).astype(
        np.float32
    )


def _wavelet_block(sequence: np.ndarray, config: FeatureConfig) -> np.ndarray:
    if not config.wavelet:
        return np.zeros((sequence.shape[1], 0), dtype=np.float32)
    return wavelet_power_features(
        sequence, config.wavelet_scales, config.wavelet_bands
    )


def extract_baseline_features(
    sequence: np.ndarray, config: FeatureConfig
) -> np.ndarray:
    """Return a flat non-graph feature vector for one sequence."""
    per_joint = per_joint_stats(sequence)
    windowed = np.concatenate(
        [windowed_stats(sequence, w) for w in config.temporal_windows], axis=1
    )
    wavelet = _wavelet_block(sequence, config)
    return np.concatenate([per_joint, windowed, wavelet], axis=1).ravel()


def baseline_feature_names(n_joints: int, config: FeatureConfig) -> list[str]:
    names = []
    for joint in range(n_joints):
        for stat in _STAT_NAMES:
            for coord in _COORD_NAMES:
                names.append(f"j{joint}_{stat}_{coord}")
    for joint in range(n_joints):
        for window in config.temporal_windows:
            for stat in ("win_mean", "win_std"):
                for coord in _COORD_NAMES:
                    names.append(f"j{joint}_w{window}_{stat}_{coord}")
    if config.wavelet:
        for joint in range(n_joints):
            for band in range(config.wavelet_bands):
                names.append(f"j{joint}_wavelet_band{band}")
    return names

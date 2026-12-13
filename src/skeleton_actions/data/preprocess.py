"""Padding and normalization for skeleton sequences."""

from __future__ import annotations

import numpy as np


def pad_or_truncate(sequence: np.ndarray, target_length: int) -> np.ndarray:
    """Pad with the last frame or truncate to ``target_length``.

    Padding with the last frame is used instead of tiling the sequence, which
    would introduce artificial periodic motion.
    """
    if len(sequence) >= target_length:
        return sequence[:target_length]
    pad = np.repeat(sequence[-1:], target_length - len(sequence), axis=0)
    return np.concatenate([sequence, pad], axis=0)


def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
    """Center on joint 0 and scale by the mean joint distance.

    Parameters
    ----------
    sequence:
        Array of shape ``(frames, joints, 3)``.
    """
    root = sequence[:, 0:1, :]
    centered = sequence - root
    distances = np.linalg.norm(centered, axis=2)
    scale = float(distances.mean())
    if scale > 0:
        centered = centered / scale
    return centered.astype(np.float32)

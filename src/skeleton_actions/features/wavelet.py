"""Morlet wavelet power features.

The continuous wavelet transform is a fixed, analytic computation: no training
is needed, and it can be implemented on-chip. Per joint, the mean power in a
few scale bands is used as a frequency-content feature.
"""

from __future__ import annotations

import numpy as np
import pywt


def wavelet_power_features(
    sequence: np.ndarray,
    n_scales: int = 10,
    n_bands: int = 3,
) -> np.ndarray:
    """Return per-joint Morlet wavelet power in ``n_bands`` scale bands.

    Parameters
    ----------
    sequence:
        Array of shape ``(frames, joints, 3)``.
    n_scales:
        Number of CWT scales.
    n_bands:
        Number of scale bands to aggregate.

    Returns
    -------
    np.ndarray
        Array of shape ``(joints, n_bands)``.
    """
    sequence = np.asarray(sequence, dtype=np.float64)
    frames, joints, channels = sequence.shape
    scales = np.logspace(0.1, 1.0, num=n_scales)
    band_edges = np.linspace(0, n_scales, n_bands + 1).astype(int)

    features = np.zeros((joints, n_bands), dtype=np.float32)
    for joint in range(joints):
        trajectory = sequence[:, joint, :].reshape(-1)
        coeffs, _ = pywt.cwt(trajectory, scales=scales, wavelet="morl")
        power = np.mean(np.abs(coeffs) ** 2, axis=1)
        for band in range(n_bands):
            lo, hi = band_edges[band], band_edges[band + 1]
            if hi > lo:
                features[joint, band] = power[lo:hi].mean()
    return features

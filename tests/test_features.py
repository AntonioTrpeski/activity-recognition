"""Tests for graph construction."""

from __future__ import annotations

import numpy as np

from skeleton_actions.features.graph import (
    bone_adjacency,
    correlation_adjacency,
    normalize_adjacency,
)


def test_bone_adjacency():
    adjacency = bone_adjacency()
    assert adjacency.shape == (25, 25)
    assert np.allclose(adjacency, adjacency.T)
    assert np.allclose(np.diag(adjacency), 0.0)
    assert adjacency.sum() > 0


def test_normalize_adjacency():
    normalized = normalize_adjacency(bone_adjacency())
    assert normalized.shape == (25, 25)
    assert np.allclose(normalized, normalized.T, atol=1e-6)


def test_correlation_adjacency():
    rng = np.random.default_rng(0)
    sequence = rng.normal(size=(70, 25, 3)).astype(np.float32)
    corr = correlation_adjacency(sequence)
    assert corr.shape == (25, 25)
    assert np.allclose(np.diag(corr), 1.0)
    assert np.allclose(corr, corr.T, atol=1e-6)

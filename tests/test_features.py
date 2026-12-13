"""Tests for graph construction."""

from __future__ import annotations

import numpy as np

from skeleton_actions.config import FeatureConfig
from skeleton_actions.features.baseline_features import extract_baseline_features
from skeleton_actions.features.graph import (
    bone_adjacency,
    correlation_adjacency,
    normalize_adjacency,
)
from skeleton_actions.features.graph_features import extract_graph_features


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


def test_feature_shapes_and_finite():
    rng = np.random.default_rng(0)
    sequence = rng.normal(size=(70, 25, 3)).astype(np.float32)
    config = FeatureConfig()

    baseline = extract_baseline_features(sequence, config)
    graph = extract_graph_features(sequence, bone_adjacency(), config)

    # 25 joints x (24 per-joint + 12 windowed) = 900
    assert baseline.shape[0] == 25 * 36
    # graph = baseline + neighbour aggregation of the baseline + 3 graph-level
    assert graph.shape[0] == 25 * 72 + 3
    assert graph.shape[0] > baseline.shape[0]
    assert np.all(np.isfinite(baseline))
    assert np.all(np.isfinite(graph))

"""Tests for evaluation metrics."""

from __future__ import annotations

import numpy as np

from skeleton_actions.evaluation.metrics import accuracy, bootstrap_ci, macro_f1


def test_macro_f1_perfect():
    y = np.array([0, 0, 1, 1])
    assert macro_f1(y, y) == 1.0


def test_accuracy():
    y = np.array([0, 1, 1])
    p = np.array([0, 1, 0])
    assert accuracy(y, p) == 2 / 3


def test_bootstrap_ci():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    ci = bootstrap_ci(y, y.copy(), n_boot=100, seed=0)
    assert len(ci) == 2
    assert ci[0] <= 1.0 <= ci[1]

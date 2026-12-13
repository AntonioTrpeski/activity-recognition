"""Tests for the raw-coordinate CNN."""

from __future__ import annotations

import numpy as np
import torch

from skeleton_actions.config import Config
from skeleton_actions.models.raw_cnn import (
    RawCNN,
    predict_raw_cnn,
    train_raw_cnn,
)


def test_raw_cnn_forward():
    model = RawCNN(n_channels=3, hidden=8, dropout=0.0)
    x = torch.randn(4, 70, 25, 3)
    out = model(x)
    assert out.shape == (4,)


def test_train_raw_cnn_smoke():
    rng = np.random.default_rng(0)
    n = 40
    sequences = rng.normal(size=(n, 70, 25, 3)).astype(np.float32)
    labels = (rng.random(n) < 0.5).astype(np.float32)

    config = Config()
    config.model.epochs = 2
    config.model.batch_size = 16
    config.model.hidden = 8
    config.model.patience = 1

    model = train_raw_cnn(
        sequences[:30], labels[:30], sequences[30:], labels[30:], config, seed=0
    )
    scores = predict_raw_cnn(model, sequences[30:])
    assert scores.shape == (10,)
    assert np.all((scores >= 0) & (scores <= 1))

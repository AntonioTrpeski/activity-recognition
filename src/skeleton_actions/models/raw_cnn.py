"""Raw-coordinate CNN baseline.

The input is a normalized skeleton sequence of shape ``(frames, joints, 3)``.
The model treats time as height and joints as width, with the three
coordinates as channels.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class RawCNN(nn.Module):
    """A small 2D CNN over ``(time, joints, coordinates)``."""

    def __init__(
        self,
        n_channels: int = 3,
        hidden: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, J, C) -> (B, C, T, J)
        if x.dim() == 4:
            x = x.permute(0, 3, 1, 2)
        return self.classifier(self.features(x)).squeeze(1)


def train_raw_cnn(
    train_sequences: np.ndarray,
    train_labels: np.ndarray,
    val_sequences: np.ndarray,
    val_labels: np.ndarray,
    config,
    device: str = "cpu",
):
    """Train the raw CNN. Implemented in the next step."""
    raise NotImplementedError("Raw CNN training will be implemented next.")

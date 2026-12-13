"""Raw-coordinate CNN baseline.

The input is a normalized skeleton sequence of shape ``(frames, joints, 3)``.
The model treats time as height and joints as width, with the three
coordinates as channels. Training uses class-weighted BCE, a separate
validation split for early stopping, and a fixed seed.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import Config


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


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_raw_cnn(
    train_sequences: np.ndarray,
    train_labels: np.ndarray,
    val_sequences: np.ndarray,
    val_labels: np.ndarray,
    config: Config,
    device: str = "cpu",
    seed: int = 0,
) -> RawCNN:
    """Train the raw CNN with early stopping on the validation split."""
    _set_seed(seed)
    device = torch.device(device)

    X_train = torch.as_tensor(np.asarray(train_sequences, dtype=np.float32))
    y_train = torch.as_tensor(np.asarray(train_labels, dtype=np.float32))
    X_val = torch.as_tensor(np.asarray(val_sequences, dtype=np.float32))
    y_val = torch.as_tensor(np.asarray(val_labels, dtype=np.float32))

    positives = float(y_train.sum())
    negatives = float(len(y_train) - positives)
    pos_weight = torch.tensor(
        [negatives / max(positives, 1.0)], dtype=torch.float32, device=device
    )

    model = RawCNN(
        n_channels=3,
        hidden=config.model.hidden,
        dropout=config.model.dropout,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.model.lr)
    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=config.model.batch_size,
        shuffle=True,
    )

    best_state: dict | None = None
    best_val = float("inf")
    patience = 0

    for _ in range(config.model.epochs):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val.to(device))
            val_loss = float(
                nn.functional.binary_cross_entropy_with_logits(
                    val_logits, y_val.to(device)
                ).item()
            )

        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= config.model.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_raw_cnn(
    model: RawCNN,
    sequences: np.ndarray,
    device: str = "cpu",
    batch_size: int = 256,
) -> np.ndarray:
    """Return positive-class probabilities."""
    model.eval()
    model.to(device)
    outputs: list[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch = torch.as_tensor(
            sequences[start : start + batch_size], dtype=torch.float32
        ).to(device)
        outputs.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)

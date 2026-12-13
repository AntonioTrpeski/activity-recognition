"""Spatio-temporal graph convolutional network (ST-GCN).

This is the learned graph baseline. It is a stub in this commit; the graph
convolution and temporal convolution blocks will be implemented next.
"""

from __future__ import annotations

import torch
from torch import nn


class STGCN(nn.Module):
    """Placeholder for a spatio-temporal GCN over the skeleton graph."""

    def __init__(
        self,
        n_joints: int = 25,
        in_channels: int = 3,
        hidden: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.n_joints = n_joints
        self.in_channels = in_channels
        self.hidden = hidden
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("ST-GCN will be implemented next.")

"""
Graph Convolutional Network (GCN) Baseline
==========================================
Spectral-based graph convolution (Kipf & Welling, 2017) baseline for comparison.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    """
    Standard 2-layer Graph Convolutional Network.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 1,
        num_layers: int = 2,
        dropout: float = 0.3,
        use_norm: bool = True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_norm = use_norm

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(GCNConv(in_channels, hidden_channels))
        if use_norm:
            self.norms.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            if use_norm:
                self.norms.append(nn.BatchNorm1d(hidden_channels))

        if num_layers > 1:
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            if use_norm:
                self.norms.append(nn.BatchNorm1d(hidden_channels))

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, out_channels)
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if self.use_norm and h.size(0) > 1:
                h = self.norms[i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return h

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, return_embeddings: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        embeddings = self.encode(x, edge_index)
        logits = self.classifier(embeddings).squeeze(-1)
        if return_embeddings:
            return logits, embeddings
        return logits, None

    def get_config(self) -> dict:
        return {
            "model_type": "GCN",
            "in_channels": self.in_channels,
            "hidden_channels": self.hidden_channels,
            "out_channels": self.out_channels,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "use_norm": self.use_norm
        }

"""
Graph Attention Network (GAT) Baseline
======================================
Attentional aggregation (Veličković et al., 2018) baseline for comparison.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    """
    2-layer Graph Attention Network with multi-head attention.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 1,
        heads: int = 4,
        dropout: float = 0.3,
        use_norm: bool = True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.use_norm = use_norm

        # First attention layer (concatenating heads)
        self.conv1 = GATConv(in_channels, hidden_channels // heads, heads=heads, dropout=dropout)
        self.norm1 = nn.BatchNorm1d(hidden_channels) if use_norm else nn.Identity()

        # Second attention layer (single head or averaging)
        self.conv2 = GATConv(hidden_channels, hidden_channels, heads=1, concat=False, dropout=dropout)
        self.norm2 = nn.BatchNorm1d(hidden_channels) if use_norm else nn.Identity()

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, out_channels)
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        if self.use_norm and h.size(0) > 1:
            h = self.norm1(h)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        h = self.conv2(h, edge_index)
        if self.use_norm and h.size(0) > 1:
            h = self.norm2(h)
        h = F.elu(h)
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
            "model_type": "GAT",
            "in_channels": self.in_channels,
            "hidden_channels": self.hidden_channels,
            "out_channels": self.out_channels,
            "heads": self.heads,
            "dropout": self.dropout,
            "use_norm": self.use_norm
        }

"""
GraphSAGE Model for Financial Fraud Detection
=============================================
Core GNN architecture implementing inductive neighborhood aggregation (Hamilton et al., 2017).
Supports configurable hidden dimensions, layer counts, aggregators, and dropout.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGE(nn.Module):
    """
    GraphSAGE Neural Network for Node-level Fraud Classification.

    Architecture:
        x -> SAGEConv1 -> BatchNorm / LayerNorm -> ReLU -> Dropout
          -> SAGEConv2 -> BatchNorm / LayerNorm -> ReLU -> Dropout
          -> Linear Classification Head -> Logits

    Parameters:
        in_channels (int): Input feature dimension of each node.
        hidden_channels (int): Latent dimension of hidden representations (default 64).
        out_channels (int): Number of target classes (1 for binary fraud detection).
        num_layers (int): Number of message-passing layers (default 2).
        dropout (float): Dropout probability for regularization (default 0.3).
        aggr (str): Neighborhood aggregation function ('mean', 'max', 'add').
        use_norm (bool): Whether to apply batch normalization between layers.
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 1,
        num_layers: int = 2,
        dropout: float = 0.3,
        aggr: str = "mean",
        use_norm: bool = True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.aggr = aggr
        self.use_norm = use_norm

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # First layer
        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggr))
        if use_norm:
            self.norms.append(nn.BatchNorm1d(hidden_channels))

        # Intermediate layers
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
            if use_norm:
                self.norms.append(nn.BatchNorm1d(hidden_channels))

        # Final GNN layer
        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggr))
            if use_norm:
                self.norms.append(nn.BatchNorm1d(hidden_channels))

        # Final classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, out_channels)
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Extract node representation embeddings before the classification head.
        Used for contrastive learning and downstream forensic inspection.
        """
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
        """
        Forward pass returning binary classification logits and optional embeddings.
        """
        embeddings = self.encode(x, edge_index)
        logits = self.classifier(embeddings).squeeze(-1)
        if return_embeddings:
            return logits, embeddings
        return logits, None

    def get_config(self) -> dict:
        return {
            "model_type": "GraphSAGE",
            "in_channels": self.in_channels,
            "hidden_channels": self.hidden_channels,
            "out_channels": self.out_channels,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "aggr": self.aggr,
            "use_norm": self.use_norm
        }

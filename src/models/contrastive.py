"""
Contrastive Learning Module for Graph Neural Networks
=====================================================
Implements representation learning using InfoNCE / NT-Xent (Chen et al., 2020)
and Supervised Contrastive Loss (Khosla et al., 2020).
Strictly label-safe: can run via feature perturbation views (unsupervised) or
strictly on training mask nodes (supervised).
"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveProjectionHead(nn.Module):
    """
    Non-linear projection head mapping GNN latent representations to a lower-dimensional
    hypersphere for contrastive loss computation.
    """
    def __init__(self, in_dim: int, proj_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.Linear(in_dim, proj_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, p=2, dim=-1)


class InfoNCELoss(nn.Module):
    """
    InfoNCE / NT-Xent Contrastive Loss.

    Generates two augmented views of node features (e.g., via random feature masking)
    and pulls together the embeddings of the same node while pushing away other nodes.
    Completely self-supervised: zero label leakage possible.

    Parameters:
        temperature (float): Softmax temperature parameter tau (default 0.2).
    """
    def __init__(self, temperature: float = 0.2):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z1: Normalized embeddings from view 1 (N, D).
            z2: Normalized embeddings from view 2 (N, D).
        """
        batch_size = z1.size(0)
        if batch_size <= 1:
            return torch.tensor(0.0, device=z1.device, requires_grad=True)

        # Concatenate views (2N, D)
        z = torch.cat([z1, z2], dim=0)
        sim_matrix = torch.mm(z, z.t()) / self.temperature

        # Create labels: each item matches its counterpart in the other view
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=z.device),
            torch.arange(0, batch_size, device=z.device)
        ])

        # Mask out self-similarity (diagonal)
        mask = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
        sim_matrix.masked_fill_(mask, -1e9)

        return F.cross_entropy(sim_matrix, labels)


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020).
    Pulls together embeddings of nodes with the same label on the training set only.

    Parameters:
        temperature (float): Tau parameter (default 0.1).
    """
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (N, D) normalized embeddings.
            labels: (N,) binary or categorical labels.
        """
        device = embeddings.device
        labels = labels.view(-1, 1)
        mask = torch.eq(labels, labels.t()).float().to(device)

        batch_size = embeddings.size(0)
        if batch_size <= 1:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Remove self-similarity from mask
        eye_mask = torch.eye(batch_size, device=device)
        mask = mask * (1.0 - eye_mask)

        # Dot product similarity
        anchor_dot_contrast = torch.div(
            torch.matmul(embeddings, embeddings.t()),
            self.temperature
        )

        # For numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Mask out self-comparisons in denominator
        exp_logits = torch.exp(logits) * (1.0 - eye_mask)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

        # Compute mean of log-likelihood over positive pairs
        mask_sum = mask.sum(1)
        valid_rows = mask_sum > 0
        if not valid_rows.any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        mean_log_prob_pos = (mask * log_prob).sum(1)[valid_rows] / mask_sum[valid_rows]
        return -mean_log_prob_pos.mean()


def create_feature_augmented_view(x: torch.Tensor, mask_prob: float = 0.15) -> torch.Tensor:
    """
    Data augmentation: Randomly zero out a fraction of node features.
    """
    if mask_prob <= 0.0:
        return x
    mask = (torch.rand_like(x) > mask_prob).float()
    return x * mask

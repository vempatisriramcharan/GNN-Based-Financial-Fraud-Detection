"""
Loss Functions for Imbalanced Financial Fraud Detection
======================================================
Implements:
1. Binary Focal Loss (Lin et al., 2017) with configurable alpha and gamma
2. Weighted Binary Cross-Entropy (BCE) Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Binary Focal Loss for addressing extreme class imbalance in fraud detection.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Parameters:
        alpha (float): Weighting factor for the rare positive (fraud) class, in [0, 1].
                       Defaults to 0.75 (favoring fraud class).
        gamma (float): Focusing parameter to down-weight easy examples. Defaults to 2.0.
        reduction (str): 'mean', 'sum', or 'none'. Defaults to 'mean'.
    """
    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Unnormalized raw logits of shape (N,) or (N, 1).
            targets: Binary ground truth labels (0 or 1) of same shape.
        """
        logits = logits.view(-1)
        targets = targets.view(-1).float()

        # Numerically stable BCE with logits
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        # Probability of true class p_t
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        p_t = torch.clamp(p_t, min=1e-8, max=1.0 - 1e-8)

        # Alpha weighting factor alpha_t
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)

        # Modulating factor (1 - p_t)^gamma
        modulating_factor = torch.pow(1.0 - p_t, self.gamma)

        focal_loss = alpha_t * modulating_factor * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class WeightedBCELoss(nn.Module):
    """
    Weighted Binary Cross-Entropy Loss with positive class weighting.

    Parameters:
        pos_weight (float or Tensor): Multiplier for the positive (fraud) class loss.
        reduction (str): 'mean', 'sum', or 'none'. Defaults to 'mean'.
    """
    def __init__(self, pos_weight: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.pos_weight = torch.tensor([float(pos_weight)]) if not isinstance(pos_weight, torch.Tensor) else pos_weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.view(-1)
        targets = targets.view(-1).float()
        pos_weight = self.pos_weight.to(logits.device)
        return F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight, reduction=self.reduction
        )

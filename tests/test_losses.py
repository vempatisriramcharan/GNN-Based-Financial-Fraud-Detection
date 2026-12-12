"""
Unit Tests for Loss Functions
"""
import unittest
import torch
from src.models.losses import FocalLoss, WeightedBCELoss


class TestLosses(unittest.TestCase):
    def test_focal_loss_forward(self):
        loss_fn = FocalLoss(alpha=0.75, gamma=2.0)
        logits = torch.tensor([2.0, -2.0, 1.5, -1.0])
        targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

        loss = loss_fn(logits, targets)
        self.assertEqual(loss.dim(), 0, "Loss should be a scalar")
        self.assertGreater(loss.item(), 0.0, "Loss should be positive")

    def test_focal_loss_downweights_easy_examples(self):
        loss_fn = FocalLoss(alpha=0.5, gamma=2.0)

        # Easy positive: logit=10, target=1
        easy_loss = loss_fn(torch.tensor([10.0]), torch.tensor([1.0]))
        # Hard positive: logit=-2, target=1
        hard_loss = loss_fn(torch.tensor([-2.0]), torch.tensor([1.0]))

        self.assertGreater(hard_loss.item(), easy_loss.item() * 10, "Focal loss should heavily penalize hard examples")

    def test_weighted_bce_loss(self):
        loss_fn = WeightedBCELoss(pos_weight=5.0)
        pos_loss = loss_fn(torch.tensor([0.0]), torch.tensor([1.0]))
        neg_loss = loss_fn(torch.tensor([0.0]), torch.tensor([0.0]))

        self.assertGreater(pos_loss.item(), neg_loss.item())


if __name__ == "__main__":
    unittest.main()

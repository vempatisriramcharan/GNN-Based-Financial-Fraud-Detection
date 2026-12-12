"""
GNN Model Training Engine
=========================
Leakage-safe training loop with early stopping, Focal Loss/Weighted BCE,
optional contrastive representation objective, and validation threshold tuning.
"""

import os
import time
from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.models.losses import FocalLoss, WeightedBCELoss
from src.models.contrastive import ContrastiveProjectionHead, InfoNCELoss, create_feature_augmented_view
from src.training.evaluation import find_optimal_threshold, compute_metrics


class GNNTrainer:
    """
    Orchestrates training, validation, threshold tuning, and testing for GNN fraud detection models.
    """
    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        lr: float = 0.005,
        weight_decay: float = 1e-4,
        use_contrastive: bool = False,
        contrastive_weight: float = 0.2,
        contrastive_temp: float = 0.2,
        device: Optional[str] = None
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.loss_fn = loss_fn.to(self.device)
        self.use_contrastive = use_contrastive
        self.contrastive_weight = contrastive_weight

        params = list(self.model.parameters())
        if self.use_contrastive:
            self.proj_head = ContrastiveProjectionHead(self.model.hidden_channels, proj_dim=32).to(self.device)
            self.contrast_loss = InfoNCELoss(temperature=contrastive_temp)
            params += list(self.proj_head.parameters())
        else:
            self.proj_head = None
            self.contrast_loss = None

        self.optimizer = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)

    def train_epoch(self, data: Data) -> float:
        self.model.train()
        self.optimizer.zero_grad()

        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        y = data.y.to(self.device)
        train_mask = data.train_mask.to(self.device)

        logits, embeddings = self.model(x, edge_index, return_embeddings=self.use_contrastive)

        # Classification Loss on training nodes only
        cls_loss = self.loss_fn(logits[train_mask], y[train_mask])

        # Optional Contrastive Objective on training nodes (subsampled for tractability)
        total_loss = cls_loss
        if self.use_contrastive and embeddings is not None:
            train_indices = torch.nonzero(train_mask).squeeze(-1)
            sample_size = min(1024, train_indices.numel())
            perm = torch.randperm(train_indices.numel(), device=train_indices.device)[:sample_size]
            sampled_indices = train_indices[perm]

            # Generate feature-augmented view
            x_aug = create_feature_augmented_view(x, mask_prob=0.15)
            h_aug = self.model.encode(x_aug, edge_index)

            train_emb1 = self.proj_head(embeddings[sampled_indices])
            train_emb2 = self.proj_head(h_aug[sampled_indices])

            cont_loss = self.contrast_loss(train_emb1, train_emb2)
            total_loss = cls_loss + (self.contrastive_weight * cont_loss)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
        self.optimizer.step()

        return float(total_loss.item())

    @torch.no_grad()
    def evaluate_split(self, data: Data, mask_name: str = "val_mask") -> Tuple[np.ndarray, np.ndarray, float]:
        self.model.eval()
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        y = data.y.to(self.device)
        mask = getattr(data, mask_name).to(self.device)
        if mask.sum() == 0:
            return np.array([]), np.array([]), float("nan")

        logits, _ = self.model(x, edge_index)
        probs = torch.sigmoid(logits).cpu().numpy()

        val_loss = float(self.loss_fn(logits[mask], y[mask]).item())
        y_true = y[mask].cpu().numpy()
        y_probs = probs[mask.cpu().numpy()]

        return y_true, y_probs, val_loss

    def fit(
        self,
        data: Data,
        max_epochs: int = 50,
        patience: int = 10,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Runs the full training loop with early stopping, validation tracking,
        optimal threshold selection, and test evaluation.
        """
        start_time = time.time()
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        history = {"epochs": [], "train_loss": [], "val_loss": []}

        for epoch in range(1, max_epochs + 1):
            train_loss = self.train_epoch(data)
            y_val, val_probs, val_loss = self.evaluate_split(data, "val_mask")

            history["epochs"].append(epoch)
            history["train_loss"].append(round(train_loss, 4))
            history["val_loss"].append(round(val_loss, 4))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if verbose and (epoch % 5 == 0 or epoch == 1 or patience_counter == patience):
                print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Best: {best_val_loss:.4f}")

            if patience_counter >= patience:
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch}.")
                break

        # Restore best checkpoint
        if best_state is not None:
            self.model.load_state_dict(best_state)

        total_duration = round(time.time() - start_time, 2)

        # 1. Validation threshold tuning
        y_val, val_probs, _ = self.evaluate_split(data, "val_mask")
        optimal_thresh, best_val_f1 = find_optimal_threshold(y_val, val_probs, target_metric="f1")
        val_metrics = compute_metrics(y_val, val_probs, threshold=optimal_thresh, split_name="validation")

        # 2. Final evaluation ONCE on held-out test split
        y_test, test_probs, _ = self.evaluate_split(data, "test_mask")
        test_metrics = compute_metrics(y_test, test_probs, threshold=optimal_thresh, split_name="test")

        return {
            "training_duration_seconds": total_duration,
            "epochs_trained": len(history["epochs"]),
            "optimal_threshold": optimal_thresh,
            "best_val_loss": round(best_val_loss, 4),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "history": history
        }

    def save_checkpoint(self, filepath: str, extra_meta: Optional[dict] = None) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        payload = {
            "state_dict": self.model.state_dict(),
            "config": self.model.get_config() if hasattr(self.model, "get_config") else {},
            "metadata": extra_meta or {}
        }
        torch.save(payload, filepath)

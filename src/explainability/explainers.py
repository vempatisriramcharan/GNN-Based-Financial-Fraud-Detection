"""
Explainability Engine for Financial Fraud Detection
===================================================
Provides model interpretability:
1. GNN Node Explainer: Gradient-based feature attribution and influential edge attribution.
2. Tabular Explainer: Feature importance for tree and linear baselines.

Explicitly notes: Attributions represent model feature sensitivity, not definitive causal proof.
"""

from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
import numpy as np


class GNNNodeExplainer:
    """
    Computes local feature attribution and neighbor edge importance
    for a given target node using gradient sensitivity.
    """
    def __init__(self, model: nn.Module, feature_names: Optional[List[str]] = None):
        self.model = model
        self.feature_names = feature_names or []

    def explain_node(
        self,
        node_idx: int,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        top_k_features: int = 5
    ) -> Dict[str, Any]:
        """
        Explains the prediction for node_idx.

        Returns:
            - fraud_probability
            - predicted_class
            - top_features: list of dicts with feature name, attribution weight, and direction
            - influential_edges: connected neighbor edges and their flow
            - disclaimer
        """
        self.model.eval()

        # Clone input with gradient tracking
        x_clone = x.clone().detach().requires_grad_(True)

        logits, _ = self.model(x_clone, edge_index)
        node_logit = logits[node_idx]
        fraud_prob = float(torch.sigmoid(node_logit).item())

        # Backpropagate gradient of the target node logit w.r.t input features
        self.model.zero_grad()
        node_logit.backward()

        grad = x_clone.grad[node_idx].detach().cpu().numpy()
        node_feats = x[node_idx].detach().cpu().numpy()

        # Saliency = feature_val * gradient
        attributions = node_feats * grad

        # Rank features by magnitude of positive contribution to fraud
        top_indices = np.argsort(attributions)[::-1]

        top_feature_list = []
        for idx in top_indices[:top_k_features]:
            feat_name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
            top_feature_list.append({
                "feature": feat_name,
                "importance_score": round(float(attributions[idx]), 4),
                "feature_value": round(float(node_feats[idx]), 4),
                "direction": "Risk Escalator" if attributions[idx] > 0 else "Risk Mitigator"
            })

        # Identify connected edges
        src = edge_index[0].cpu().numpy()
        dst = edge_index[1].cpu().numpy()

        inflow_mask = (dst == node_idx)
        outflow_mask = (src == node_idx)

        in_neighbors = src[inflow_mask].tolist()[:5]
        out_neighbors = dst[outflow_mask].tolist()[:5]

        return {
            "node_id": node_idx,
            "fraud_probability": round(fraud_prob, 4),
            "predicted_risk_level": "High Risk" if fraud_prob >= 0.7 else "Medium Risk" if fraud_prob >= 0.4 else "Low Risk",
            "top_contributing_features": top_feature_list,
            "neighborhood_context": {
                "inflow_neighbors_count": int(inflow_mask.sum()),
                "outflow_neighbors_count": int(outflow_mask.sum()),
                "sample_in_neighbors": in_neighbors,
                "sample_out_neighbors": out_neighbors
            },
            "interpretation_disclaimer": "Feature attributions reflect model mathematical sensitivity; they do not constitute definitive proof of financial malfeasance or legal liability."
        }

"""
Master End-to-End Pipeline
==========================
Strictly implements the 6-stage architecture requested in the project blueprint:

Stage 1: Financial Transaction Datasets
         (Credit Card • PaySim • Elliptic • DGraph-Fin)
         ↓
Stage 2: Data Preprocessing and Feature Extraction
         (Cleaning • Scaling • PCA)
         ↓
Stage 3: Graph Construction
         (Nodes • Edges • Transaction Relationships)
         ↓
Stage 4: GNN-Based Fraud Detection
         (GCN • GAT • GraphSAGE and selected enhancements)
         ↓
Stage 5: Final Fraud Prediction
         (Fraud / Legitimate + Risk Score)
         ↓
Stage 6: Web Dashboard and Visualization
         (Alerts • Graph Visualization • Analytics • Reports)
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.loaders import (
    EllipticDataLoader,
    CreditCardDataLoader,
    PaySimDataLoader,
    DGraphFinDataLoader,
    get_dataset_loader
)
from src.data.preprocessing import (
    DataCleaner,
    LeakageSafeScaler,
    LeakageSafePCA,
    run_stage2_preprocessing
)
from src.graph.construction import (
    build_pyg_graph,
    build_knn_similarity_graph,
    build_transaction_flow_graph,
    extract_ego_subgraph
)
from src.models.graphsage import GraphSAGE
from src.models.gcn import GCN
from src.models.gat import GAT
from src.models.losses import FocalLoss, WeightedBCELoss
from src.training.trainer import GNNTrainer
from src.training.evaluation import find_optimal_threshold, compute_metrics


class FraudDetectionPipeline:
    """
    Unified 6-Stage GNN Financial Fraud Detection Master Pipeline.
    """

    def __init__(self, dataset_name: str = "elliptic", device: Optional[str] = None):
        self.dataset_name = dataset_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.stage1_data: Optional[Dict[str, Any]] = None
        self.stage2_data: Optional[Dict[str, Any]] = None
        self.stage3_graph: Optional[Any] = None
        self.stage4_model: Optional[nn.Module] = None
        self.stage4_trainer: Optional[GNNTrainer] = None
        self.stage5_predictions: Optional[Dict[str, Any]] = None
        self.stage6_export: Optional[Dict[str, Any]] = None

    # =========================================================================
    # Stage 1: Financial Transaction Datasets
    # Credit Card • PaySim • Elliptic • DGraph-Fin
    # =========================================================================
    def run_stage1_datasets(
        self,
        time_step_limit: Optional[int] = 15,
        sample_limit: Optional[int] = None
    ) -> Dict[str, Any]:
        print(f"\n{'='*70}\n[STAGE 1] Loading Financial Transaction Dataset: {self.dataset_name.upper()}\n{'='*70}")
        t0 = time.time()
        loader = get_dataset_loader(self.dataset_name)

        if self.dataset_name.lower().startswith("elliptic") or "bitcoin" in self.dataset_name.lower():
            time_range = (1, time_step_limit) if time_step_limit else None
            data = loader.load(time_step_range=time_range)
            meta = data["metadata"]
            print(f"Loaded Elliptic Graph: {meta['total_nodes']} nodes, {meta['total_edges']} edges, {meta['num_features']} features")
            print(f"Splits -> Train: {meta['train_labeled_count']} | Val: {meta['val_labeled_count']} | Test: {meta['test_labeled_count']}")
        elif "credit" in self.dataset_name.lower():
            data = loader.load_splits()
            if sample_limit:
                data["X_train"] = data["X_train"][:sample_limit]
                data["y_train"] = data["y_train"][:sample_limit]
                data["X_val"] = data["X_val"][:max(10, sample_limit // 4)]
                data["y_val"] = data["y_val"][:max(10, sample_limit // 4)]
                data["X_test"] = data["X_test"][:max(10, sample_limit // 4)]
                data["y_test"] = data["y_test"][:max(10, sample_limit // 4)]
            meta = data["metadata"]
            print(f"Loaded Credit Card Data: {len(data['X_train'])} train, {len(data['X_val'])} val, {len(data['X_test'])} test")
        elif "paysim" in self.dataset_name.lower():
            limit = sample_limit or 50000
            data = loader.load_splits(sample_limit=limit)
            meta = data["metadata"]
            print(f"Loaded PaySim Data: {meta['train_samples']} train, {meta['val_samples']} val, {meta['test_samples']} test")
        else:
            data = loader.load_temporal_data()
            meta = data["metadata"]
            print(f"Loaded DGraph-Fin Data: {meta['total_nodes']} nodes, {meta['total_edges']} edges")

        duration = round(time.time() - t0, 3)
        self.stage1_data = {
            "status": "COMPLETED",
            "dataset_name": self.dataset_name,
            "duration_seconds": duration,
            "raw_data": data,
            "metadata": meta
        }
        return self.stage1_data

    # =========================================================================
    # Stage 2: Data Preprocessing and Feature Extraction
    # Cleaning • Scaling • PCA
    # =========================================================================
    def run_stage2_preprocessing(
        self,
        scaler_method: str = "robust",
        apply_pca: bool = False,
        pca_variance_threshold: float = 0.95
    ) -> Dict[str, Any]:
        print(f"\n{'='*70}\n[STAGE 2] Data Preprocessing and Feature Extraction (Cleaning • Scaling • PCA)\n{'='*70}")
        if self.stage1_data is None:
            raise RuntimeError("Must execute Stage 1 before Stage 2!")

        t0 = time.time()
        raw = self.stage1_data["raw_data"]

        if "x" in raw:
            # Elliptic / Graph features
            X_all = raw["x"].numpy()
            train_mask = raw["train_mask"].numpy()
            val_mask = raw["val_mask"].numpy()
            test_mask = raw["test_mask"].numpy()

            # Leakage-safe scaling fitted exclusively on train set
            scaler = LeakageSafeScaler(method=scaler_method)
            scaler.fit(X_all[train_mask])
            X_scaled = scaler.transform(X_all)

            pca_meta = None
            if apply_pca:
                pca = LeakageSafePCA(variance_threshold=pca_variance_threshold)
                pca.fit(X_scaled[train_mask])
                X_final = pca.transform(X_scaled)
                pca_meta = pca.to_dict()
                print(f"PCA reduced dimensions from {X_all.shape[1]} to {pca_meta['selected_components']} (Var: {pca_meta['cumulative_variance_explained']*100:.1f}%)")
            else:
                X_final = X_scaled

            processed_features = torch.tensor(X_final, dtype=torch.float32)
        else:
            # Tabular splits (Credit Card / PaySim)
            prep_res = run_stage2_preprocessing(
                raw["X_train"], raw["X_val"], raw["X_test"],
                scaler_method=scaler_method,
                apply_pca=apply_pca,
                pca_variance_threshold=pca_variance_threshold
            )
            processed_features = prep_res
            pca_meta = prep_res["pca"]

        duration = round(time.time() - t0, 3)
        print(f"Preprocessing completed in {duration}s | Scaling: {scaler_method.upper()} | PCA: {bool(apply_pca)}")
        self.stage2_data = {
            "status": "COMPLETED",
            "scaler_method": scaler_method,
            "pca_enabled": apply_pca,
            "pca_metadata": pca_meta,
            "processed_features": processed_features,
            "duration_seconds": duration
        }
        return self.stage2_data

    # =========================================================================
    # Stage 3: Graph Construction
    # Nodes • Edges • Transaction Relationships
    # =========================================================================
    def run_stage3_graph_construction(self, knn_k: int = 5) -> Any:
        print(f"\n{'='*70}\n[STAGE 3] Graph Construction (Nodes • Edges • Transaction Relationships)\n{'='*70}")
        if self.stage2_data is None:
            raise RuntimeError("Must execute Stage 2 before Stage 3!")

        t0 = time.time()
        raw = self.stage1_data["raw_data"]
        features = self.stage2_data["processed_features"]

        if isinstance(features, torch.Tensor):
            # Explicit graph topology (Elliptic)
            graph_data = build_pyg_graph(
                x=features,
                edge_index=raw["edge_index"],
                y=raw["y"],
                train_mask=raw.get("train_mask"),
                val_mask=raw.get("val_mask"),
                test_mask=raw.get("test_mask"),
                time_steps=raw.get("time_steps")
            )
        else:
            # Tabular dataset: Construct KNN feature-similarity transaction relationships
            print(f"Constructing KNN similarity graph (k={knn_k}) for tabular transactions...")
            X_train = features["X_train"]
            y_train = torch.tensor(raw["y_train"], dtype=torch.long)
            edge_index = build_knn_similarity_graph(X_train, k=knn_k)

            n_samples = len(X_train)
            n_train = int(n_samples * 0.70)
            n_val = int(n_samples * 0.15)
            train_mask = torch.zeros(n_samples, dtype=torch.bool)
            train_mask[:n_train] = True
            val_mask = torch.zeros(n_samples, dtype=torch.bool)
            val_mask[n_train:n_train + n_val] = True
            test_mask = torch.zeros(n_samples, dtype=torch.bool)
            test_mask[n_train + n_val:] = True

            graph_data = build_pyg_graph(
                x=torch.tensor(X_train, dtype=torch.float32),
                edge_index=edge_index,
                y=y_train,
                train_mask=train_mask,
                val_mask=val_mask,
                test_mask=test_mask
            )

        duration = round(time.time() - t0, 3)
        print(f"Graph constructed: {graph_data.num_nodes} Nodes, {graph_data.num_edges} Transaction Edges (in {duration}s)")
        self.stage3_graph = graph_data
        return graph_data

    # =========================================================================
    # Stage 4: GNN-Based Fraud Detection
    # GCN • GAT • GraphSAGE and selected enhancements
    # =========================================================================
    def run_stage4_gnn_detection(
        self,
        model_type: str = "graphsage",
        use_contrastive: bool = True,
        use_focal_loss: bool = True,
        hidden_dim: int = 64,
        epochs: int = 15,
        lr: float = 0.005
    ) -> nn.Module:
        print(f"\n{'='*70}\n[STAGE 4] GNN-Based Fraud Detection ({model_type.upper()} + Enhancements)\n{'='*70}")
        if self.stage3_graph is None:
            raise RuntimeError("Must execute Stage 3 before Stage 4!")

        t0 = time.time()
        in_dim = self.stage3_graph.num_features

        # Select GNN Architecture
        if model_type.lower() == "gcn":
            model = GCN(in_channels=in_dim, hidden_channels=hidden_dim, out_channels=1, dropout=0.3)
        elif model_type.lower() == "gat":
            model = GAT(in_channels=in_dim, hidden_channels=hidden_dim, out_channels=1, heads=4, dropout=0.3)
        else:
            model = GraphSAGE(in_channels=in_dim, hidden_channels=hidden_dim, out_channels=1, dropout=0.3)

        # Select Loss Enhancement
        if use_focal_loss:
            loss_fn = FocalLoss(alpha=0.75, gamma=2.0)
            print("Loss Enhancement: Binary Focal Loss (gamma=2.0, alpha=0.75)")
        else:
            loss_fn = WeightedBCELoss(pos_weight=5.0)
            print("Loss Enhancement: Class-Weighted BCE Loss (pos_weight=5.0)")

        if use_contrastive:
            print("Representation Learning: InfoNCE Contrastive Regularizer enabled (weight=0.25)")

        trainer = GNNTrainer(
            model=model,
            loss_fn=loss_fn,
            lr=lr,
            use_contrastive=use_contrastive,
            contrastive_weight=0.25
        )

        fit_results = trainer.fit(self.stage3_graph, max_epochs=epochs, patience=5, verbose=True)
        duration = round(time.time() - t0, 3)

        self.stage4_model = model
        self.stage4_trainer = trainer
        self.stage4_fit_results = fit_results
        val_f1 = fit_results.get("val_metrics", {}).get("f1_score", 0.0)
        print(f"GNN Training Finished in {duration}s | Val F1: {val_f1:.4f}")
        return model

    # =========================================================================
    # Stage 5: Final Fraud Prediction
    # Fraud / Legitimate + Risk Score
    # =========================================================================
    def run_stage5_fraud_prediction(self, threshold: Optional[float] = None) -> Dict[str, Any]:
        print(f"\n{'='*70}\n[STAGE 5] Final Fraud Prediction (Fraud / Legitimate + Risk Score)\n{'='*70}")
        if self.stage4_model is None or self.stage4_trainer is None:
            raise RuntimeError("Must execute Stage 4 before Stage 5!")

        t0 = time.time()
        opt_thresh = threshold or self.stage4_fit_results.get("optimal_threshold", 0.50)
        test_metrics = self.stage4_fit_results.get("test_metrics", {})

        # Compute predictions across all test entities
        self.stage4_model.eval()
        with torch.no_grad():
            logits, _ = self.stage4_model(self.stage3_graph.x, self.stage3_graph.edge_index)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()

        test_mask = self.stage3_graph.test_mask.cpu().numpy()
        test_probs = probs[test_mask]
        test_preds = (test_probs >= opt_thresh).astype(int)

        high_risk_count = int((test_probs >= 0.70).sum())
        suspicious_count = int(((test_probs >= 0.40) & (test_probs < 0.70)).sum())
        clean_count = int((test_probs < 0.40).sum())

        prediction_summary = {
            "optimal_threshold": opt_thresh,
            "test_sample_count": len(test_probs),
            "predicted_fraud_count": int((test_preds == 1).sum()),
            "predicted_legit_count": int((test_preds == 0).sum()),
            "risk_score_tiers": {
                "critical_high_risk_ge_70": high_risk_count,
                "suspicious_elevated_40_to_70": suspicious_count,
                "clean_normal_lt_40": clean_count
            },
            "metrics": {
                "auc_roc": test_metrics.get("auc_roc", 0.0),
                "pr_auc": test_metrics.get("pr_auc", 0.0),
                "f1_score": test_metrics.get("f1_score", 0.0),
                "recall": test_metrics.get("recall", 0.0),
                "precision": test_metrics.get("precision", 0.0)
            },
            "confusion_matrix": test_metrics.get("confusion_matrix", {})
        }

        duration = round(time.time() - t0, 3)
        print(f"Prediction generated in {duration}s | Optimal Threshold: {opt_thresh}")
        print(f"Risk Tiers -> Critical Risk: {high_risk_count} | Suspicious: {suspicious_count} | Clean: {clean_count}")
        print(f"Test Recall: {prediction_summary['metrics']['recall']*100:.2f}% | Precision: {prediction_summary['metrics']['precision']*100:.2f}% | PR-AUC: {prediction_summary['metrics']['pr_auc']:.4f}")

        self.stage5_predictions = prediction_summary
        return prediction_summary

    # =========================================================================
    # Stage 6: Web Dashboard and Visualization
    # Alerts • Graph Visualization • Analytics • Reports
    # =========================================================================
    def run_stage6_web_dashboard_export(
        self,
        output_file: Optional[str] = None
    ) -> Dict[str, Any]:
        print(f"\n{'='*70}\n[STAGE 6] Web Dashboard and Visualization (Alerts • Graph Visualization • Analytics • Reports)\n{'='*70}")
        if self.stage5_predictions is None:
            raise RuntimeError("Must execute Stage 5 before Stage 6!")

        t0 = time.time()
        out_path = output_file or os.path.join(PROJECT_ROOT, "outputs", "pipeline_summary.json")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        dashboard_payload = {
            "pipeline_version": "2.0.0",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "architecture_blueprint": [
                {
                    "stage": 1,
                    "title": "Financial Transaction Datasets",
                    "components": ["Credit Card", "PaySim", "Elliptic", "DGraph-Fin"],
                    "active_dataset": self.dataset_name,
                    "status": "COMPLETED"
                },
                {
                    "stage": 2,
                    "title": "Data Preprocessing and Feature Extraction",
                    "components": ["Cleaning", "Scaling", "PCA"],
                    "parameters": self.stage2_data["scaler_method"],
                    "pca_enabled": self.stage2_data["pca_enabled"],
                    "status": "COMPLETED"
                },
                {
                    "stage": 3,
                    "title": "Graph Construction",
                    "components": ["Nodes", "Edges", "Transaction Relationships"],
                    "nodes": self.stage3_graph.num_nodes,
                    "edges": self.stage3_graph.num_edges,
                    "status": "COMPLETED"
                },
                {
                    "stage": 4,
                    "title": "GNN-Based Fraud Detection",
                    "components": ["GCN", "GAT", "GraphSAGE", "Contrastive Learning", "Focal Loss"],
                    "active_model": type(self.stage4_model).__name__,
                    "status": "COMPLETED"
                },
                {
                    "stage": 5,
                    "title": "Final Fraud Prediction",
                    "components": ["Fraud / Legitimate Classification", "Calibrated Risk Score"],
                    "optimal_threshold": self.stage5_predictions["optimal_threshold"],
                    "metrics": self.stage5_predictions["metrics"],
                    "status": "COMPLETED"
                },
                {
                    "stage": 6,
                    "title": "Web Dashboard and Visualization",
                    "components": ["Alerts", "Graph Visualization", "Analytics", "Reports"],
                    "ui_endpoint": "http://127.0.0.1:8000",
                    "status": "READY"
                }
            ],
            "predictions_summary": self.stage5_predictions
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(dashboard_payload, f, indent=2)

        duration = round(time.time() - t0, 3)
        print(f"Web Dashboard payload exported to: {out_path} (in {duration}s)")
        print(f"Access Web Dashboard at: http://127.0.0.1:8000 or open graphshield/index.html")
        self.stage6_export = dashboard_payload
        return dashboard_payload

    def run_all(self, time_step_limit: Optional[int] = 15, epochs: int = 15) -> Dict[str, Any]:
        """Runs the entire 6-stage end-to-end pipeline sequentially."""
        t_start = time.time()
        self.run_stage1_datasets(time_step_limit=time_step_limit)
        self.run_stage2_preprocessing(scaler_method="robust", apply_pca=False)
        self.run_stage3_graph_construction()
        self.run_stage4_gnn_detection(model_type="graphsage", use_contrastive=True, use_focal_loss=True, epochs=epochs)
        self.run_stage5_fraud_prediction()
        summary = self.run_stage6_web_dashboard_export()
        total_time = round(time.time() - t_start, 2)
        print(f"\n{'='*70}\nMaster 6-Stage Pipeline Complete in {total_time}s!\n{'='*70}\n")
        return summary


def main():
    parser = argparse.ArgumentParser(description="Master 6-Stage GNN Financial Fraud Detection Pipeline")
    parser.add_argument("--dataset", type=str, default="elliptic", choices=["elliptic", "creditcard", "paysim", "dgraph"], help="Dataset to process")
    parser.add_argument("--model", type=str, default="graphsage", choices=["graphsage", "gcn", "gat"], help="GNN model architecture")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs for GNN")
    parser.add_argument("--time-steps", type=int, default=None, help="Optional time step limit for Elliptic (default: full 49 steps, e.g. 15 for fast mode)")
    parser.add_argument("--pca", action="store_true", help="Enable PCA feature extraction")
    args = parser.parse_args()

    pipeline = FraudDetectionPipeline(dataset_name=args.dataset)
    pipeline.run_stage1_datasets(time_step_limit=args.time_steps)
    pipeline.run_stage2_preprocessing(scaler_method="robust", apply_pca=args.pca)
    pipeline.run_stage3_graph_construction()
    pipeline.run_stage4_gnn_detection(model_type=args.model, use_contrastive=True, use_focal_loss=True, epochs=args.epochs)
    pipeline.run_stage5_fraud_prediction()
    pipeline.run_stage6_web_dashboard_export()


if __name__ == "__main__":
    main()

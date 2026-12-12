"""
Unit Tests for the 6-Stage Fraud Detection Architecture
======================================================
Tests each stage of the project pipeline:
Stage 1: Financial Transaction Datasets
Stage 2: Data Preprocessing and Feature Extraction
Stage 3: Graph Construction
Stage 4: GNN-Based Fraud Detection
Stage 5: Final Fraud Prediction
Stage 6: Web Dashboard and Visualization Export
"""

import unittest
import os
import sys
import tempfile
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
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
    build_paysim_bipartite_graph,
    extract_ego_subgraph
)
from src.models.graphsage import GraphSAGE
from src.models.gcn import GCN
from src.models.gat import GAT
from src.models.losses import FocalLoss
from src.models.contrastive import InfoNCELoss, create_feature_augmented_view
from src.training.evaluation import find_optimal_threshold, compute_metrics
from src.pipeline.master_pipeline import FraudDetectionPipeline


class TestPipelineStages(unittest.TestCase):

    def test_stage1_loaders(self):
        """Stage 1: Financial Transaction Datasets"""
        # Test factory helper
        loader_elliptic = get_dataset_loader("elliptic")
        self.assertIsInstance(loader_elliptic, EllipticDataLoader)

        loader_cc = get_dataset_loader("creditcard")
        self.assertIsInstance(loader_cc, CreditCardDataLoader)

        loader_ps = get_dataset_loader("paysim")
        self.assertIsInstance(loader_ps, PaySimDataLoader)

        loader_dg = get_dataset_loader("dgraph")
        self.assertIsInstance(loader_dg, DGraphFinDataLoader)

        # Test small data load for Credit Card
        cc_splits = loader_cc.load_splits()
        self.assertIn("X_train", cc_splits)
        self.assertIn("metadata", cc_splits)
        self.assertEqual(cc_splits["metadata"]["name"], "Credit Card Fraud Detection Dataset")

    def test_stage2_preprocessing(self):
        """Stage 2: Data Preprocessing and Feature Extraction (Cleaning • Scaling • PCA)"""
        # Cleaning test
        df = pd.DataFrame({
            "f1": [1.0, 2.0, np.inf, 1.0],
            "f2": [10.0, np.nan, 30.0, 10.0],
            "target": [0, 1, 0, 0]
        })
        clean_df, stats = DataCleaner.clean_dataframe(df, ["f1", "f2"], "target")
        self.assertEqual(stats["duplicates_removed"], 1)
        self.assertFalse(np.isinf(clean_df["f1"]).any())
        self.assertFalse(clean_df["f2"].isnull().any())

        # Scaling test (leakage safe)
        X_train = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [100.0, 1000.0]])
        X_test = np.array([[2.0, 25.0]])
        scaler = LeakageSafeScaler(method="robust")
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)
        self.assertEqual(X_tr_s.shape, X_train.shape)
        self.assertEqual(X_te_s.shape, X_test.shape)

        # PCA test (leakage safe, 95% variance)
        pca = LeakageSafePCA(variance_threshold=0.95)
        X_pca_tr = pca.fit_transform(X_tr_s)
        X_pca_te = pca.transform(X_te_s)
        self.assertLessEqual(X_pca_tr.shape[1], X_tr_s.shape[1])
        self.assertEqual(X_pca_te.shape[1], X_pca_tr.shape[1])

        # Stage 2 run wrapper
        res = run_stage2_preprocessing(X_train, X_test, X_test, scaler_method="robust", apply_pca=True)
        self.assertIn("pca", res)
        self.assertIn("scaler", res)

    def test_stage3_graph_construction(self):
        """Stage 3: Graph Construction (Nodes • Edges • Transaction Relationships)"""
        # Test KNN feature similarity graph for tabular data
        X = np.random.randn(20, 8)
        edge_index = build_knn_similarity_graph(X, k=3)
        self.assertEqual(edge_index.dim(), 2)
        self.assertEqual(edge_index.size(0), 2)
        self.assertGreater(edge_index.size(1), 0)

        # Test Transaction flow graph
        edges_df = pd.DataFrame({
            "src_node_idx": [0, 1, 2, 3],
            "dst_node_idx": [1, 2, 3, 0],
            "amount": [10.5, 2.0, 15.0, 8.4]
        })
        flow_edge_index, flow_attr, stats = build_transaction_flow_graph(edges_df, amount_col="amount")
        self.assertEqual(stats["num_edges"], 4)
        self.assertEqual(flow_attr.size(0), 4)

        # Test PyG graph object creation
        pyg_data = build_pyg_graph(
            x=torch.tensor(X, dtype=torch.float32),
            edge_index=edge_index,
            y=torch.zeros(20, dtype=torch.long)
        )
        self.assertEqual(pyg_data.num_nodes, 20)
        self.assertEqual(pyg_data.num_edges, edge_index.size(1))

        # Test Ego subgraph extraction
        nodes_sub, sub_edges, sub_list = extract_ego_subgraph(0, edge_index, num_hops=1)
        self.assertIn(0, sub_list)
        self.assertGreater(len(sub_list), 0)

    def test_stage4_gnn_detection(self):
        """Stage 4: GNN-Based Fraud Detection (GCN • GAT • GraphSAGE & enhancements)"""
        x = torch.randn(15, 16)
        edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)

        # GCN
        gcn = GCN(in_channels=16, hidden_channels=32, out_channels=1)
        out_gcn, _ = gcn(x, edge_index)
        self.assertEqual(out_gcn.shape, (15,))

        # GAT
        gat = GAT(in_channels=16, hidden_channels=32, out_channels=1, heads=4)
        out_gat, _ = gat(x, edge_index)
        self.assertEqual(out_gat.shape, (15,))

        # GraphSAGE
        sage = GraphSAGE(in_channels=16, hidden_channels=32, out_channels=1)
        out_sage, _ = sage(x, edge_index)
        self.assertEqual(out_sage.shape, (15,))

        # Focal Loss
        targets = torch.tensor([0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0], dtype=torch.float32)
        focal = FocalLoss(alpha=0.75, gamma=2.0)
        loss = focal(out_sage, targets)
        self.assertGreater(loss.item(), 0.0)

        # Contrastive regularizer
        aug_x1 = create_feature_augmented_view(x, mask_prob=0.1)
        aug_x2 = create_feature_augmented_view(x, mask_prob=0.1)
        infonce = InfoNCELoss(temperature=0.2)
        c_loss = infonce(aug_x1, aug_x2)
        self.assertGreater(c_loss.item(), 0.0)

    def test_stage5_fraud_prediction(self):
        """Stage 5: Final Fraud Prediction (Fraud / Legitimate + Risk Score)"""
        y_true = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0, 1])
        y_probs = np.array([0.1, 0.2, 0.85, 0.35, 0.92, 0.15, 0.78, 0.25, 0.05, 0.65])

        opt_thresh, best_f1 = find_optimal_threshold(y_true, y_probs, target_metric="f1")
        self.assertGreaterEqual(opt_thresh, 0.0)
        self.assertLessEqual(opt_thresh, 1.0)

        metrics = compute_metrics(y_true, y_probs, threshold=opt_thresh, split_name="test")
        self.assertIn("f1_score", metrics)
        self.assertIn("pr_auc", metrics)
        self.assertIn("auc_roc", metrics)
        self.assertIn("confusion_matrix", metrics)

    def test_stage6_pipeline_export(self):
        """Stage 6: Web Dashboard and Visualization Export"""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, "test_pipeline.json")
            pipeline = FraudDetectionPipeline(dataset_name="creditcard")
            pipeline.run_stage1_datasets(sample_limit=100)
            # Ensure at least 1 positive sample in splits
            pipeline.stage1_data["raw_data"]["y_val"][0] = 1
            pipeline.stage1_data["raw_data"]["y_test"][0] = 1
            pipeline.run_stage2_preprocessing()
            pipeline.run_stage3_graph_construction(knn_k=3)
            pipeline.run_stage4_gnn_detection(epochs=2)
            pipeline.run_stage5_fraud_prediction()
            summary = pipeline.run_stage6_web_dashboard_export(output_file=out_file)

            self.assertTrue(os.path.exists(out_file))
            self.assertEqual(len(summary["architecture_blueprint"]), 6)
            self.assertEqual(summary["architecture_blueprint"][0]["title"], "Financial Transaction Datasets")
            self.assertEqual(summary["architecture_blueprint"][5]["title"], "Web Dashboard and Visualization")


if __name__ == "__main__":
    unittest.main()

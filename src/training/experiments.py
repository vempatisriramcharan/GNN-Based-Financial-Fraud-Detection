"""
Master Experiment Runner
========================
Trains and benchmarks all 8 model configurations under identical splits:
1. Logistic Regression (balanced)
2. Random Forest (balanced)
3. Gradient Boosted Trees (HistGradientBoosting / XGBoost)
4. GCN (Graph Convolutional Network)
5. GAT (Graph Attention Network)
6. GraphSAGE (standard BCE)
7. GraphSAGE + Focal Loss
8. GraphSAGE + Contrastive Learning + Focal Loss (Proposed Model)

Saves all checkpoints, threshold calibrations, and generates benchmark_results.json.
"""

import os
import sys
import time
import json
import random
import numpy as np
import torch
import torch.nn as nn

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.loaders import EllipticDataLoader
from src.graph.construction import build_pyg_graph
from src.graph.validation import validate_graph
from src.models.graphsage import GraphSAGE
from src.models.gcn import GCN
from src.models.gat import GAT
from src.models.losses import FocalLoss, WeightedBCELoss
from src.models.tabular_models import TabularBaselines
from src.training.evaluation import find_optimal_threshold, compute_metrics
from src.training.trainer import GNNTrainer


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_tabular_experiment(model_name: str, train_fn, X_train, y_train, X_val, y_val, X_test, y_test):
    print(f"\n--- Running Tabular Model: {model_name} ---")
    t0 = time.time()
    model = train_fn(X_train, y_train)
    duration = round(time.time() - t0, 2)

    val_probs = model.predict_proba(X_val)[:, 1]
    optimal_thresh, val_f1 = find_optimal_threshold(y_val, val_probs, target_metric="f1")
    val_metrics = compute_metrics(y_val, val_probs, threshold=optimal_thresh, split_name="validation")

    test_probs = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, test_probs, threshold=optimal_thresh, split_name="test")

    print(f"Optimal Threshold: {optimal_thresh} | Val F1: {val_metrics['f1_score']} | Test PR-AUC: {test_metrics['pr_auc']} | Test F1: {test_metrics['f1_score']} (took {duration}s)")

    return {
        "model_name": model_name,
        "category": "Tabular Baseline",
        "training_duration_seconds": duration,
        "optimal_threshold": optimal_thresh,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "model_instance": model
    }


def run_gnn_experiment(
    model_name: str,
    model: nn.Module,
    loss_fn: nn.Module,
    data,
    use_contrastive: bool = False,
    max_epochs: int = 40,
    lr: float = 0.005,
    patience: int = 8
):
    print(f"\n--- Running GNN Model: {model_name} ---")
    trainer = GNNTrainer(
        model=model,
        loss_fn=loss_fn,
        lr=lr,
        use_contrastive=use_contrastive,
        contrastive_weight=0.25,
        contrastive_temp=0.2
    )

    fit_results = trainer.fit(data, max_epochs=max_epochs, patience=patience, verbose=True)

    print(f"Done in {fit_results['training_duration_seconds']}s | Optimal Threshold: {fit_results['optimal_threshold']} | Test PR-AUC: {fit_results['test_metrics']['pr_auc']} | Test F1: {fit_results['test_metrics']['f1_score']}")

    return {
        "model_name": model_name,
        "category": "Graph Neural Network",
        "training_duration_seconds": fit_results["training_duration_seconds"],
        "epochs_trained": fit_results["epochs_trained"],
        "optimal_threshold": fit_results["optimal_threshold"],
        "val_metrics": fit_results["val_metrics"],
        "test_metrics": fit_results["test_metrics"],
        "history": fit_results["history"],
        "trainer": trainer
    }


def run_all_experiments(max_gnn_epochs: int = 35):
    set_seed(42)
    start_time = time.time()

    print("=" * 80)
    print("      GNN FINANCIAL FRAUD DETECTION - BENCHMARK EXPERIMENTS RUNNER      ")
    print("=" * 80)

    # 1. Load Data
    print("\n[Step 1/3] Loading Elliptic Bitcoin Transaction Dataset...")
    loader = EllipticDataLoader()
    raw = loader.load()

    # Construct and validate graph
    data = build_pyg_graph(
        x=raw["x"],
        edge_index=raw["edge_index"],
        y=raw["y"],
        train_mask=raw["train_mask"],
        val_mask=raw["val_mask"],
        test_mask=raw["test_mask"],
        time_steps=raw["time_steps"]
    )
    val_report = validate_graph(data)
    print(f"Graph Integrity Validated: {val_report['num_nodes']} nodes, {val_report['num_edges']} edges. Zero leakage confirmed.")

    # Prepare tabular arrays for non-graph baselines
    train_mask_np = raw["train_mask"].numpy()
    val_mask_np = raw["val_mask"].numpy()
    test_mask_np = raw["test_mask"].numpy()

    X_train = raw["x"][train_mask_np].numpy()
    y_train = raw["y"][train_mask_np].numpy()
    X_val = raw["x"][val_mask_np].numpy()
    y_val = raw["y"][val_mask_np].numpy()
    X_test = raw["x"][test_mask_np].numpy()
    y_test = raw["y"][test_mask_np].numpy()

    in_channels = data.x.size(1)
    results = {}
    checkpoints_dir = os.path.join(PROJECT_ROOT, "outputs", "checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    # 2. Run Tabular Baselines
    print("\n[Step 2/3] Benchmarking Tabular Models...")

    # Model 1: Logistic Regression
    res_lr = run_tabular_experiment(
        "Logistic Regression",
        TabularBaselines.train_logistic_regression,
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    results["logistic_regression"] = res_lr

    # Model 2: Random Forest
    res_rf = run_tabular_experiment(
        "Random Forest",
        TabularBaselines.train_random_forest,
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    results["random_forest"] = res_rf

    # Model 3: Gradient Boosted Decision Trees (HistGradientBoosting / XGBoost)
    res_gb = run_tabular_experiment(
        "Gradient Boosted Trees (XGB/HGB)",
        TabularBaselines.train_gradient_boosting,
        X_train, y_train, X_val, y_val, X_test, y_test
    )
    results["gradient_boosting"] = res_gb

    # 3. Run GNN Models
    print("\n[Step 3/3] Benchmarking Graph Neural Networks...")
    imbalance_ratio = raw["metadata"]["class_imbalance_ratio"]

    # Model 4: GCN Baseline
    gcn_model = GCN(in_channels=in_channels, hidden_channels=64, dropout=0.3)
    loss_bce = WeightedBCELoss(pos_weight=imbalance_ratio)
    res_gcn = run_gnn_experiment("GCN Baseline", gcn_model, loss_bce, data, use_contrastive=False, max_epochs=max_gnn_epochs)
    res_gcn["trainer"].save_checkpoint(os.path.join(checkpoints_dir, "gcn_baseline.pt"), {"name": "GCN Baseline"})
    results["gcn_baseline"] = res_gcn

    # Model 5: GAT Baseline
    gat_model = GAT(in_channels=in_channels, hidden_channels=64, heads=2, dropout=0.3)
    res_gat = run_gnn_experiment("GAT Baseline", gat_model, loss_bce, data, use_contrastive=False, max_epochs=max_gnn_epochs, patience=6)
    res_gat["trainer"].save_checkpoint(os.path.join(checkpoints_dir, "gat_baseline.pt"), {"name": "GAT Baseline"})
    results["gat_baseline"] = res_gat

    # Model 6: GraphSAGE + BCE
    sage_bce_model = GraphSAGE(in_channels=in_channels, hidden_channels=64, aggr="mean", dropout=0.3)
    res_sage_bce = run_gnn_experiment("GraphSAGE (Standard BCE)", sage_bce_model, loss_bce, data, use_contrastive=False, max_epochs=max_gnn_epochs)
    res_sage_bce["trainer"].save_checkpoint(os.path.join(checkpoints_dir, "graphsage_bce.pt"), {"name": "GraphSAGE (Standard BCE)"})
    results["graphsage_bce"] = res_sage_bce

    # Model 7: GraphSAGE + Focal Loss
    sage_focal_model = GraphSAGE(in_channels=in_channels, hidden_channels=64, aggr="mean", dropout=0.3)
    loss_focal = FocalLoss(alpha=0.75, gamma=2.0)
    res_sage_focal = run_gnn_experiment("GraphSAGE + Focal Loss", sage_focal_model, loss_focal, data, use_contrastive=False, max_epochs=max_gnn_epochs)
    res_sage_focal["trainer"].save_checkpoint(os.path.join(checkpoints_dir, "graphsage_focal.pt"), {"name": "GraphSAGE + Focal Loss"})
    results["graphsage_focal"] = res_sage_focal

    # Model 8: GraphSAGE + Contrastive Learning + Focal Loss (Proposed Model)
    sage_prop_model = GraphSAGE(in_channels=in_channels, hidden_channels=64, aggr="mean", dropout=0.3)
    res_prop = run_gnn_experiment(
        "GraphSAGE + Contrastive + Focal (Proposed)",
        sage_prop_model,
        loss_focal,
        data,
        use_contrastive=True,
        max_epochs=max_gnn_epochs
    )
    res_prop["trainer"].save_checkpoint(os.path.join(checkpoints_dir, "graphsage_proposed.pt"), {"name": "GraphSAGE Proposed Model"})
    results["graphsage_proposed"] = res_prop

    # 4. Generate Master Comparison Table & Summary
    print("\n" + "=" * 100)
    print("                      FINAL BENCHMARK COMPARISON TABLE (TEST SPLIT)                      ")
    print("=" * 100)
    header = f"{'Model Name':<42} | {'PR-AUC':<8} | {'ROC-AUC':<8} | {'F1':<8} | {'Recall':<8} | {'Precision':<9} | {'Thresh':<6}"
    print(header)
    print("-" * 100)

    serializable_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": "Elliptic Bitcoin Transaction Graph",
        "benchmark_splits": {
            "train": {"nodes": int(raw["train_mask"].sum()), "fraud": int((raw["y"][raw["train_mask"]] == 1).sum())},
            "val": {"nodes": int(raw["val_mask"].sum()), "fraud": int((raw["y"][raw["val_mask"]] == 1).sum())},
            "test": {"nodes": int(raw["test_mask"].sum()), "fraud": int((raw["y"][raw["test_mask"]] == 1).sum())}
        },
        "models": {}
    }

    for key, res in results.items():
        tm = res["test_metrics"]
        opt_th = res["optimal_threshold"]
        print(f"{res['model_name']:<42} | {tm['pr_auc']:<8.4f} | {tm['auc_roc']:<8.4f} | {tm['f1_score']:<8.4f} | {tm['recall']:<8.4f} | {tm['precision']:<9.4f} | {opt_th:<6.2f}")

        serializable_summary["models"][key] = {
            "model_name": res["model_name"],
            "category": res["category"],
            "training_duration_seconds": res["training_duration_seconds"],
            "optimal_threshold": opt_th,
            "test_metrics": tm,
            "val_metrics": res["val_metrics"],
            "history": res.get("history", {})
        }

    print("=" * 100)

    # Save to outputs/benchmark_results.json
    out_json = os.path.join(PROJECT_ROOT, "outputs", "benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(serializable_summary, f, indent=2)
    print(f"\nBenchmark report successfully saved to: {out_json}")

    return serializable_summary


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    run_all_experiments(max_gnn_epochs=epochs)

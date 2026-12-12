"""
Elliptic Bitcoin Graph & Tabular Dataset Preprocessing Pipeline
==============================================================
Source:
- Classes: d:/ITP/Datasets/Elliptic Bitcoin Dataset/elliptic_txs_classes.csv
- Edges:   d:/ITP/Datasets/Elliptic Bitcoin Dataset/elliptic_txs_edgelist.csv
- Features:d:/ITP/Datasets/Elliptic Bitcoin Dataset/elliptic_txs_features.csv

Dataset Context (Weber et al., 2019):
- 203,769 Bitcoin transaction nodes across 49 distinct time steps (~2 weeks each).
- 234,355 directed payment edges.
- 165 features per transaction:
  * 93 local features (in/out-degree, fee, transacted volume, etc.)
  * 72 aggregate features (one-hop neighbor statistics)
- Classes:
  * '1': Illicit / Fraudulent (4,545 transactions)
  * '2': Licit / Legitimate (42,019 transactions)
  * 'unknown': Unlabeled / Background (157,205 transactions)

Preprocessing Steps:
1. Label standardizing: '1' -> 1 (illicit), '2' -> 0 (licit), 'unknown' -> -1 (unlabeled).
2. Assign standardized column names to 167 feature dimensions.
3. Graph Topology & Structural Feature Engineering:
   - Compute in-degree, out-degree, total-degree, and flow ratios per transaction node.
   - Construct contiguous 0-indexed node mappings (node_idx) for GNN / graph processing.
   - Remap directed edges to src_node_idx, dst_node_idx.
4. Benchmark Chronological Splitting (Weber et al.):
   - Train split: Time steps 1 - 27
   - Validation split: Time steps 28 - 34
   - Out-of-Time Test split: Time steps 35 - 49
5. Supervised Labeled Datasets Extraction:
   - Filter out unknown (-1) transactions for supervised benchmarking.
6. Export:
   - Full unified node feature table (Parquet + CSV).
   - Re-indexed edge list (Parquet + CSV).
   - Labeled benchmark train/val/test splits (Parquet + CSV).
   - Comprehensive JSON metadata summary.
"""

import os
import json
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def preprocess_elliptic(
    classes_path: str = None,
    edges_path: str = None,
    features_path: str = None,
    output_dir: str = None
):
    if classes_path is None:
        classes_path = os.path.join(BASE_DIR, "Datasets", "Elliptic Bitcoin Dataset", "elliptic_txs_classes.csv")
    if edges_path is None:
        edges_path = os.path.join(BASE_DIR, "Datasets", "Elliptic Bitcoin Dataset", "elliptic_txs_edgelist.csv")
    if features_path is None:
        features_path = os.path.join(BASE_DIR, "Datasets", "Elliptic Bitcoin Dataset", "elliptic_txs_features.csv")
    if output_dir is None:
        output_dir = os.path.join(BASE_DIR, "processed_datasets", "Elliptic_Bitcoin")
    print("=" * 70)
    print("STARTING ELLIPTIC BITCOIN GRAPH & TABULAR PREPROCESSING PIPELINE")
    print("=" * 70)
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Classes
    print(f"[1/6] Loading transaction classes from: {classes_path}")
    df_classes = pd.read_csv(classes_path)
    # Map classes: '1' -> 1, '2' -> 0, 'unknown' -> -1
    label_map = {"1": 1, "2": 0, "unknown": -1}
    df_classes["class"] = df_classes["class"].astype(str).map(label_map).astype("int8")
    print(f"      Classes distribution: Illicit (1): {(df_classes['class'] == 1).sum():,}, "
          f"Licit (0): {(df_classes['class'] == 0).sum():,}, "
          f"Unknown (-1): {(df_classes['class'] == -1).sum():,}")

    # 2. Load Features
    print(f"[2/6] Loading transaction features from: {features_path}")
    # Construct descriptive column names
    col_names = ["txId", "time_step"]
    col_names += [f"local_feat_{i}" for i in range(1, 94)]
    col_names += [f"agg_feat_{i}" for i in range(1, 73)]

    df_features = pd.read_csv(features_path, header=None, names=col_names)
    print(f"      Features shape: {df_features.shape[0]:,} rows, {df_features.shape[1]} columns")

    # 3. Load Edges & Compute Graph Topology Features
    print(f"[3/6] Loading graph edge list from: {edges_path} and computing degree metrics...")
    df_edges = pd.read_csv(edges_path)
    print(f"      Edge count: {len(df_edges):,} directed edges")

    # Compute graph degrees per txId
    out_degrees = df_edges["txId1"].value_counts().rename("graph_out_degree")
    in_degrees = df_edges["txId2"].value_counts().rename("graph_in_degree")

    # 4. Merge Node Features, Classes, and Graph Degree Features
    print("[4/6] Merging node features, labels, and graph topological attributes...")
    df_nodes = df_features.merge(df_classes, on="txId", how="left")
    df_nodes = df_nodes.merge(in_degrees, left_on="txId", right_index=True, how="left").fillna({"graph_in_degree": 0})
    df_nodes = df_nodes.merge(out_degrees, left_on="txId", right_index=True, how="left").fillna({"graph_out_degree": 0})
    df_nodes = df_nodes.copy()

    in_deg = df_nodes["graph_in_degree"].astype("int32")
    out_deg = df_nodes["graph_out_degree"].astype("int32")
    total_deg = (in_deg + out_deg).astype("int32")
    deg_ratio = (out_deg / (in_deg + 1.0)).astype("float32")

    # Map txId to contiguous 0-indexed integer IDs for GNNs
    unique_txids = df_nodes["txId"].unique()
    txid_to_idx = {txid: idx for idx, txid in enumerate(unique_txids)}
    node_idx_series = df_nodes["txId"].map(txid_to_idx).astype("int32")

    df_nodes["graph_in_degree"] = in_deg
    df_nodes["graph_out_degree"] = out_deg
    df_nodes["graph_total_degree"] = total_deg
    df_nodes["graph_degree_ratio"] = deg_ratio
    df_nodes["node_idx"] = node_idx_series

    # Re-order columns so node identifiers and metadata are at the front
    front_cols = ["node_idx", "txId", "time_step", "class", "graph_in_degree", "graph_out_degree", "graph_total_degree", "graph_degree_ratio"]
    feature_cols = [c for c in df_nodes.columns if c not in front_cols]
    df_nodes = df_nodes[front_cols + feature_cols]

    # Map edges to contiguous node indices
    df_edges_mapped = df_edges.copy()
    df_edges_mapped["src_node_idx"] = df_edges_mapped["txId1"].map(txid_to_idx)
    df_edges_mapped["dst_node_idx"] = df_edges_mapped["txId2"].map(txid_to_idx)
    df_edges_mapped = df_edges_mapped.dropna(subset=["src_node_idx", "dst_node_idx"])
    df_edges_mapped["src_node_idx"] = df_edges_mapped["src_node_idx"].astype("int32")
    df_edges_mapped["dst_node_idx"] = df_edges_mapped["dst_node_idx"].astype("int32")

    # 5. Temporal Benchmark Splitting
    print("[5/6] Generating Temporal Benchmark Splits (Weber et al. chronological partition)...")
    # Labeled nodes only (class is 0 or 1)
    df_labeled = df_nodes[df_nodes["class"] != -1].copy()

    # Chronological partition:
    # Train: time steps 1-27
    # Val:   time steps 28-34
    # Test:  time steps 35-49 (Out-of-Time test)
    train_labeled = df_labeled[df_labeled["time_step"] <= 27].reset_index(drop=True)
    val_labeled = df_labeled[(df_labeled["time_step"] >= 28) & (df_labeled["time_step"] <= 34)].reset_index(drop=True)
    test_labeled = df_labeled[df_labeled["time_step"] >= 35].reset_index(drop=True)

    print(f"      Labeled Train (Steps 1-27):  {len(train_labeled):,} nodes (Illicit: {(train_labeled['class']==1).sum():,}, {(train_labeled['class']==1).mean():.2%})")
    print(f"      Labeled Val   (Steps 28-34): {len(val_labeled):,} nodes (Illicit: {(val_labeled['class']==1).sum():,}, {(val_labeled['class']==1).mean():.2%})")
    print(f"      Labeled Test  (Steps 35-49): {len(test_labeled):,} nodes (Illicit: {(test_labeled['class']==1).sum():,}, {(test_labeled['class']==1).mean():.2%})")

    # 6. Save Processed Datasets
    print(f"[6/6] Saving processed datasets to: {output_dir}")

    # Full Node Features (Parquet & Sample CSV)
    df_nodes.to_parquet(os.path.join(output_dir, "elliptic_nodes_full.parquet"), index=False)
    df_nodes.head(50000).to_csv(os.path.join(output_dir, "elliptic_nodes_full_sample_50k.csv"), index=False)

    # Edge list (Parquet & CSV)
    df_edges_mapped.to_parquet(os.path.join(output_dir, "elliptic_edges_mapped.parquet"), index=False)
    df_edges_mapped.to_csv(os.path.join(output_dir, "elliptic_edges_mapped.csv"), index=False)

    # Labeled Benchmark splits (Parquet & CSV)
    train_labeled.to_parquet(os.path.join(output_dir, "elliptic_train_labeled.parquet"), index=False)
    val_labeled.to_parquet(os.path.join(output_dir, "elliptic_val_labeled.parquet"), index=False)
    test_labeled.to_parquet(os.path.join(output_dir, "elliptic_test_labeled.parquet"), index=False)

    train_labeled.to_csv(os.path.join(output_dir, "elliptic_train_labeled.csv"), index=False)
    val_labeled.to_csv(os.path.join(output_dir, "elliptic_val_labeled.csv"), index=False)
    test_labeled.to_csv(os.path.join(output_dir, "elliptic_test_labeled.csv"), index=False)

    # Metadata & Statistics
    metadata = {
        "dataset_name": "Elliptic Bitcoin Transaction Dataset",
        "sources": {
            "classes": classes_path,
            "edges": edges_path,
            "features": features_path
        },
        "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "total_nodes": int(len(df_nodes)),
        "total_edges": int(len(df_edges_mapped)),
        "num_time_steps": int(df_nodes["time_step"].nunique()),
        "time_step_range": [int(df_nodes["time_step"].min()), int(df_nodes["time_step"].max())],
        "class_breakdown": {
            "illicit_count": int((df_nodes["class"] == 1).sum()),
            "licit_count": int((df_nodes["class"] == 0).sum()),
            "unknown_count": int((df_nodes["class"] == -1).sum()),
            "total_labeled": int(len(df_labeled))
        },
        "benchmark_splits": {
            "train_steps_1_to_27": {
                "nodes": int(len(train_labeled)),
                "illicit": int((train_labeled["class"] == 1).sum()),
                "licit": int((train_labeled["class"] == 0).sum()),
                "illicit_pct": float((train_labeled["class"] == 1).mean() * 100)
            },
            "val_steps_28_to_34": {
                "nodes": int(len(val_labeled)),
                "illicit": int((val_labeled["class"] == 1).sum()),
                "licit": int((val_labeled["class"] == 0).sum()),
                "illicit_pct": float((val_labeled["class"] == 1).mean() * 100)
            },
            "test_steps_35_to_49": {
                "nodes": int(len(test_labeled)),
                "illicit": int((test_labeled["class"] == 1).sum()),
                "licit": int((test_labeled["class"] == 0).sum()),
                "illicit_pct": float((test_labeled["class"] == 1).mean() * 100)
            }
        },
        "engineered_graph_features": [
            "graph_in_degree", "graph_out_degree", "graph_total_degree", "graph_degree_ratio", "node_idx"
        ]
    }

    metadata_path = os.path.join(output_dir, "elliptic_preprocessing_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"COMPLETED in {metadata['elapsed_seconds']}s. Metadata saved to {metadata_path}\n")
    return metadata

if __name__ == "__main__":
    preprocess_elliptic()

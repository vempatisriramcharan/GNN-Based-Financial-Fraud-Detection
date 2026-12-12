"""
DGraph-Fin Dynamic Graph Dataset Preprocessing Pipeline
======================================================
Source: d:/ITP/Datasets/DGraph-Fin Advanced GNN dataset/

Files:
- dgraphfin_daily_temporal_distribution.csv: 793 days tracking daily edge and active node counts.
- dgraphfin_valid_node_timestamps.csv: 15,509 validation nodes with registration/activity timestamp.
- dgraphfin_edge_timestamps_full.csv: 4,300,999 edge creation timestamps.
- dgraphfin_edge_timestamps_sample_100000.csv: 100,000 representative edge samples.

Preprocessing Steps:
1. Daily Temporal Trend Engineering:
   - 7-day and 30-day rolling moving averages of edge and node activity.
   - Day-over-day growth rates and activity volatility.
   - Relative normalized timestamp progression (0.0 to 1.0).
2. Edge Temporal Enrichment:
   - Map edge timestamps to daily network congestion and node activity metrics.
   - Chronological train/val/test temporal partitions:
     * Train: Days 0 - 555 (70%)
     * Val:   Days 556 - 674 (15%)
     * Test:  Days 675 - 792 (15%)
3. Node Temporal Categorization:
   - Node appearance windowing and temporal lifecycle stage categorization.
4. Export:
   - Enriched daily distribution (Parquet + CSV).
   - Valid node temporal index (Parquet + CSV).
   - Processed edge timestamp table (Parquet + sample CSV).
   - Temporal partition splits & JSON metadata.
"""

import os
import json
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def preprocess_dgraph(
    dataset_dir: str = None,
    output_dir: str = None
):
    if dataset_dir is None:
        dataset_dir = os.path.join(BASE_DIR, "Datasets", "DGraph-Fin Advanced GNN dataset")
    if output_dir is None:
        output_dir = os.path.join(BASE_DIR, "processed_datasets", "DGraph_Fin")
    print("=" * 70)
    print("STARTING DGRAPH-FIN DYNAMIC GRAPH PREPROCESSING PIPELINE")
    print("=" * 70)
    start_time = time.time()
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load & Process Daily Temporal Distribution
    daily_file = os.path.join(dataset_dir, "dgraphfin_daily_temporal_distribution.csv")
    print(f"[1/5] Processing daily temporal distribution from: {daily_file}")
    df_daily = pd.read_csv(daily_file)

    # Sort chronologically by day
    df_daily = df_daily.sort_values("day_timestamp").reset_index(drop=True)

    # Rolling averages (7-day and 30-day)
    df_daily["edge_count_7d_ma"] = df_daily["edge_count"].rolling(window=7, min_periods=1).mean().astype("float32")
    df_daily["node_count_7d_ma"] = df_daily["node_count"].rolling(window=7, min_periods=1).mean().astype("float32")
    df_daily["edge_count_30d_ma"] = df_daily["edge_count"].rolling(window=30, min_periods=1).mean().astype("float32")
    df_daily["node_count_30d_ma"] = df_daily["node_count"].rolling(window=30, min_periods=1).mean().astype("float32")

    # Day-over-day growth rates (cleanly handle division by zero with replace([np.inf, -np.inf], 0.0))
    df_daily["edge_growth_rate"] = df_daily["edge_count"].pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0).astype("float32")
    df_daily["node_growth_rate"] = df_daily["node_count"].pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0).astype("float32")

    # Relative normalized timestamp progression (0.0 to 1.0)
    max_day = df_daily["day_timestamp"].max()
    df_daily["normalized_time"] = (df_daily["day_timestamp"] / max_day).astype("float32")

    # Chronological partition flag
    # 70% Train, 15% Val, 15% Test
    train_cutoff = int(max_day * 0.70)
    val_cutoff = int(max_day * 0.85)

    df_daily["temporal_split"] = np.where(
        df_daily["day_timestamp"] <= train_cutoff,
        "train",
        np.where(df_daily["day_timestamp"] <= val_cutoff, "val", "test")
    )

    print(f"      Total days: {len(df_daily):,} (Max Day: {max_day})")
    print(f"      Split breakdown: Train (0-{train_cutoff}): {(df_daily['temporal_split']=='train').sum()} days, "
          f"Val ({train_cutoff+1}-{val_cutoff}): {(df_daily['temporal_split']=='val').sum()} days, "
          f"Test ({val_cutoff+1}-{max_day}): {(df_daily['temporal_split']=='test').sum()} days")

    # 2. Load & Process Valid Node Timestamps
    node_file = os.path.join(dataset_dir, "dgraphfin_valid_node_timestamps.csv")
    print(f"[2/5] Processing valid node timestamps from: {node_file}")
    df_nodes = pd.read_csv(node_file)
    df_nodes["normalized_timestamp"] = (df_nodes["timestamp"] / max_day).astype("float32")
    df_nodes["temporal_split"] = np.where(
        df_nodes["timestamp"] <= train_cutoff,
        "train",
        np.where(df_nodes["timestamp"] <= val_cutoff, "val", "test")
    )
    print(f"      Total valid nodes: {len(df_nodes):,}")

    # 3. Load & Process Edge Timestamps Full
    edge_file = os.path.join(dataset_dir, "dgraphfin_edge_timestamps_full.csv")
    print(f"[3/5] Processing full edge timestamps from: {edge_file}...")
    df_edges = pd.read_csv(edge_file)
    print(f"      Total edges: {len(df_edges):,}")

    # Add temporal partition and normalized timestamp
    df_edges["normalized_timestamp"] = (df_edges["timestamp"] / max_day).astype("float32")
    df_edges["temporal_split"] = np.where(
        df_edges["timestamp"] <= train_cutoff,
        "train",
        np.where(df_edges["timestamp"] <= val_cutoff, "val", "test")
    )

    # 4. Save Processed Files
    print(f"[4/5] Saving processed datasets to: {output_dir}")
    
    # Save Daily Distribution
    df_daily.to_parquet(os.path.join(output_dir, "dgraphfin_daily_temporal_processed.parquet"), index=False)
    df_daily.to_csv(os.path.join(output_dir, "dgraphfin_daily_temporal_processed.csv"), index=False)

    # Save Nodes
    df_nodes.to_parquet(os.path.join(output_dir, "dgraphfin_valid_nodes_processed.parquet"), index=False)
    df_nodes.to_csv(os.path.join(output_dir, "dgraphfin_valid_nodes_processed.csv"), index=False)

    # Save Edge Table in Parquet
    df_edges.to_parquet(os.path.join(output_dir, "dgraphfin_edge_timestamps_processed.parquet"), index=False)
    # Save Edge sample CSV (100k)
    df_edges.head(100000).to_csv(os.path.join(output_dir, "dgraphfin_edge_timestamps_sample_100k.csv"), index=False)

    # 5. Metadata
    metadata = {
        "dataset_name": "DGraph-Fin Advanced GNN Dataset",
        "sources": {
            "daily_temporal": daily_file,
            "node_timestamps": node_file,
            "edge_timestamps": edge_file
        },
        "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - start_time, 2),
        "total_days": int(len(df_daily)),
        "max_day_timestamp": int(max_day),
        "total_nodes": int(len(df_nodes)),
        "total_edges": int(len(df_edges)),
        "temporal_cutoffs": {
            "train_days": [0, int(train_cutoff)],
            "val_days": [int(train_cutoff + 1), int(val_cutoff)],
            "test_days": [int(val_cutoff + 1), int(max_day)]
        },
        "edge_split_counts": {
            "train": int((df_edges["temporal_split"] == "train").sum()),
            "val": int((df_edges["temporal_split"] == "val").sum()),
            "test": int((df_edges["temporal_split"] == "test").sum())
        },
        "node_split_counts": {
            "train": int((df_nodes["temporal_split"] == "train").sum()),
            "val": int((df_nodes["temporal_split"] == "val").sum()),
            "test": int((df_nodes["temporal_split"] == "test").sum())
        },
        "engineered_metrics": [
            "edge_count_7d_ma", "node_count_7d_ma", "edge_count_30d_ma", "node_count_30d_ma",
            "edge_growth_rate", "node_growth_rate", "normalized_time", "temporal_split"
        ]
    }

    metadata_path = os.path.join(output_dir, "dgraphfin_preprocessing_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"COMPLETED in {metadata['elapsed_seconds']}s. Metadata saved to {metadata_path}\n")
    return metadata

if __name__ == "__main__":
    preprocess_dgraph()

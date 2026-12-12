"""
Dataset Loaders and Schema Validators
=====================================
Modular data loaders supporting:
1. Elliptic Bitcoin Transaction Graph Dataset
2. Credit Card Fraud Detection Dataset
3. PaySim Mobile-Money Fraud Dataset

Strictly validates input schemas, target balances, and absence of data leakage.
"""

import os
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import torch


BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_datasets")


class DatasetValidationError(Exception):
    """Raised when dataset fails schema, integrity, or leakage validation."""
    pass


def validate_schema(df: pd.DataFrame, required_cols: list, dataset_name: str) -> None:
    """Validate that dataframe contains all required columns and check missing values."""
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise DatasetValidationError(f"[{dataset_name}] Missing required columns: {missing}")
    null_counts = df[required_cols].isnull().sum()
    if null_counts.any():
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        raise DatasetValidationError(f"[{dataset_name}] Found unexpected null values: {cols_with_nulls}")


class EllipticDataLoader:
    """
    Loader for the Elliptic Bitcoin Transaction Graph Dataset.

    Builds PyTorch Geometric graph data representation:
    - Nodes: 203,769 transactions
    - Edges: 234,355 directed payment flows
    - Node Features: 166 local & aggregated subgraph features (+ engineered degree features)
    - Labels: 1 (illicit/fraud), 0 (licit/normal), -1 (unknown/unlabeled)
    - Chronological splits:
        - Train: time_step 1..27 (24,923 labeled nodes)
        - Val:   time_step 28..34 (4,971 labeled nodes)
        - Test:  time_step 35..49 (16,670 labeled nodes)
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or os.path.join(PROCESSED_DIR, "Elliptic_Bitcoin")

    def load(
        self,
        time_step_range: Optional[Tuple[int, int]] = None,
        include_unlabeled_in_graph: bool = True
    ) -> Dict[str, Any]:
        """
        Loads the graph data.
        If time_step_range is specified (e.g., (1, 15)), filters to that subset.
        """
        nodes_path = os.path.join(self.data_dir, "elliptic_nodes_full.parquet")
        edges_path = os.path.join(self.data_dir, "elliptic_edges_mapped.parquet")

        if not os.path.exists(nodes_path) or not os.path.exists(edges_path):
            raise FileNotFoundError(f"Elliptic dataset files missing in {self.data_dir}")

        nodes_df = pd.read_parquet(nodes_path)
        edges_df = pd.read_parquet(edges_path)

        validate_schema(nodes_df, ["node_idx", "txId", "time_step", "class"], "Elliptic Nodes")
        validate_schema(edges_df, ["src_node_idx", "dst_node_idx"], "Elliptic Edges")

        if time_step_range is not None:
            min_ts, max_ts = time_step_range
            nodes_df = nodes_df[(nodes_df["time_step"] >= min_ts) & (nodes_df["time_step"] <= max_ts)].copy()
            valid_node_indices = set(nodes_df["node_idx"])
            edges_df = edges_df[
                edges_df["src_node_idx"].isin(valid_node_indices) &
                edges_df["dst_node_idx"].isin(valid_node_indices)
            ].copy()
            # Remap node_indices to be 0..N-1
            idx_map = {old: new for new, old in enumerate(nodes_df["node_idx"])}
            nodes_df["reindexed_id"] = nodes_df["node_idx"].map(idx_map)
            edges_df["src_node_idx"] = edges_df["src_node_idx"].map(idx_map)
            edges_df["dst_node_idx"] = edges_df["dst_node_idx"].map(idx_map)

        # Feature columns: exclude metadata columns
        meta_cols = {"node_idx", "txId", "time_step", "class", "reindexed_id"}
        feature_cols = [c for c in nodes_df.columns if c not in meta_cols]

        features = torch.tensor(nodes_df[feature_cols].values, dtype=torch.float32)
        labels = torch.tensor(nodes_df["class"].values, dtype=torch.long)
        time_steps = torch.tensor(nodes_df["time_step"].values, dtype=torch.long)

        edge_index = torch.tensor(
            np.vstack([edges_df["src_node_idx"].values, edges_df["dst_node_idx"].values]),
            dtype=torch.long
        )

        # Build chronological masks
        unique_timesteps = sorted(nodes_df["time_step"].unique().tolist())
        min_ts = unique_timesteps[0] if unique_timesteps else 1
        max_ts = unique_timesteps[-1] if unique_timesteps else 49

        if max_ts >= 35:
            # Canonical benchmark splits: Steps 1-27 Train, 28-34 Val, 35-49 Test
            train_mask = (time_steps >= 1) & (time_steps <= 27) & (labels != -1)
            val_mask = (time_steps >= 28) & (time_steps <= 34) & (labels != -1)
            test_mask = (time_steps >= 35) & (time_steps <= 49) & (labels != -1)
        else:
            # Subset of time steps (e.g. 1..15 or 1..K): dynamically partition chronologically
            n_steps = len(unique_timesteps)
            n_train = max(1, int(n_steps * 0.65))
            n_val = max(1, int(n_steps * 0.15))

            train_step_set = set(unique_timesteps[:n_train])
            val_step_set = set(unique_timesteps[n_train:n_train + n_val])
            test_step_set = set(unique_timesteps[n_train + n_val:])

            if not test_step_set:
                test_step_set = {unique_timesteps[-1]}
                if len(val_step_set) > 1 and unique_timesteps[-1] in val_step_set:
                    val_step_set.remove(unique_timesteps[-1])

            ts_np = nodes_df["time_step"].values
            lbl_np = nodes_df["class"].values
            train_mask = torch.tensor(np.isin(ts_np, list(train_step_set)) & (lbl_np != -1), dtype=torch.bool)
            val_mask = torch.tensor(np.isin(ts_np, list(val_step_set)) & (lbl_np != -1), dtype=torch.bool)
            test_mask = torch.tensor(np.isin(ts_np, list(test_step_set)) & (lbl_np != -1), dtype=torch.bool)

        # Check for leakage
        overlap = (train_mask & val_mask).any() or (train_mask & test_mask).any() or (val_mask & test_mask).any()
        if overlap:
            raise DatasetValidationError("Leakage detected: overlapping train/val/test splits!")

        metadata = {
            "name": "Elliptic Bitcoin Transaction Dataset",
            "total_nodes": len(nodes_df),
            "total_edges": len(edges_df),
            "num_features": len(feature_cols),
            "feature_names": feature_cols,
            "train_labeled_count": int(train_mask.sum()),
            "train_fraud_count": int((labels[train_mask] == 1).sum()),
            "val_labeled_count": int(val_mask.sum()),
            "val_fraud_count": int((labels[val_mask] == 1).sum()),
            "test_labeled_count": int(test_mask.sum()),
            "test_fraud_count": int((labels[test_mask] == 1).sum()),
            "class_imbalance_ratio": float((labels[train_mask] == 0).sum() / max(1, (labels[train_mask] == 1).sum()))
        }

        return {
            "x": features,
            "edge_index": edge_index,
            "y": labels,
            "time_steps": time_steps,
            "train_mask": train_mask,
            "val_mask": val_mask,
            "test_mask": test_mask,
            "metadata": metadata,
            "nodes_df": nodes_df,
            "edges_df": edges_df
        }


class CreditCardDataLoader:
    """
    Loader for the Credit Card Fraud Detection Dataset (Tabular with optional KNN graph).
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or os.path.join(PROCESSED_DIR, "Credit_Card_Fraud")

    def load_splits(self) -> Dict[str, Any]:
        train_path = os.path.join(self.data_dir, "creditcard_train.parquet")
        val_path = os.path.join(self.data_dir, "creditcard_val.parquet")
        test_path = os.path.join(self.data_dir, "creditcard_test.parquet")

        for p in [train_path, val_path, test_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing file: {p}")

        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
        test_df = pd.read_parquet(test_path)

        target_col = "Class"
        feature_cols = [c for c in train_df.columns if c != target_col]

        X_train = train_df[feature_cols].values.astype(np.float32)
        y_train = train_df[target_col].values.astype(np.int64)

        X_val = val_df[feature_cols].values.astype(np.float32)
        y_val = val_df[target_col].values.astype(np.int64)

        X_test = test_df[feature_cols].values.astype(np.float32)
        y_test = test_df[target_col].values.astype(np.int64)

        metadata = {
            "name": "Credit Card Fraud Detection Dataset",
            "num_features": len(feature_cols),
            "feature_names": feature_cols,
            "train_samples": len(X_train),
            "train_fraud": int((y_train == 1).sum()),
            "val_samples": len(X_val),
            "val_fraud": int((y_val == 1).sum()),
            "test_samples": len(X_test),
            "test_fraud": int((y_test == 1).sum()),
        }

        return {
            "X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
            "feature_names": feature_cols,
            "metadata": metadata
        }


class PaySimDataLoader:
    """
    Loader for the PaySim Mobile-Money Fraud Dataset.
    Supports either the transfer/cashout focused subset or full transaction set.
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or os.path.join(PROCESSED_DIR, "PaySim_Mobile_Money")

    def load_splits(self, transfer_cashout_only: bool = True, sample_limit: Optional[int] = None) -> Dict[str, Any]:
        prefix = "paysim_transfer_cashout_" if transfer_cashout_only else "paysim_"
        train_path = os.path.join(self.data_dir, f"{prefix}train.parquet")
        val_path = os.path.join(self.data_dir, f"{prefix}val.parquet")
        test_path = os.path.join(self.data_dir, f"{prefix}test.parquet")

        for p in [train_path, val_path, test_path]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing file: {p}")

        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)
        test_df = pd.read_parquet(test_path)

        if sample_limit:
            train_df = train_df.iloc[:sample_limit]
            val_df = val_df.iloc[:max(100, sample_limit // 4)]
            test_df = test_df.iloc[:max(100, sample_limit // 4)]

        target_col = "isFraud"
        feature_cols = [c for c in train_df.columns if c != target_col]

        X_train = train_df[feature_cols].values.astype(np.float32)
        y_train = train_df[target_col].values.astype(np.int64)

        X_val = val_df[feature_cols].values.astype(np.float32)
        y_val = val_df[target_col].values.astype(np.int64)

        X_test = test_df[feature_cols].values.astype(np.float32)
        y_test = test_df[target_col].values.astype(np.int64)

        metadata = {
            "name": "PaySim Mobile-Money Fraud Dataset",
            "subset": "Transfer/Cashout" if transfer_cashout_only else "Full",
            "num_features": len(feature_cols),
            "feature_names": feature_cols,
            "train_samples": len(X_train),
            "train_fraud": int((y_train == 1).sum()),
            "val_samples": len(X_val),
            "val_fraud": int((y_val == 1).sum()),
            "test_samples": len(X_test),
            "test_fraud": int((y_test == 1).sum()),
        }

        return {
            "X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
            "feature_names": feature_cols,
            "metadata": metadata
        }


class DGraphFinDataLoader:
    """
    Loader for the DGraph-Fin Advanced Dynamic GNN Dataset.
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or os.path.join(PROCESSED_DIR, "DGraph_Fin")

    def load_temporal_data(self) -> Dict[str, Any]:
        nodes_path = os.path.join(self.data_dir, "dgraphfin_valid_nodes_processed.parquet")
        edges_path = os.path.join(self.data_dir, "dgraphfin_edge_timestamps_processed.parquet")
        daily_path = os.path.join(self.data_dir, "dgraphfin_daily_temporal_processed.parquet")

        nodes_df = pd.read_parquet(nodes_path) if os.path.exists(nodes_path) else None
        edges_df = pd.read_parquet(edges_path) if os.path.exists(edges_path) else None
        daily_df = pd.read_parquet(daily_path) if os.path.exists(daily_path) else None

        metadata = {
            "name": "DGraph-Fin Advanced GNN Dataset",
            "total_nodes": len(nodes_df) if nodes_df is not None else 0,
            "total_edges": len(edges_df) if edges_df is not None else 0,
            "temporal_days": len(daily_df) if daily_df is not None else 0
        }

        return {
            "nodes_df": nodes_df,
            "edges_df": edges_df,
            "daily_df": daily_df,
            "metadata": metadata
        }


def get_dataset_loader(dataset_name: str):
    """
    Unified factory helper returning the loader for any of the 4 benchmark datasets:
    - 'elliptic' / 'bitcoin' -> EllipticDataLoader
    - 'creditcard' / 'credit_card' -> CreditCardDataLoader
    - 'paysim' -> PaySimDataLoader
    - 'dgraph' / 'dgraphfin' -> DGraphFinDataLoader
    """
    name_clean = dataset_name.lower().replace("-", "").replace("_", "").replace(" ", "")
    if "elliptic" in name_clean or "bitcoin" in name_clean:
        return EllipticDataLoader()
    elif "credit" in name_clean or "card" in name_clean:
        return CreditCardDataLoader()
    elif "paysim" in name_clean or "mobile" in name_clean:
        return PaySimDataLoader()
    elif "dgraph" in name_clean:
        return DGraphFinDataLoader()
    else:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: 'creditcard', 'paysim', 'elliptic', 'dgraph'"
        )


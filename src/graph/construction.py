"""
Stage 3: Graph Construction Engine
==================================
Strictly implements the third stage of the project pipeline:
  Nodes • Edges • Transaction Relationships

Constructs PyG Data graphs from:
1. Explicit transaction flows (Elliptic Bitcoin, DGraph-Fin, PaySim account transfers)
2. Tabular feature similarity graphs (KNN cosine similarity for Credit Card records)
3. Subgraph extraction for ego-network analysis, peeling chains, and visualization.

Guarantees label-safe and leakage-free graph generation.
"""

from typing import Optional, Tuple, Dict, Any, List
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data
from sklearn.neighbors import NearestNeighbors


def build_pyg_graph(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    y: torch.Tensor,
    train_mask: Optional[torch.Tensor] = None,
    val_mask: Optional[torch.Tensor] = None,
    test_mask: Optional[torch.Tensor] = None,
    time_steps: Optional[torch.Tensor] = None,
    edge_attr: Optional[torch.Tensor] = None
) -> Data:
    """
    Constructs a PyTorch Geometric Data object representing entities as Nodes,
    transaction flows as Edges, and associated Transaction Relationships.
    """
    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask
    )
    if time_steps is not None:
        data.time_steps = time_steps
    if edge_attr is not None:
        data.edge_attr = edge_attr
    return data


def build_knn_similarity_graph(
    features: np.ndarray,
    k: int = 5,
    metric: str = "cosine"
) -> torch.Tensor:
    """
    Builds a k-nearest-neighbors similarity graph for tabular features.
    Strictly label-agnostic (uses feature distances only).

    Returns:
        edge_index: torch.Tensor of shape (2, num_edges)
    """
    nbrs = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm="auto", n_jobs=-1)
    nbrs.fit(features)
    distances, indices = nbrs.kneighbors(features)

    # Exclude self-loops (column 0)
    src_nodes = []
    dst_nodes = []
    n_samples = features.shape[0]

    for i in range(n_samples):
        for j in range(1, k + 1):
            src_nodes.append(i)
            dst_nodes.append(indices[i, j])

    # Convert to symmetric bidirectional edges
    src_tensor = torch.tensor(src_nodes, dtype=torch.long)
    dst_tensor = torch.tensor(dst_nodes, dtype=torch.long)
    edge_index = torch.stack([
        torch.cat([src_tensor, dst_tensor]),
        torch.cat([dst_tensor, src_tensor])
    ], dim=0)

    # Remove duplicates
    edge_index = torch.unique(edge_index, dim=1)
    return edge_index


def build_transaction_flow_graph(
    edges_df: pd.DataFrame,
    src_col: str = "src_node_idx",
    dst_col: str = "dst_node_idx",
    amount_col: Optional[str] = None,
    time_col: Optional[str] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, Any]]:
    """
    Constructs a directed transaction relationship graph from pairwise edge records.
    Computes topological properties:
    - Directed edge index [2, E]
    - Optional edge attributes (amounts, time steps)
    - Node degree statistics & network density
    """
    src = edges_df[src_col].values
    dst = edges_df[dst_col].values

    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)

    edge_attr = None
    if amount_col and amount_col in edges_df.columns:
        attrs = [edges_df[amount_col].values.astype(np.float32)]
        if time_col and time_col in edges_df.columns:
            attrs.append(edges_df[time_col].values.astype(np.float32))
        edge_attr = torch.tensor(np.column_stack(attrs), dtype=torch.float32)

    unique_nodes = np.unique(np.concatenate([src, dst]))
    stats = {
        "num_nodes": len(unique_nodes),
        "num_edges": edge_index.size(1),
        "min_node_id": int(unique_nodes.min()) if len(unique_nodes) > 0 else 0,
        "max_node_id": int(unique_nodes.max()) if len(unique_nodes) > 0 else 0,
        "is_directed": True
    }

    return edge_index, edge_attr, stats


def build_paysim_bipartite_graph(
    df: pd.DataFrame,
    src_col: str = "nameOrig",
    dst_col: str = "nameDest",
    amount_col: str = "amount",
    label_col: str = "isFraud",
    max_edges: int = 100000
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Builds an originator-to-destination transaction relationship graph for mobile money logs.
    Maps unique account strings to contiguous node indices.
    """
    subset = df.iloc[:max_edges] if len(df) > max_edges else df

    all_accounts = pd.concat([subset[src_col], subset[dst_col]]).unique()
    account_to_idx = {acc: i for i, acc in enumerate(all_accounts)}

    src_idx = subset[src_col].map(account_to_idx).values
    dst_idx = subset[dst_col].map(account_to_idx).values

    edge_index = torch.tensor(np.vstack([src_idx, dst_idx]), dtype=torch.long)
    edge_amounts = torch.tensor(subset[amount_col].values, dtype=torch.float32).unsqueeze(1)

    # Node labels: mark account as fraudulent if involved in any fraud transaction
    num_nodes = len(all_accounts)
    node_labels = np.zeros(num_nodes, dtype=np.int64)

    fraud_src = subset[subset[label_col] == 1][src_col].map(account_to_idx).dropna().astype(int).values
    fraud_dst = subset[subset[label_col] == 1][dst_col].map(account_to_idx).dropna().astype(int).values
    node_labels[fraud_src] = 1
    node_labels[fraud_dst] = 1

    stats = {
        "num_nodes": num_nodes,
        "num_edges": edge_index.size(1),
        "num_fraud_nodes": int((node_labels == 1).sum()),
        "max_edges_sampled": max_edges
    }

    return edge_index, edge_amounts, torch.tensor(node_labels, dtype=torch.long), stats


def extract_ego_subgraph(
    node_idx: int,
    edge_index: torch.Tensor,
    num_hops: int = 2,
    max_nodes: int = 40
) -> Tuple[torch.Tensor, torch.Tensor, list]:
    """
    Extracts k-hop neighborhood ego-subgraph for a target node for visualization and forensics.
    Reveals transaction relationships, peeling chains, and money laundering paths.
    """
    visited = {node_idx}
    current_level = {node_idx}

    src_list = edge_index[0].tolist()
    dst_list = edge_index[1].tolist()

    # Build adjacency list
    adj = {}
    for u, v in zip(src_list, dst_list):
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    for _ in range(num_hops):
        next_level = set()
        for u in current_level:
            for v in adj.get(u, []):
                if v not in visited and len(visited) < max_nodes:
                    visited.add(v)
                    next_level.add(v)
        current_level = next_level
        if len(visited) >= max_nodes:
            break

    subgraph_nodes = sorted(list(visited))
    node_map = {old: new for new, old in enumerate(subgraph_nodes)}

    sub_edges_src = []
    sub_edges_dst = []
    for u, v in zip(src_list, dst_list):
        if u in node_map and v in node_map:
            sub_edges_src.append(node_map[u])
            sub_edges_dst.append(node_map[v])

    sub_edge_index = torch.tensor([sub_edges_src, sub_edges_dst], dtype=torch.long)
    return torch.tensor(subgraph_nodes, dtype=torch.long), sub_edge_index, subgraph_nodes

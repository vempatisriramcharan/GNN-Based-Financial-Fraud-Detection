"""
Graph Integrity and Leakage Validation
======================================
Validates graph connectivity, node index boundaries, edge indexing,
and ensures split orthogonality (zero data leakage).
"""

from typing import Dict, Any
import torch
from torch_geometric.data import Data


class GraphValidationError(Exception):
    pass


def validate_graph(data: Data) -> Dict[str, Any]:
    """
    Performs comprehensive integrity checks on a PyG Data graph object.
    """
    num_nodes = data.x.size(0)
    num_edges = data.edge_index.size(1)

    # 1. Edge Index bounds check
    if data.edge_index.numel() > 0:
        max_idx = data.edge_index.max().item()
        min_idx = data.edge_index.min().item()
        if min_idx < 0 or max_idx >= num_nodes:
            raise GraphValidationError(
                f"Edge index out of bounds! Nodes: {num_nodes}, min index: {min_idx}, max index: {max_idx}"
            )

    # 2. Split mask orthogonality (no leakage between train/val/test)
    if hasattr(data, "train_mask") and hasattr(data, "val_mask") and data.train_mask is not None and data.val_mask is not None:
        train_val_overlap = (data.train_mask & data.val_mask).any().item()
        if train_val_overlap:
            raise GraphValidationError("CRITICAL: Overlap detected between train_mask and val_mask!")

    if hasattr(data, "train_mask") and hasattr(data, "test_mask") and data.train_mask is not None and data.test_mask is not None:
        train_test_overlap = (data.train_mask & data.test_mask).any().item()
        if train_test_overlap:
            raise GraphValidationError("CRITICAL: Overlap detected between train_mask and test_mask!")

    if hasattr(data, "val_mask") and hasattr(data, "test_mask") and data.val_mask is not None and data.test_mask is not None:
        val_test_overlap = (data.val_mask & data.test_mask).any().item()
        if val_test_overlap:
            raise GraphValidationError("CRITICAL: Overlap detected between val_mask and test_mask!")

    # 3. Label validity
    if hasattr(data, "y") and data.y is not None:
        if data.y.size(0) != num_nodes:
            raise GraphValidationError(f"Label length ({data.y.size(0)}) != node count ({num_nodes})")

    # 4. Self-loop and isolated node counts
    src, dst = data.edge_index[0], data.edge_index[1]
    self_loops = (src == dst).sum().item()
    connected_nodes = torch.unique(torch.cat([src, dst])).size(0)
    isolated_nodes = num_nodes - connected_nodes

    return {
        "status": "VALID",
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "self_loops": self_loops,
        "isolated_nodes": isolated_nodes,
        "leakage_free": True
    }

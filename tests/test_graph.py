"""
Unit Tests for Graph Construction and Validation
"""
import unittest
import torch
from src.graph.construction import build_pyg_graph, build_knn_similarity_graph, extract_ego_subgraph
from src.graph.validation import validate_graph, GraphValidationError


class TestGraph(unittest.TestCase):
    def test_build_and_validate_graph(self):
        x = torch.randn(20, 8)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
        y = torch.tensor([0, 1] * 10, dtype=torch.long)
        train_mask = torch.tensor([True] * 10 + [False] * 10)
        val_mask = torch.tensor([False] * 10 + [True] * 5 + [False] * 5)
        test_mask = torch.tensor([False] * 15 + [True] * 5)

        data = build_pyg_graph(x, edge_index, y, train_mask, val_mask, test_mask)
        res = validate_graph(data)
        self.assertEqual(res["status"], "VALID")
        self.assertTrue(res["leakage_free"])

    def test_detect_leakage(self):
        x = torch.randn(10, 4)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        y = torch.zeros(10, dtype=torch.long)
        # Overlapping train and val mask
        train_mask = torch.tensor([True, True] + [False] * 8)
        val_mask = torch.tensor([False, True] + [False] * 8)

        data = build_pyg_graph(x, edge_index, y, train_mask, val_mask)
        with self.assertRaises(GraphValidationError):
            validate_graph(data)

    def test_ego_subgraph_extraction(self):
        edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)
        sub_nodes, sub_edges, raw_nodes = extract_ego_subgraph(0, edge_index, num_hops=1, max_nodes=10)
        self.assertIn(0, raw_nodes)
        self.assertIn(1, raw_nodes)
        self.assertIn(4, raw_nodes)


if __name__ == "__main__":
    unittest.main()

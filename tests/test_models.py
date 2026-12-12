"""
Unit Tests for GNN Architectures
"""
import unittest
import torch
from src.models.graphsage import GraphSAGE
from src.models.gcn import GCN
from src.models.gat import GAT
from src.models.contrastive import ContrastiveProjectionHead, InfoNCELoss


class TestModels(unittest.TestCase):
    def test_graphsage_forward(self):
        num_nodes = 20
        in_channels = 16
        hidden_channels = 32

        x = torch.randn(num_nodes, in_channels)
        src = torch.arange(num_nodes)
        dst = (src + 1) % num_nodes
        edge_index = torch.stack([src, dst], dim=0)

        model = GraphSAGE(in_channels=in_channels, hidden_channels=hidden_channels)
        logits, embeddings = model(x, edge_index, return_embeddings=True)

        self.assertEqual(logits.shape, (num_nodes,))
        self.assertEqual(embeddings.shape, (num_nodes, hidden_channels))

    def test_gcn_forward(self):
        num_nodes = 15
        in_channels = 10
        x = torch.randn(num_nodes, in_channels)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)

        model = GCN(in_channels=in_channels, hidden_channels=16)
        logits, _ = model(x, edge_index)
        self.assertEqual(logits.shape, (num_nodes,))

    def test_gat_forward(self):
        num_nodes = 15
        in_channels = 10
        x = torch.randn(num_nodes, in_channels)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)

        model = GAT(in_channels=in_channels, hidden_channels=16, heads=2)
        logits, _ = model(x, edge_index)
        self.assertEqual(logits.shape, (num_nodes,))

    def test_contrastive_loss(self):
        head = ContrastiveProjectionHead(in_dim=32, proj_dim=16)
        loss_fn = InfoNCELoss(temperature=0.2)

        emb = torch.randn(10, 32)
        z1 = head(emb)
        z2 = head(emb + torch.randn_like(emb) * 0.05)

        loss = loss_fn(z1, z2)
        self.assertGreater(loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()

"""Severity-only model composed from the molecular encoders."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ddi_platform.molecular.batching import MolecularGraphBatch
from ddi_platform.molecular.gnn import MolecularGNNEncoder
from ddi_platform.molecular.pair_encoder import SymmetricDrugPairEncoder


class DDISeverityModel(nn.Module):
    """Shared molecular GNN, symmetric pair fusion, and three-class head.

    Only Major, Moderate, and Minor are represented. Contraindication has no
    training examples and is therefore not learnable or emitted by this model.
    """

    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        if num_classes != 3:
            raise ValueError("This initial severity model supports the three observed classes")
        self.shared_gnn = MolecularGNNEncoder()
        self.pair_encoder = SymmetricDrugPairEncoder()
        self.severity_head = nn.Linear(64, num_classes)

    def forward(
        self,
        graph_a: MolecularGraphBatch,
        graph_b: MolecularGraphBatch,
    ) -> Tensor:
        """Return severity logits of shape ``[batch_size, 3]``."""
        if graph_a.num_graphs != graph_b.num_graphs:
            raise ValueError("Drug A and B graph batches must have the same size")
        embedding_a = self.shared_gnn.forward_batch(graph_a)
        embedding_b = self.shared_gnn.forward_batch(graph_b)
        pair_embedding = self.pair_encoder(embedding_a, embedding_b)
        return self.severity_head(pair_embedding)


__all__ = ("DDISeverityModel",)

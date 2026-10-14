"""Shared multimodal drug encoding and symmetric pair representation."""

from __future__ import annotations

from typing import Union

import torch
from torch import Tensor, nn

from ddi_platform.molecular.batching import MolecularGraphBatch
from ddi_platform.molecular.graph import MolecularGraph
from ddi_platform.molecular.gnn import MolecularGNNEncoder
from ddi_platform.molecular.pair_encoder import SymmetricDrugPairEncoder
from ddi_platform.pharmacology.text_encoder import PharmacologyEncoder


GraphInput = Union[MolecularGraph, MolecularGraphBatch]


class MultimodalDrugPairEncoder(nn.Module):
    """Encode each drug with shared structure/text encoders, then fuse symmetrically.

    Each per-drug representation concatenates the existing 64-dimensional
    molecular embedding with the 128-dimensional pharmacology embedding, then
    projects to a shared 128-dimensional space. The existing symmetric pair
    encoder returns a 64-dimensional representation for downstream task heads.
    This module does not select or move devices; place model and inputs on the
    caller-selected device.
    """

    molecular_embedding_dim = 64
    pharmacology_embedding_dim = 128
    shared_drug_dim = 128
    pair_embedding_dim = 64

    def __init__(self, pharmacology_input_dim: int = 115) -> None:
        super().__init__()
        if pharmacology_input_dim <= 0:
            raise ValueError("pharmacology_input_dim must be positive")
        self.molecular_encoder = MolecularGNNEncoder(
            embedding_dim=self.molecular_embedding_dim,
            dropout=0.0,
        )
        self.pharmacology_encoder = PharmacologyEncoder(
            input_dim=pharmacology_input_dim,
            embedding_dim=self.pharmacology_embedding_dim,
            dropout=0.0,
        )
        self.drug_projection = nn.Sequential(
            nn.Linear(
                self.molecular_embedding_dim + self.pharmacology_embedding_dim,
                self.shared_drug_dim,
            ),
            nn.GELU(),
            nn.LayerNorm(self.shared_drug_dim),
        )
        self.pair_encoder = SymmetricDrugPairEncoder(
            drug_embedding_dim=self.shared_drug_dim,
            output_dim=self.pair_embedding_dim,
        )
        self.pharmacology_input_dim = pharmacology_input_dim
        self.output_dim = self.pair_embedding_dim

    @staticmethod
    def _graph_batch_size(graph: GraphInput) -> int | None:
        if isinstance(graph, MolecularGraphBatch):
            if graph.num_graphs <= 0:
                raise ValueError("Molecular graph batches must contain at least one graph")
            return graph.num_graphs
        if isinstance(graph, MolecularGraph):
            return None
        raise TypeError("Each drug graph must be a MolecularGraph or MolecularGraphBatch")

    def _molecular_embedding(self, graph: GraphInput) -> Tensor:
        if isinstance(graph, MolecularGraphBatch):
            return self.molecular_encoder.forward_batch(graph)
        return self.molecular_encoder(graph)

    def _encode_drug(self, graph: GraphInput, pharmacology: Tensor) -> Tensor:
        molecular = self._molecular_embedding(graph)
        pharmacological = self.pharmacology_encoder(pharmacology)
        if molecular.shape[:-1] != pharmacological.shape[:-1]:
            raise ValueError(
                "Molecular and pharmacology inputs must describe the same number of drugs"
            )
        if molecular.device != pharmacological.device:
            raise ValueError("Molecular and pharmacology inputs must be on the same device")
        if molecular.dtype != pharmacological.dtype:
            # AMP may leave one branch in FP32 while autocasting the other to
            # FP16/BF16. Reconcile at the modality boundary; downstream linear
            # layers remain under the active autocast context.
            molecular = molecular.to(dtype=torch.float32)
            pharmacological = pharmacological.to(dtype=torch.float32)
        return self.drug_projection(torch.cat((molecular, pharmacological), dim=-1))

    def forward(
        self,
        graph_a: GraphInput,
        pharmacology_a: Tensor,
        graph_b: GraphInput,
        pharmacology_b: Tensor,
    ) -> Tensor:
        """Return a ``[64]`` or ``[batch, 64]`` symmetric pair representation."""
        batch_a = self._graph_batch_size(graph_a)
        batch_b = self._graph_batch_size(graph_b)
        if (batch_a is None) != (batch_b is None):
            raise ValueError("Drug A and B must both be single graphs or both be graph batches")
        if batch_a is not None and batch_a != batch_b:
            raise ValueError("Drug A and B graph batches must have the same number of graphs")

        drug_a = self._encode_drug(graph_a, pharmacology_a)
        drug_b = self._encode_drug(graph_b, pharmacology_b)
        return self.pair_encoder(drug_a, drug_b)


__all__ = ("MultimodalDrugPairEncoder",)

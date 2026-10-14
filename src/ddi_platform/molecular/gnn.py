"""Compact bond-aware molecular graph encoder implemented with plain PyTorch.

The encoder consumes the ``MolecularGraph`` tensor representation produced by
``molecular.graph`` (categorical atom and bond features plus directed
``edge_index``). It returns one fixed-size, 64-dimensional drug embedding.
Two edge-index message-passing layers keep memory proportional to atoms and
bonds, which makes this intentionally small encoder practical on a 6 GB GPU.
Disconnected components are retained and pooled together over all atoms.
Device placement is the caller's responsibility.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ddi_platform.molecular.batching import MolecularGraphBatch
from ddi_platform.molecular.graph import MolecularGraph


class AtomFeatureProjection(nn.Module):
    """Embed the seven categorical atom features defined by ``graph.py``."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        # Atomic numbers 0..118; uncommon/out-of-range values map to row 0.
        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(120, hidden_dim),  # atomic number
                nn.Embedding(17, hidden_dim),  # degree 0..15
                nn.Embedding(18, hidden_dim),  # formal charge -8..8, shifted
                nn.Embedding(32, hidden_dim),  # hybridization category
                nn.Embedding(2, hidden_dim),  # aromatic
                nn.Embedding(2, hidden_dim),  # ring membership
                nn.Embedding(10, hidden_dim),  # attached H 0..8
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != 7:
            raise ValueError(f"Expected atom features with shape [N, 7], got {tuple(x.shape)}")
        if x.shape[0] == 0:
            raise ValueError("A molecular graph must contain at least one atom")

        # Out-of-range categories use a reserved/unknown row where available.
        atom_ids = (
            torch.where((x[:, 0] >= 0) & (x[:, 0] <= 118), x[:, 0], 0).long(),
            torch.where((x[:, 1] >= 0) & (x[:, 1] <= 15), x[:, 1], 16).long(),
            torch.where((x[:, 2] >= -8) & (x[:, 2] <= 8), x[:, 2] + 8, 17).long(),
            torch.where((x[:, 3] >= 0) & (x[:, 3] < 32), x[:, 3], 0).long(),
            (x[:, 4] != 0).long(),
            (x[:, 5] != 0).long(),
            torch.where((x[:, 6] >= 0) & (x[:, 6] <= 8), x[:, 6], 9).long(),
        )
        embedded = sum(table(ids) for table, ids in zip(self.embeddings, atom_ids))
        return F.silu(self.norm(embedded))


class BondFeatureEncoder(nn.Module):
    """Turn four categorical bond features into a shared edge embedding."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.bond_type = nn.Embedding(33, hidden_dim)
        self.conjugated = nn.Embedding(2, hidden_dim)
        self.in_ring = nn.Embedding(2, hidden_dim)
        self.stereochemistry = nn.Embedding(17, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, edge_attr: Tensor) -> Tensor:
        if edge_attr.ndim != 2 or edge_attr.shape[1] != 4:
            raise ValueError(
                f"Expected bond features with shape [E, 4], got {tuple(edge_attr.shape)}"
            )
        if edge_attr.shape[0] == 0:
            return torch.empty(
                (0, self.norm.normalized_shape[0]),
                device=edge_attr.device,
                dtype=self.bond_type.weight.dtype,
            )

        bond_type = torch.where(
            (edge_attr[:, 0] >= 0) & (edge_attr[:, 0] < 32), edge_attr[:, 0], 0
        ).long()
        conjugated = (edge_attr[:, 1] != 0).long()
        in_ring = (edge_attr[:, 2] != 0).long()
        stereo = torch.where(
            (edge_attr[:, 3] >= 0) & (edge_attr[:, 3] < 16), edge_attr[:, 3], 0
        ).long()
        result = (
            self.bond_type(bond_type)
            + self.conjugated(conjugated)
            + self.in_ring(in_ring)
            + self.stereochemistry(stereo)
        )
        return F.silu(self.norm(result))


class BondAwareMessagePassing(nn.Module):
    """One directed-edge message aggregation and residual node update."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, nodes: Tensor, edge_index: Tensor, edge_features: Tensor) -> Tensor:
        if edge_index.shape[1] == 0:
            aggregate = torch.zeros_like(nodes)
        else:
            source, destination = edge_index[0], edge_index[1]
            messages = self.message(torch.cat((nodes[source], edge_features), dim=-1))

            # index_add_ is a permutation-invariant sum; divide by in-degree for
            # stable scale across atoms with different numbers of neighbors.
            # Autocast may produce half-precision messages while node storage is
            # float32, so accumulate in the node-state dtype.
            messages = messages.to(dtype=nodes.dtype)
            aggregate = torch.zeros_like(nodes)
            aggregate.index_add_(0, destination, messages)
            degree = nodes.new_zeros((nodes.shape[0], 1))
            degree.index_add_(0, destination, nodes.new_ones((destination.shape[0], 1)))
            aggregate = aggregate / degree.clamp_min_(1.0)

        update = self.update(torch.cat((nodes, aggregate), dim=-1))
        return self.norm(nodes + self.dropout(F.silu(update)))


class MolecularGNNEncoder(nn.Module):
    """Encode one molecular graph into a compact, permutation-invariant vector.

    Input is one ``MolecularGraph`` from :mod:`ddi_platform.molecular.graph`.
    All atoms and directed bonds are retained, including disconnected
    components. The result is a 64-dimensional graph embedding by default.
    The two message-passing layers and edge-index aggregation avoid dense
    adjacency matrices and keep the baseline small for laptop GPUs.

    This module never moves tensors or parameters between devices; callers
    should place the model and graph tensors on the selected device.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        embedding_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or embedding_dim <= 0:
            raise ValueError("hidden_dim and embedding_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.atom_projection = AtomFeatureProjection(hidden_dim)
        self.bond_encoder = BondFeatureEncoder(hidden_dim)
        self.message_passing_layers = nn.ModuleList(
            [BondAwareMessagePassing(hidden_dim, dropout) for _ in range(2)]
        )
        self.graph_projection = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, embedding_dim),
            nn.SiLU(),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, graph: MolecularGraph) -> Tensor:
        """Return a single ``[embedding_dim]`` embedding for ``graph``."""
        x = graph.x
        edge_index = graph.edge_index
        edge_attr = graph.edge_attr
        if x.device != edge_index.device or x.device != edge_attr.device:
            raise ValueError("x, edge_index, and edge_attr must be on the same device")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"Expected edge_index with shape [2, E], got {tuple(edge_index.shape)}")
        if edge_index.shape[1] != edge_attr.shape[0]:
            raise ValueError("edge_index and edge_attr must describe the same number of edges")

        nodes = self.atom_projection(x)
        edge_features = self.bond_encoder(edge_attr)
        for layer in self.message_passing_layers:
            nodes = layer(nodes, edge_index, edge_features)

        # Mean across every atom, including atoms in separate components.
        graph_state = nodes.mean(dim=0)
        return self.graph_projection(graph_state)

    def forward_batch(self, graph_batch: MolecularGraphBatch) -> Tensor:
        """Return one embedding per graph in a sparse concatenated batch.

        This additive batched path leaves the original single-graph ``forward``
        contract unchanged. ``graph_ids`` determines independent global mean
        pooling after the same two message-passing layers.
        """
        x = graph_batch.x
        edge_index = graph_batch.edge_index
        edge_attr = graph_batch.edge_attr
        graph_ids = graph_batch.graph_ids
        if x.device != edge_index.device or x.device != edge_attr.device:
            raise ValueError("x, edge_index, and edge_attr must be on the same device")
        if graph_ids.device != x.device:
            raise ValueError("graph_ids must be on the same device as graph tensors")
        if graph_ids.ndim != 1 or graph_ids.shape[0] != x.shape[0]:
            raise ValueError("graph_ids must contain one ID per atom")
        if graph_batch.num_graphs <= 0:
            raise ValueError("A graph batch must contain at least one graph")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"Expected edge_index with shape [2, E], got {tuple(edge_index.shape)}")
        if edge_index.shape[1] != edge_attr.shape[0]:
            raise ValueError("edge_index and edge_attr must describe the same number of edges")

        nodes = self.atom_projection(x)
        edge_features = self.bond_encoder(edge_attr)
        for layer in self.message_passing_layers:
            nodes = layer(nodes, edge_index, edge_features)

        pooled = nodes.new_zeros((graph_batch.num_graphs, self.hidden_dim))
        pooled.index_add_(0, graph_ids, nodes)
        atom_counts = nodes.new_zeros((graph_batch.num_graphs, 1))
        atom_counts.index_add_(0, graph_ids, nodes.new_ones((nodes.shape[0], 1)))
        pooled = pooled / atom_counts.clamp_min_(1.0)
        return self.graph_projection(pooled)


__all__ = ("MolecularGNNEncoder",)

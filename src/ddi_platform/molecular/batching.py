"""Sparse batching helpers for variable-sized molecular graphs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import torch
from torch import Tensor

from ddi_platform.molecular.graph import MolecularGraph


@dataclass(frozen=True)
class MolecularGraphBatch:
    """Concatenated molecular tensors with atom-to-graph membership IDs."""

    x: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    component_id: Tensor
    graph_ids: Tensor
    num_graphs: int

    def to(self, device: torch.device) -> "MolecularGraphBatch":
        """Return a copy on ``device``; the caller selects the device."""
        return replace(
            self,
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            edge_attr=self.edge_attr.to(device),
            component_id=self.component_id.to(device),
            graph_ids=self.graph_ids.to(device),
        )


def batch_graphs(graphs: Sequence[MolecularGraph]) -> MolecularGraphBatch:
    """Combine graphs without dense adjacency, offsetting every edge index.

    Molecular components remain intact within their source graph. ``graph_ids``
    identifies each atom's molecule, while ``component_id`` is globally offset
    so disconnected components remain distinguishable across the batch.
    Zero-edge graphs retain the required ``[2, 0]`` / ``[0, 4]`` dimensions.
    """
    if not graphs:
        raise ValueError("Cannot batch an empty graph sequence")

    xs: list[Tensor] = []
    edge_indices: list[Tensor] = []
    edge_attrs: list[Tensor] = []
    component_ids: list[Tensor] = []
    graph_ids: list[Tensor] = []
    atom_offset = 0
    component_offset = 0

    for graph_id, graph in enumerate(graphs):
        atom_count = int(graph.x.shape[0])
        if atom_count <= 0:
            raise ValueError("Molecular graphs must contain at least one atom")
        if graph.edge_index.shape != (2, graph.edge_attr.shape[0]):
            raise ValueError("Graph edge_index and edge_attr dimensions do not match")
        if graph.edge_attr.ndim != 2 or graph.edge_attr.shape[1] != 4:
            raise ValueError("Expected edge_attr with shape [E, 4]")
        xs.append(graph.x)
        edge_indices.append(graph.edge_index + atom_offset)
        edge_attrs.append(graph.edge_attr)
        component_ids.append(graph.component_id + component_offset)
        graph_ids.append(torch.full((atom_count,), graph_id, dtype=torch.long))
        atom_offset += atom_count
        component_offset += int(graph.num_components)

    return MolecularGraphBatch(
        x=torch.cat(xs, dim=0),
        edge_index=torch.cat(edge_indices, dim=1),
        edge_attr=torch.cat(edge_attrs, dim=0),
        component_id=torch.cat(component_ids, dim=0),
        graph_ids=torch.cat(graph_ids, dim=0),
        num_graphs=len(graphs),
    )


__all__ = ("MolecularGraphBatch", "batch_graphs")

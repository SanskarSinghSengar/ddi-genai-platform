"""Order-invariant fusion of two molecular drug embeddings."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class SymmetricDrugPairEncoder(nn.Module):
    """Combine two drug vectors into one symmetric DDI pair representation.

    For each pair, the encoder concatenates the elementwise sum, absolute
    difference, and elementwise product of the two embeddings. These features
    are invariant to swapping the drugs, then a small MLP projects them to the
    pair representation. The caller controls CPU/CUDA placement.
    """

    def __init__(
        self,
        drug_embedding_dim: int = 64,
        hidden_dim: int = 128,
        output_dim: int = 64,
    ) -> None:
        super().__init__()
        if drug_embedding_dim <= 0 or hidden_dim <= 0 or output_dim <= 0:
            raise ValueError("All embedding dimensions must be positive")

        self.drug_embedding_dim = drug_embedding_dim
        self.output_dim = output_dim
        self.projection = nn.Sequential(
            nn.Linear(drug_embedding_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, drug_a: Tensor, drug_b: Tensor) -> Tensor:
        """Encode one pair ``[D], [D]`` or a batch ``[B,D], [B,D]``."""
        if drug_a.ndim not in (1, 2) or drug_b.ndim not in (1, 2):
            raise ValueError("Drug embeddings must have shape [D] or [batch, D]")
        if drug_a.shape != drug_b.shape:
            raise ValueError(
                f"Drug embedding shapes must match, got {tuple(drug_a.shape)} and "
                f"{tuple(drug_b.shape)}"
            )
        if drug_a.shape[-1] != self.drug_embedding_dim:
            raise ValueError(
                f"Expected final embedding dimension {self.drug_embedding_dim}, "
                f"got {drug_a.shape[-1]}"
            )
        if not drug_a.is_floating_point() or not drug_b.is_floating_point():
            raise TypeError("Drug embeddings must use a floating-point dtype")
        if drug_a.device != drug_b.device:
            raise ValueError("Drug embeddings must be on the same device")
        if drug_a.dtype != drug_b.dtype:
            raise ValueError("Drug embeddings must have the same dtype")

        symmetric_features = torch.cat(
            (
                drug_a + drug_b,
                torch.abs(drug_a - drug_b),
                drug_a * drug_b,
            ),
            dim=-1,
        )
        return self.projection(symmetric_features)


__all__ = ("SymmetricDrugPairEncoder",)

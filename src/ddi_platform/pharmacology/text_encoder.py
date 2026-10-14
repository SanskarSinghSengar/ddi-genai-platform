"""Trainable projection for preprocessed per-drug pharmacology features."""

from __future__ import annotations

import html
import math
import re
from typing import Any

import torch
from torch import Tensor, nn


_HTML_TAG = re.compile(r"<[^>]*>")
_WHITESPACE = re.compile(r"\s+")
_CYP_SEPARATOR = re.compile(r"[,;]+")
_MISSING_TEXT = {"", "na", "n/a", "nan", "none", "null", "<na>"}


def clean_text(value: Any) -> str | None:
    """Return normalized text, or ``None`` for an explicitly missing value."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    text = html.unescape(str(value))
    text = _WHITESPACE.sub(" ", _HTML_TAG.sub(" ", text)).strip()
    if text.casefold() in _MISSING_TEXT:
        return None
    return text


def parse_cyp450(value: Any) -> tuple[str, ...]:
    """Parse comma/semicolon-separated CYP names into deterministic tokens."""
    text = clean_text(value)
    if text is None:
        return ()
    return tuple(sorted({token.strip().casefold() for token in _CYP_SEPARATOR.split(text) if token.strip()}))


class PharmacologyEncoder(nn.Module):
    """Project fixed-width CPU-preprocessed features to a trainable embedding.

    Device placement is controlled by the caller with ``.to(device)``. The
    input feature order is Indication, Warning, CYP450, then their three
    missingness indicators.
    """

    def __init__(
        self,
        input_dim: int = 115,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or embedding_dim <= 0 or hidden_dim <= 0:
            raise ValueError("Encoder dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, features: Tensor) -> Tensor:
        """Return an embedding for ``[features]`` or ``[batch, features]``."""
        if features.ndim not in (1, 2):
            raise ValueError("Pharmacology features must have shape [D] or [batch, D]")
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} pharmacology features, got {features.shape[-1]}"
            )
        if not features.is_floating_point():
            raise TypeError("Pharmacology features must use a floating-point dtype")
        if not torch.isfinite(features).all().item():
            raise ValueError("Pharmacology features must be finite")
        return self.projection(features)


__all__ = ("PharmacologyEncoder", "clean_text", "parse_cyp450")

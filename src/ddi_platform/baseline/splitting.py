"""Deterministic leakage-safe folds grouped by unordered raw-SMILES pairs."""

from __future__ import annotations

import hashlib
import json

import numpy as np


PAIR_FOLD_ALGORITHM = "ddi-pair-fold-v1"


def canonical_pair_key(smiles_a: str, smiles_b: str) -> tuple[str, str]:
    """Return exact, trimmed SMILES identifiers in lexicographic order."""
    left, right = smiles_a.strip(), smiles_b.strip()
    if not left or not right:
        raise ValueError("Both SMILES identifiers must be non-empty")
    return tuple(sorted((left, right)))  # type: ignore[return-value]


def pair_fold(pair: tuple[str, str], *, seed: int = 42, n_splits: int = 5) -> int:
    """Assign one unordered pair using the approved SHA-256 byte protocol."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    payload = json.dumps([seed, pair[0], pair[1]], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(
        (PAIR_FOLD_ALGORITHM + "\0").encode("utf-8") + payload.encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") % n_splits


def assign_pair_folds(
    smiles_a: list[str] | np.ndarray,
    smiles_b: list[str] | np.ndarray,
    *,
    seed: int = 42,
    n_splits: int = 5,
) -> np.ndarray:
    """Return a target-blind fold per row; reversed/repeated pairs stay together."""
    if len(smiles_a) != len(smiles_b):
        raise ValueError("SMILES_A and SMILES_B arrays must have equal length")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    assignments = np.empty(len(smiles_a), dtype=np.int8)
    group_folds: dict[tuple[str, str], int] = {}
    for index, (drug_a, drug_b) in enumerate(zip(smiles_a, smiles_b, strict=True)):
        key = canonical_pair_key(str(drug_a), str(drug_b))
        fold = group_folds.setdefault(key, pair_fold(key, seed=seed, n_splits=n_splits))
        assignments[index] = fold
    return assignments

"""Severity data records and deterministic pair-grouped folds."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset

from ddi_platform.molecular.batching import MolecularGraphBatch, batch_graphs
from ddi_platform.molecular.graph import MolecularGraph, smiles_to_graph


CLASS_NAMES = ("Major", "Moderate", "Minor")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}


def canonical_pair(smiles_a: str, smiles_b: str) -> tuple[str, str]:
    """Return the order-independent raw-SMILES pair key used for grouping."""
    return tuple(sorted((smiles_a.strip(), smiles_b.strip())))


def pair_fold(
    smiles_a: str,
    smiles_b: str,
    *,
    seed: int = 42,
    num_folds: int = 5,
) -> int:
    """Assign a pair deterministically using the approved SHA-256 protocol."""
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")
    pair = canonical_pair(smiles_a, smiles_b)
    payload = json.dumps([seed, *pair], ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(b"ddi-pair-fold-v1\0" + payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % num_folds


@dataclass(frozen=True)
class SeverityRecord:
    pair_id: str
    smiles_a: str
    smiles_b: str
    severity: str
    target: int

    @property
    def pair_key(self) -> tuple[str, str]:
        return canonical_pair(self.smiles_a, self.smiles_b)


def load_severity_records(path: str | Path) -> list[SeverityRecord]:
    """Load only pair SMILES and observed severity labels from a CSV."""
    records: list[SeverityRecord] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"Pair_ID", "SMILES_A", "SMILES_B", "Severity"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
        for line_number, row in enumerate(reader, start=2):
            severity = (row["Severity"] or "").strip()
            if severity not in CLASS_TO_ID:
                raise ValueError(
                    f"Unsupported severity {severity!r} at CSV line {line_number}; "
                    "this run supports only observed Major, Moderate, and Minor classes"
                )
            smiles_a = (row["SMILES_A"] or "").strip()
            smiles_b = (row["SMILES_B"] or "").strip()
            if not smiles_a or not smiles_b:
                raise ValueError(f"Missing SMILES at CSV line {line_number}")
            records.append(
                SeverityRecord(
                    pair_id=(row["Pair_ID"] or "").strip(),
                    smiles_a=smiles_a,
                    smiles_b=smiles_b,
                    severity=severity,
                    target=CLASS_TO_ID[severity],
                )
            )
    if not records:
        raise ValueError(f"No training records found in {path}")
    return records


def grouped_fold_indices(
    records: Sequence[SeverityRecord],
    fold: int,
    *,
    seed: int = 42,
    num_folds: int = 5,
) -> tuple[list[int], list[int], list[int]]:
    """Return train rows, validation rows, and row-level fold assignments.

    Fold assignment depends only on canonical raw SMILES and the configured
    seed; severity labels and Pair_ID are not used by the assignment.
    """
    if not 0 <= fold < num_folds:
        raise ValueError(f"fold must be in [0, {num_folds - 1}]")
    fold_ids = [
        pair_fold(record.smiles_a, record.smiles_b, seed=seed, num_folds=num_folds)
        for record in records
    ]
    train_indices = [index for index, assigned in enumerate(fold_ids) if assigned != fold]
    validation_indices = [index for index, assigned in enumerate(fold_ids) if assigned == fold]
    if not train_indices or not validation_indices:
        raise ValueError(f"Fold {fold} produced an empty train or validation partition")

    pair_assignments: dict[tuple[str, str], int] = {}
    for record, assigned in zip(records, fold_ids):
        previous = pair_assignments.setdefault(record.pair_key, assigned)
        if previous != assigned:
            raise RuntimeError(f"Canonical pair leaked across folds: {record.pair_key!r}")
    return train_indices, validation_indices, fold_ids


def class_counts(records: Sequence[SeverityRecord]) -> dict[str, int]:
    """Return counts for all three observed classes, including zero counts."""
    counts = {name: 0 for name in CLASS_NAMES}
    for record in records:
        counts[record.severity] += 1
    return counts


class PairGraphDataset(Dataset[tuple[MolecularGraph, MolecularGraph, int]]):
    """Rows of pair records backed by a per-SMILES graph cache."""

    def __init__(
        self,
        records: Sequence[SeverityRecord],
        graph_cache: dict[str, MolecularGraph],
    ) -> None:
        self.records = list(records)
        self.graph_cache = graph_cache

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[MolecularGraph, MolecularGraph, int]:
        record = self.records[index]
        return (
            self.graph_cache[record.smiles_a],
            self.graph_cache[record.smiles_b],
            record.target,
        )


@dataclass(frozen=True)
class PairGraphBatch:
    graph_a: MolecularGraphBatch
    graph_b: MolecularGraphBatch
    targets: Tensor

    def to(self, device: torch.device) -> "PairGraphBatch":
        return PairGraphBatch(
            graph_a=self.graph_a.to(device),
            graph_b=self.graph_b.to(device),
            targets=self.targets.to(device),
        )


def collate_graph_pairs(
    samples: Sequence[tuple[MolecularGraph, MolecularGraph, int]],
) -> PairGraphBatch:
    """Collate row pairs into separately batched A/B sparse graphs."""
    if not samples:
        raise ValueError("Cannot collate an empty pair batch")
    return PairGraphBatch(
        graph_a=batch_graphs([sample[0] for sample in samples]),
        graph_b=batch_graphs([sample[1] for sample in samples]),
        targets=torch.tensor([sample[2] for sample in samples], dtype=torch.long),
    )


def build_graph_cache(records: Sequence[SeverityRecord]) -> dict[str, MolecularGraph]:
    """Parse each distinct raw SMILES once for the selected data records."""
    cache: dict[str, MolecularGraph] = {}
    for record in records:
        for smiles in (record.smiles_a, record.smiles_b):
            if smiles not in cache:
                cache[smiles] = smiles_to_graph(smiles)
    return cache


def select_smoke_indices(
    records: Sequence[SeverityRecord], indices: Sequence[int], *, per_class: int = 3
) -> list[int]:
    """Select a tiny label-complete subset for an integration smoke test."""
    selected: list[int] = []
    seen_groups: set[tuple[str, str]] = set()
    for class_name in CLASS_NAMES:
        class_selected = 0
        for index in indices:
            record = records[index]
            if record.severity == class_name and record.pair_key not in seen_groups:
                selected.append(index)
                seen_groups.add(record.pair_key)
                class_selected += 1
                if class_selected == per_class:
                    break
        if class_selected == 0:
            raise ValueError(f"Cannot smoke-test: class {class_name} is absent from this partition")
    return selected


__all__ = (
    "CLASS_NAMES",
    "CLASS_TO_ID",
    "PairGraphBatch",
    "PairGraphDataset",
    "SeverityRecord",
    "build_graph_cache",
    "canonical_pair",
    "class_counts",
    "collate_graph_pairs",
    "grouped_fold_indices",
    "load_severity_records",
    "pair_fold",
    "select_smoke_indices",
)

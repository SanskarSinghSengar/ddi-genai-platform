"""Leakage-safe data loading and batching for the multimodal multi-task model."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ddi_platform.baseline.splitting import assign_pair_folds, canonical_pair_key
from ddi_platform.molecular.batching import MolecularGraphBatch, batch_graphs
from ddi_platform.molecular.graph import MolecularGraph, smiles_to_graph
from ddi_platform.training.pharmacology_data import (
    PharmacologyConfig,
    PharmacologyDataAdapter,
)


CLASS_NAMES = ("Major", "Moderate", "Minor")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
EXPECTED_TARGET_COUNT = 50
NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "<na>"}


@dataclass(frozen=True)
class MultiTaskRecord:
    pair_id: str
    smiles_a: str
    smiles_b: str
    graph_a: MolecularGraph
    graph_b: MolecularGraph
    severity: int
    binary_targets: np.ndarray
    prr_targets: np.ndarray
    prr_mask: np.ndarray
    pharmacology_a: np.ndarray
    pharmacology_b: np.ndarray

    @property
    def pair_key(self) -> tuple[str, str]:
        return canonical_pair_key(self.smiles_a, self.smiles_b)


class MultiTaskDataset(Dataset[MultiTaskRecord]):
    """Training or validation records backed by a shared parsed-graph cache."""

    def __init__(
        self,
        records: Sequence[MultiTaskRecord],
        graph_cache: Mapping[str, MolecularGraph],
    ) -> None:
        self.records = tuple(records)
        self.graph_cache = graph_cache

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> MultiTaskRecord:
        return self.records[index]


@dataclass(frozen=True)
class MultiTaskBatch:
    graph_a: MolecularGraphBatch
    graph_b: MolecularGraphBatch
    pharmacology_a: Tensor
    pharmacology_b: Tensor
    severity_targets: Tensor
    binary_targets: Tensor
    prr_targets: Tensor
    prr_mask: Tensor

    @property
    def size(self) -> int:
        return int(self.severity_targets.shape[0])

    def to(self, device: torch.device) -> "MultiTaskBatch":
        """Move this minibatch to the caller-selected device."""
        return MultiTaskBatch(
            graph_a=self.graph_a.to(device),
            graph_b=self.graph_b.to(device),
            pharmacology_a=self.pharmacology_a.to(device),
            pharmacology_b=self.pharmacology_b.to(device),
            severity_targets=self.severity_targets.to(device),
            binary_targets=self.binary_targets.to(device),
            prr_targets=self.prr_targets.to(device),
            prr_mask=self.prr_mask.to(device),
        )


@dataclass(frozen=True)
class PreparedMultiTaskData:
    train: MultiTaskDataset
    validation: MultiTaskDataset
    pharmacology_adapter: PharmacologyDataAdapter
    binary_target_columns: tuple[str, ...]
    prr_target_columns: tuple[str, ...]
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]


@dataclass(frozen=True)
class InferenceRecord:
    """Unlabeled test pair with model-ready molecular and text inputs."""

    pair_id: str
    graph_a: MolecularGraph
    graph_b: MolecularGraph
    pharmacology_a: np.ndarray
    pharmacology_b: np.ndarray


def _missing(value: str | None) -> bool:
    return value is None or value.strip().casefold() in NULL_TOKENS


def _parse_binary(value: str | None, *, pair_id: str, column: str) -> float:
    if _missing(value):
        raise ValueError(f"Missing binary target for Pair_ID={pair_id}, column={column}")
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except ValueError as exc:
        raise ValueError(
            f"Invalid binary target {value!r} for Pair_ID={pair_id}, column={column}"
        ) from exc
    if not math.isfinite(parsed) or parsed not in (0.0, 1.0):
        raise ValueError(
            f"Binary target must be 0 or 1 for Pair_ID={pair_id}, column={column}"
        )
    return parsed


def _parse_prr(value: str | None) -> tuple[float, bool]:
    """Keep positive finite PRR observations; mask missing, invalid, and zero values."""
    if _missing(value):
        return 0.0, False
    try:
        parsed = float(value)  # type: ignore[arg-type]
    except ValueError:
        return 0.0, False
    if not math.isfinite(parsed) or parsed <= 0.0:
        return 0.0, False
    return parsed, True


def _load_training_rows(
    path: str | Path,
) -> tuple[list[dict[str, str | None]], tuple[str, ...], tuple[str, ...]]:
    """Read only the supplied training CSV and discover its target columns."""
    source = Path(path)
    rows: list[dict[str, str | None]] = []
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames or []
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"Training CSV has a missing header or duplicate columns: {source}")
        required = {
            "Pair_ID", "SMILES_A", "SMILES_B", "Severity",
            "Indication_A", "Indication_B", "Warning_A", "Warning_B",
            "CYP450_Enzymes_A", "CYP450_Enzymes_B",
        }
        missing_columns = sorted(required.difference(columns))
        if missing_columns:
            raise ValueError(f"Training CSV is missing required columns: {missing_columns}")
        binary_columns = tuple(name for name in columns if name.startswith("Target_Binary_"))
        prr_columns = tuple(name for name in columns if name.startswith("Target_PRR_"))
        if len(binary_columns) != EXPECTED_TARGET_COUNT or len(prr_columns) != EXPECTED_TARGET_COUNT:
            raise ValueError("Expected exactly 50 Target_Binary_* and 50 Target_PRR_* columns")
        binary_suffixes = {name[len("Target_Binary_") :] for name in binary_columns}
        prr_suffixes = {name[len("Target_PRR_") :] for name in prr_columns}
        if binary_suffixes != prr_suffixes:
            raise ValueError("Binary and PRR target suffixes do not match")

        seen_pair_ids: set[str] = set()
        for line_number, raw in enumerate(reader, start=2):
            if None in raw:
                raise ValueError(f"Training CSV row {line_number} has extra fields")
            normalized: dict[str, str | None] = {
                name: (None if _missing(value) else value)
                for name, value in raw.items()
                if name is not None
            }
            pair_id = normalized.get("Pair_ID")
            if pair_id is None or not pair_id.strip():
                raise ValueError(f"Missing Pair_ID at training CSV row {line_number}")
            if pair_id in seen_pair_ids:
                raise ValueError(f"Duplicate Pair_ID {pair_id!r} at training CSV row {line_number}")
            seen_pair_ids.add(pair_id)
            for column in ("SMILES_A", "SMILES_B"):
                value = normalized.get(column)
                if value is None or not value.strip():
                    raise ValueError(f"Missing {column} for Pair_ID={pair_id}")
                normalized[column] = value.strip()
            severity = normalized.get("Severity")
            if severity not in CLASS_TO_ID:
                raise ValueError(
                    f"Unsupported severity {severity!r} for Pair_ID={pair_id}; "
                    "only observed Major, Moderate, and Minor classes are supported"
                )
            for column in binary_columns:
                _parse_binary(normalized.get(column), pair_id=pair_id, column=column)
            rows.append(normalized)

    if not rows:
        raise ValueError(f"Training CSV contains no data rows: {source}")
    return rows, binary_columns, prr_columns


def _record(
    row: Mapping[str, str | None],
    binary_columns: Sequence[str],
    prr_columns: Sequence[str],
    graph_a: MolecularGraph,
    graph_b: MolecularGraph,
    pharmacology_a: np.ndarray,
    pharmacology_b: np.ndarray,
) -> MultiTaskRecord:
    pair_id = row["Pair_ID"]
    assert pair_id is not None
    binary = np.asarray(
        [_parse_binary(row.get(column), pair_id=pair_id, column=column) for column in binary_columns],
        dtype=np.float32,
    )
    parsed_prr = [_parse_prr(row.get(column)) for column in prr_columns]
    return MultiTaskRecord(
        pair_id=pair_id,
        smiles_a=str(row["SMILES_A"]),
        smiles_b=str(row["SMILES_B"]),
        graph_a=graph_a,
        graph_b=graph_b,
        severity=CLASS_TO_ID[str(row["Severity"])],
        binary_targets=binary,
        prr_targets=np.asarray([value for value, _ in parsed_prr], dtype=np.float32),
        prr_mask=np.asarray([mask for _, mask in parsed_prr], dtype=np.bool_),
        pharmacology_a=np.asarray(pharmacology_a, dtype=np.float32),
        pharmacology_b=np.asarray(pharmacology_b, dtype=np.float32),
    )


def prepare_multitask_data(
    train_csv: str | Path,
    *,
    seed: int = 42,
    n_splits: int = 5,
    validation_fold: int = 0,
    pharmacology_config: PharmacologyConfig | None = None,
    explicit_train_indices: Sequence[int] | None = None,
    explicit_validation_indices: Sequence[int] | None = None,
) -> PreparedMultiTaskData:
    """Group the training CSV by unordered raw-SMILES pair and fit transforms on train only."""
    if n_splits < 1 or not 0 <= validation_fold < n_splits:
        raise ValueError("Require n_splits >= 1 and validation_fold in [0, n_splits)")
    rows, binary_columns, prr_columns = _load_training_rows(train_csv)
    if (explicit_train_indices is None) != (explicit_validation_indices is None):
        raise ValueError("Provide both explicit training and validation indices, or neither")
    if explicit_train_indices is not None and explicit_validation_indices is not None:
        train_indices = tuple(int(index) for index in explicit_train_indices)
        validation_indices = tuple(int(index) for index in explicit_validation_indices)
        if not train_indices or not validation_indices:
            raise ValueError("Explicit training and validation partitions must both be nonempty")
        if len(set(train_indices)) != len(train_indices) or len(set(validation_indices)) != len(validation_indices):
            raise ValueError("Explicit partition indices must not contain duplicates")
        if set(train_indices).intersection(validation_indices):
            raise ValueError("Explicit training and validation indices must be disjoint")
        if any(index < 0 or index >= len(rows) for index in (*train_indices, *validation_indices)):
            raise ValueError("Explicit partition index is outside the dataset")
    elif n_splits == 1:
        train_indices = tuple(range(len(rows)))
        validation_indices: tuple[int, ...] = ()
    else:
        assignments = assign_pair_folds(
            [str(row["SMILES_A"]) for row in rows],
            [str(row["SMILES_B"]) for row in rows],
            seed=seed,
            n_splits=n_splits,
        )
        train_indices = tuple(int(index) for index in np.flatnonzero(assignments != validation_fold))
        validation_indices = tuple(int(index) for index in np.flatnonzero(assignments == validation_fold))
        if not train_indices or not validation_indices:
            raise ValueError("Pair-grouped split produced an empty training or validation partition")

    train_rows = [rows[index] for index in train_indices]
    validation_rows = [rows[index] for index in validation_indices]
    adapter = PharmacologyDataAdapter(pharmacology_config).fit(train_rows)
    train_a = adapter.transform(train_rows, "A")
    train_b = adapter.transform(train_rows, "B")
    validation_a = adapter.transform(validation_rows, "A") if validation_rows else np.empty((0, adapter.config.input_dim), dtype=np.float32)
    validation_b = adapter.transform(validation_rows, "B") if validation_rows else np.empty((0, adapter.config.input_dim), dtype=np.float32)

    cache: dict[str, MolecularGraph] = {}
    for row in rows:
        for column in ("SMILES_A", "SMILES_B"):
            smiles = str(row[column])
            if smiles not in cache:
                cache[smiles] = smiles_to_graph(smiles)

    train_records = [
        _record(
            rows[index], binary_columns, prr_columns,
            cache[str(rows[index]["SMILES_A"])], cache[str(rows[index]["SMILES_B"])],
            train_a[offset], train_b[offset],
        )
        for offset, index in enumerate(train_indices)
    ]
    validation_records = [
        _record(
            rows[index], binary_columns, prr_columns,
            cache[str(rows[index]["SMILES_A"])], cache[str(rows[index]["SMILES_B"])],
            validation_a[offset], validation_b[offset],
        )
        for offset, index in enumerate(validation_indices)
    ]
    train_groups = {record.pair_key for record in train_records}
    validation_groups = {record.pair_key for record in validation_records}
    if train_groups.intersection(validation_groups):
        raise RuntimeError("Unordered drug-pair leakage detected after split assignment")

    return PreparedMultiTaskData(
        train=MultiTaskDataset(train_records, cache),
        validation=MultiTaskDataset(validation_records, cache),
        pharmacology_adapter=adapter,
        binary_target_columns=binary_columns,
        prr_target_columns=prr_columns,
        train_indices=train_indices,
        validation_indices=validation_indices,
    )


def collate_multitask_records(samples: Sequence[MultiTaskRecord]) -> MultiTaskBatch:
    """Combine per-row molecules, pharmacology vectors, targets, and PRR masks."""
    if not samples:
        raise ValueError("Cannot collate an empty multi-task batch")
    return MultiTaskBatch(
        graph_a=batch_graphs([sample.graph_a for sample in samples]),
        graph_b=batch_graphs([sample.graph_b for sample in samples]),
        pharmacology_a=torch.from_numpy(np.stack([sample.pharmacology_a for sample in samples])),
        pharmacology_b=torch.from_numpy(np.stack([sample.pharmacology_b for sample in samples])),
        severity_targets=torch.tensor([sample.severity for sample in samples], dtype=torch.long),
        binary_targets=torch.from_numpy(np.stack([sample.binary_targets for sample in samples])),
        prr_targets=torch.from_numpy(np.stack([sample.prr_targets for sample in samples])),
        prr_mask=torch.from_numpy(np.stack([sample.prr_mask for sample in samples])),
    )


def prepare_inference_records(
    test_csv: str | Path,
    adapter: PharmacologyDataAdapter,
) -> list[InferenceRecord]:
    """Transform unlabeled test pairs with training-fitted pharmacology state."""
    source = Path(test_csv)
    with source.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames or []
        required = {
            "Pair_ID", "SMILES_A", "SMILES_B",
            "Indication_A", "Indication_B", "Warning_A", "Warning_B",
            "CYP450_Enzymes_A", "CYP450_Enzymes_B",
        }
        missing = sorted(required.difference(columns))
        if missing:
            raise ValueError(f"Test CSV is missing required columns: {missing}")
        if len(columns) != len(set(columns)):
            raise ValueError(f"Test CSV has duplicate columns: {source}")
        rows: list[dict[str, str | None]] = []
        seen: set[str] = set()
        for line_number, raw in enumerate(reader, start=2):
            if None in raw:
                raise ValueError(f"Test CSV row {line_number} has extra fields")
            row = {name: (None if _missing(value) else value) for name, value in raw.items() if name is not None}
            pair_id = row.get("Pair_ID")
            if pair_id is None or pair_id in seen:
                raise ValueError(f"Missing or duplicate Pair_ID at test CSV row {line_number}")
            seen.add(pair_id)
            for column in ("SMILES_A", "SMILES_B"):
                value = row.get(column)
                if value is None or not value.strip():
                    raise ValueError(f"Missing {column} for Pair_ID={pair_id}")
                row[column] = value.strip()
            rows.append(row)
    if not rows:
        raise ValueError(f"Test CSV contains no data rows: {source}")

    pharma_a = adapter.transform(rows, "A")
    pharma_b = adapter.transform(rows, "B")
    graph_cache: dict[str, MolecularGraph] = {}
    records: list[InferenceRecord] = []
    for index, row in enumerate(rows):
        smiles_a, smiles_b = str(row["SMILES_A"]), str(row["SMILES_B"])
        if smiles_a not in graph_cache:
            graph_cache[smiles_a] = smiles_to_graph(smiles_a)
        if smiles_b not in graph_cache:
            graph_cache[smiles_b] = smiles_to_graph(smiles_b)
        records.append(
            InferenceRecord(
                pair_id=str(row["Pair_ID"]),
                graph_a=graph_cache[smiles_a],
                graph_b=graph_cache[smiles_b],
                pharmacology_a=pharma_a[index],
                pharmacology_b=pharma_b[index],
            )
        )
    return records


__all__ = (
    "CLASS_NAMES",
    "CLASS_TO_ID",
    "InferenceRecord",
    "MultiTaskBatch",
    "MultiTaskDataset",
    "MultiTaskRecord",
    "PreparedMultiTaskData",
    "collate_multitask_records",
    "prepare_multitask_data",
    "prepare_inference_records",
)

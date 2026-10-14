"""Strict standard-library CSV ingestion and schema-driven target extraction."""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


BINARY_PREFIX = "Target_Binary_"
PRR_PREFIX = "Target_PRR_"
NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "<na>"}


@dataclass(frozen=True)
class DatasetSchema:
    """Column roles inferred from the actual training CSV header."""

    columns: tuple[str, ...]
    pair_id: str
    smiles_a: str
    smiles_b: str
    severity: str
    binary_targets: tuple[str, ...]
    prr_targets: tuple[str, ...]
    pharmacology_pairs: tuple[tuple[str, str, str], ...]
    unpaired_feature_columns: tuple[str, ...]

    @classmethod
    def from_columns(cls, columns: list[str] | tuple[str, ...]) -> "DatasetSchema":
        names = tuple(columns)
        required = ("Pair_ID", "SMILES_A", "SMILES_B", "Severity")
        absent = [name for name in required if name not in names]
        if absent:
            raise ValueError(f"Training CSV is missing required columns: {absent}")

        binary = tuple(name for name in names if name.startswith(BINARY_PREFIX))
        prr = tuple(name for name in names if name.startswith(PRR_PREFIX))
        if not binary or not prr:
            raise ValueError("No binary or PRR target columns were discovered")

        binary_names = {name[len(BINARY_PREFIX) :] for name in binary}
        prr_names = {name[len(PRR_PREFIX) :] for name in prr}
        if binary_names != prr_names:
            raise ValueError("Binary and PRR target suffixes do not match")

        ignored = {"Pair_ID", "SMILES_A", "SMILES_B", "Severity", *binary, *prr}
        paired: list[tuple[str, str, str]] = []
        unpaired: list[str] = []
        for name in names:
            if name in ignored:
                continue
            if name.endswith("_A"):
                counterpart = name[:-2] + "_B"
                if counterpart in names:
                    paired.append((name[:-2], name, counterpart))
                else:
                    unpaired.append(name)
            elif name.endswith("_B"):
                if name[:-2] + "_A" not in names:
                    unpaired.append(name)
            else:
                unpaired.append(name)

        return cls(
            columns=names,
            pair_id="Pair_ID",
            smiles_a="SMILES_A",
            smiles_b="SMILES_B",
            severity="Severity",
            binary_targets=binary,
            prr_targets=prr,
            pharmacology_pairs=tuple(paired),
            unpaired_feature_columns=tuple(unpaired),
        )


@dataclass(frozen=True)
class DDIDataset:
    """In-memory training rows and typed target arrays."""

    path: Path
    schema: DatasetSchema
    rows: tuple[dict[str, str | None], ...]
    pair_ids: np.ndarray
    smiles_a: np.ndarray
    smiles_b: np.ndarray
    severity: np.ndarray
    binary_targets: np.ndarray
    prr_targets: np.ndarray
    raw_sha256: str

    @property
    def row_count(self) -> int:
        return len(self.rows)


def _normalise_input(value: str | None) -> str | None:
    if value is None or value.strip().casefold() in NULL_TOKENS:
        return None
    return value


def _parse_binary(value: str | None, *, pair_id: str, column: str) -> int:
    if value is None:
        raise ValueError(f"Missing binary target for Pair_ID={pair_id}, column={column}")
    try:
        numeric = float(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid binary target {value!r} for Pair_ID={pair_id}, column={column}"
        ) from exc
    if not math.isfinite(numeric) or numeric not in (0.0, 1.0):
        raise ValueError(
            f"Binary target must be 0 or 1 for Pair_ID={pair_id}, column={column}; got {value!r}"
        )
    return int(numeric)


def _parse_prr(value: str | None, *, pair_id: str, column: str) -> float:
    if value is None:
        raise ValueError(f"Missing PRR target for Pair_ID={pair_id}, column={column}")
    try:
        numeric = float(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid PRR target {value!r} for Pair_ID={pair_id}, column={column}"
        ) from exc
    if not math.isfinite(numeric):
        raise ValueError(
            f"PRR target must be finite for Pair_ID={pair_id}, column={column}; got {value!r}"
        )
    return numeric


def load_training_csv(path: str | Path) -> DDIDataset:
    """Load train CSV without pandas, validating every row and discovered target."""
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as raw_file:
        for block in iter(lambda: raw_file.read(1024 * 1024), b""):
            digest.update(block)

    rows: list[dict[str, str | None]] = []
    with source.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file, strict=True)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {source}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"CSV contains duplicate column names: {source}")
        schema = DatasetSchema.from_columns(reader.fieldnames)
        seen_ids: set[str] = set()

        try:
            for row in reader:
                line_number = reader.line_num
                if None in row:
                    raise ValueError(
                        f"CSV row near physical line {line_number} has more fields than the header"
                    )
                missing_columns = [name for name in schema.columns if row.get(name) is None]
                if missing_columns:
                    raise ValueError(
                        f"CSV row near physical line {line_number} has fewer fields than the header: "
                        f"{missing_columns}"
                    )

                pair_id = row[schema.pair_id]
                assert pair_id is not None
                if not pair_id.strip():
                    raise ValueError(f"Empty Pair_ID near physical line {line_number}")
                if pair_id in seen_ids:
                    raise ValueError(f"Duplicate Pair_ID {pair_id!r} near physical line {line_number}")
                seen_ids.add(pair_id)

                normalized: dict[str, str | None] = {}
                for name in schema.columns:
                    raw_value = row[name]
                    assert raw_value is not None
                    if name in schema.binary_targets or name in schema.prr_targets or name == schema.severity:
                        normalized[name] = raw_value
                    else:
                        normalized[name] = _normalise_input(raw_value)

                if normalized[schema.smiles_a] is None or normalized[schema.smiles_b] is None:
                    raise ValueError(f"Missing SMILES for Pair_ID={pair_id}")
                severity_value = normalized[schema.severity]
                if severity_value is None or not severity_value.strip():
                    raise ValueError(f"Missing severity target for Pair_ID={pair_id}")
                normalized[schema.severity] = severity_value.strip()

                for name in schema.binary_targets:
                    _parse_binary(normalized[name], pair_id=pair_id, column=name)
                for name in schema.prr_targets:
                    _parse_prr(normalized[name], pair_id=pair_id, column=name)
                rows.append(normalized)
        except csv.Error as exc:
            raise ValueError(
                f"Malformed CSV near physical line {reader.line_num} in {source}: {exc}"
            ) from exc

    if not rows:
        raise ValueError(f"Training CSV contains no data rows: {source}")

    pair_ids = np.asarray([row[schema.pair_id] for row in rows], dtype=object)
    smiles_a = np.asarray([row[schema.smiles_a] for row in rows], dtype=object)
    smiles_b = np.asarray([row[schema.smiles_b] for row in rows], dtype=object)
    severity = np.asarray([row[schema.severity] for row in rows], dtype=str)
    binary_targets = np.asarray(
        [[_parse_binary(row[col], pair_id=str(row[schema.pair_id]), column=col) for col in schema.binary_targets] for row in rows],
        dtype=np.int8,
    )
    prr_targets = np.asarray(
        [[_parse_prr(row[col], pair_id=str(row[schema.pair_id]), column=col) for col in schema.prr_targets] for row in rows],
        dtype=np.float64,
    )

    return DDIDataset(
        path=source.resolve(),
        schema=schema,
        rows=tuple(rows),
        pair_ids=pair_ids,
        smiles_a=smiles_a,
        smiles_b=smiles_b,
        severity=severity,
        binary_targets=binary_targets,
        prr_targets=prr_targets,
        raw_sha256=digest.hexdigest(),
    )

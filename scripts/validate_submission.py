"""Validate submission schema, Pair_ID order, and prediction value formats."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames or []
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"Missing or duplicate CSV headers: {path}")
        return columns, list(reader)


def validate(submission: Path, sample: Path) -> dict[str, object]:
    columns, rows = _read(submission)
    expected_columns, expected_rows = _read(sample)
    if columns != expected_columns:
        raise ValueError("Submission columns/order differ from sample_submission.csv")
    ids = [row.get("Pair_ID", "") for row in rows]
    expected_ids = [row.get("Pair_ID", "") for row in expected_rows]
    if len(rows) != len(expected_rows) or ids != expected_ids:
        raise ValueError("Submission row count or Pair_ID order differs from sample")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate Pair_ID values found")
    for index, row in enumerate(rows, start=2):
        if row.get("Severity") not in {"Minor", "Moderate", "Major"}:
            raise ValueError(f"Invalid Severity at CSV row {index}")
        for column in columns:
            value = row.get(column, "")
            if value == "":
                raise ValueError(f"Missing value at CSV row {index}, column {column}")
            if column.startswith("Target_Binary_") and value not in {"0", "1"}:
                raise ValueError(f"Invalid binary value at CSV row {index}, column {column}")
            if column.startswith("Target_PRR_"):
                try:
                    number = float(value)
                except ValueError as exc:
                    raise ValueError(f"Invalid PRR value at CSV row {index}, column {column}") from exc
                if not math.isfinite(number):
                    raise ValueError(f"Non-finite PRR at CSV row {index}, column {column}")
    return {"rows": len(rows), "columns": len(columns), "pair_ids_unique": True, "pair_id_order_matches": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, default=Path("data/raw/sample_submission.csv"))
    args = parser.parse_args()
    print(json.dumps(validate(args.submission, args.sample_submission), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

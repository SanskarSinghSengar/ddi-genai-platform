"""Run checkpoint inference on test.csv and fill sample_submission.csv."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.device import resolve_device  # noqa: E402
from ddi_platform.molecular.batching import batch_graphs  # noqa: E402
from ddi_platform.training.multitask import MultiTaskDDIModel  # noqa: E402
from ddi_platform.training.multitask_data import (  # noqa: E402
    CLASS_NAMES,
    _load_training_rows,
    prepare_inference_records,
)
from ddi_platform.training.pharmacology_data import (  # noqa: E402
    PharmacologyConfig,
    PharmacologyDataAdapter,
)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        columns = reader.fieldnames or []
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"CSV has a missing or duplicate header: {path}")
        rows = list(reader)
    return columns, rows


def generate_submission(
    checkpoint_path: str | Path,
    train_csv: str | Path,
    test_csv: str | Path,
    sample_submission_csv: str | Path,
    output_csv: str | Path,
    *,
    device_request: str | None = None,
    batch_size: int | None = None,
    pharmacology_adapter_path: str | Path | None = None,
) -> dict[str, Any]:
    """Predict every test pair and preserve the provided submission schema/order."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("metadata", {})
    saved_config = checkpoint.get("configuration", {})

    training_rows, binary_columns, prr_columns = _load_training_rows(train_csv)
    for key, actual in (
        ("binary_target_columns", list(binary_columns)),
        ("prr_target_columns", list(prr_columns)),
    ):
        saved = metadata.get(key)
        if saved is not None and saved != actual:
            raise ValueError(f"Checkpoint {key} do not match train.csv")

    pharma_config = PharmacologyConfig(**metadata.get("pharmacology_config", {}))
    if pharmacology_adapter_path is None:
        adapter = PharmacologyDataAdapter(pharma_config).fit(training_rows)
    else:
        with Path(pharmacology_adapter_path).open("rb") as handle:
            adapter = pickle.load(handle)
        if not isinstance(adapter, PharmacologyDataAdapter):
            raise TypeError("Saved preprocessing artifact is not a PharmacologyDataAdapter")
        if adapter.config != pharma_config:
            raise ValueError("Saved preprocessing configuration does not match checkpoint")
    records = prepare_inference_records(test_csv, adapter)

    template_columns, template_rows = _read_csv(Path(sample_submission_csv))
    test_columns, test_rows = _read_csv(Path(test_csv))
    expected_columns = ["Pair_ID", "Severity", *binary_columns, *prr_columns]
    if template_columns != expected_columns:
        raise ValueError("sample_submission.csv columns/order do not match training targets")
    test_ids = [row.get("Pair_ID", "") for row in test_rows]
    template_ids = [row.get("Pair_ID", "") for row in template_rows]
    if len(template_rows) != len(records) or template_ids != test_ids:
        raise ValueError("sample_submission.csv rows/Pair_ID order do not match test.csv")
    if not test_columns or "Pair_ID" not in test_columns:
        raise ValueError("test.csv must contain Pair_ID")

    device = resolve_device(device_request or str(saved_config.get("device", "auto")))
    model = MultiTaskDDIModel(
        pharmacology_input_dim=pharma_config.input_dim,
        num_binary_targets=len(binary_columns),
        num_prr_targets=len(prr_columns),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    size = batch_size or int(saved_config.get("batch_size", 8))
    if size <= 0:
        raise ValueError("batch_size must be positive")

    predicted_rows: list[dict[str, str]] = []
    amp_enabled = bool(saved_config.get("amp", True) and device.type == "cuda")
    with torch.inference_mode():
        for start in range(0, len(records), size):
            current = records[start : start + size]
            graphs_a = batch_graphs([record.graph_a for record in current]).to(device)
            graphs_b = batch_graphs([record.graph_b for record in current]).to(device)
            pharma_a = torch.from_numpy(np.stack([record.pharmacology_a for record in current])).to(device)
            pharma_b = torch.from_numpy(np.stack([record.pharmacology_b for record in current])).to(device)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(graphs_a, pharma_a, graphs_b, pharma_b)
            severity = outputs["severity_logits"].argmax(dim=1).cpu().tolist()
            binary = (torch.sigmoid(outputs["binary_logits"]) >= 0.5).to(torch.int8).cpu().numpy()
            prr = outputs["prr_values"].float().clamp_min(0).cpu().numpy()
            for offset, (class_id, binary_row, prr_row) in enumerate(zip(severity, binary, prr, strict=True)):
                row: dict[str, str] = {
                    "Pair_ID": current[offset].pair_id,
                    "Severity": CLASS_NAMES[class_id],
                }
                row.update({column: str(int(value)) for column, value in zip(binary_columns, binary_row, strict=True)})
                row.update({column: repr(float(value)) for column, value in zip(prr_columns, prr_row, strict=True)})
                predicted_rows.append(row)

    destination = Path(output_csv)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite existing submission: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=template_columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(predicted_rows)

    # Read the emitted file back and enforce the template's structural contract.
    written_columns, written_rows = _read_csv(destination)
    if written_columns != template_columns or len(written_rows) != len(template_rows):
        raise RuntimeError("Generated submission failed schema or row-count validation")
    if [row["Pair_ID"] for row in written_rows] != template_ids:
        raise RuntimeError("Generated submission Pair_ID order differs from the template")
    return {"output": str(destination), "rows": len(written_rows), "columns": written_columns, "device": str(device)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "artifacts/checkpoints/multitask/model.pt")
    parser.add_argument("--train-csv", type=Path, default=PROJECT_ROOT / "data/raw/train.csv")
    parser.add_argument("--test-csv", type=Path, default=PROJECT_ROOT / "data/raw/test.csv")
    parser.add_argument("--sample-submission", type=Path, default=PROJECT_ROOT / "data/raw/sample_submission.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts/submissions/submission.csv")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--pharmacology-adapter", type=Path, default=None,
                        help="Optional training-fitted preprocessing adapter saved with checkpoint.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = generate_submission(
        args.checkpoint, args.train_csv, args.test_csv, args.sample_submission,
        args.output, device_request=args.device, batch_size=args.batch_size,
        pharmacology_adapter_path=args.pharmacology_adapter,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

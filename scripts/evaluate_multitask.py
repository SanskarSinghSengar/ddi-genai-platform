"""Evaluate an existing multi-task checkpoint on its pair-grouped validation fold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.device import resolve_device  # noqa: E402
from ddi_platform.training.multitask import MultiTaskDDIModel  # noqa: E402
from ddi_platform.training.multitask_data import (  # noqa: E402
    CLASS_NAMES,
    CLASS_TO_ID,
    collate_multitask_records,
    prepare_multitask_data,
)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    train_csv: str | Path,
    *,
    output_path: str | Path | None = None,
    device_request: str | None = None,
) -> dict[str, Any]:
    """Compute validation metrics only; no optimizer or training code is called."""

    checkpoint_file = Path(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_file,
        map_location="cpu",
        weights_only=True,
    )

    configuration = checkpoint.get("configuration", {})

    # Read the validation fold directly from the checkpoint.
    fold = int(configuration.get("validation_fold", 0))
    n_splits = int(configuration.get("n_splits", 5))
    seed = int(configuration.get("seed", 42))

    # Prepare exactly the same validation split used during training.
    prepared = prepare_multitask_data(
        train_csv,
        seed=seed,
        n_splits=n_splits,
        validation_fold=fold,
    )

    # Verify that the checkpoint was trained against the same target schema.
    saved_metadata = checkpoint.get("metadata", {})

    for key, actual in (
        ("binary_target_columns", list(prepared.binary_target_columns)),
        ("prr_target_columns", list(prepared.prr_target_columns)),
    ):
        if key in saved_metadata and saved_metadata[key] != actual:
            raise ValueError(
                f"Checkpoint {key} does not match the training CSV schema"
            )

    # Resolve CPU/CUDA from CLI or checkpoint configuration.
    device = resolve_device(
        device_request or str(configuration.get("device", "auto"))
    )

    amp_enabled = bool(
        configuration.get("amp", True) and device.type == "cuda"
    )

    # Recreate the exact model architecture used during training.
    model = MultiTaskDDIModel(
        pharmacology_input_dim=prepared.pharmacology_adapter.config.input_dim,
        num_binary_targets=len(prepared.binary_target_columns),
        num_prr_targets=len(prepared.prr_target_columns),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    batch_size = int(configuration.get("batch_size", 8))

    loader = DataLoader(
        prepared.validation,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_multitask_records,
        pin_memory=False,
    )

    severity_targets: list[np.ndarray] = []
    severity_predictions: list[np.ndarray] = []

    binary_targets: list[np.ndarray] = []
    binary_predictions: list[np.ndarray] = []

    prr_targets: list[np.ndarray] = []
    prr_predictions: list[np.ndarray] = []
    prr_masks: list[np.ndarray] = []

    # Inference only — no gradients or optimizer.
    with torch.inference_mode():
        for cpu_batch in loader:
            batch = cpu_batch.to(device)

            with torch.autocast(
                device_type=device.type,
                enabled=amp_enabled,
            ):
                outputs = model(
                    batch.graph_a,
                    batch.pharmacology_a,
                    batch.graph_b,
                    batch.pharmacology_b,
                )

            # Severity
            severity_targets.append(
                batch.severity_targets.cpu().numpy()
            )

            severity_predictions.append(
                outputs["severity_logits"]
                .argmax(dim=1)
                .cpu()
                .numpy()
            )

            # Binary side effects
            binary_targets.append(
                batch.binary_targets.cpu()
                .numpy()
                .astype(np.int8)
            )

            binary_predictions.append(
                (
                    torch.sigmoid(outputs["binary_logits"]) >= 0.5
                )
                .cpu()
                .numpy()
                .astype(np.int8)
            )

            # PRR
            prr_targets.append(
                batch.prr_targets.cpu().numpy()
            )

            prr_predictions.append(
                outputs["prr_values"]
                .float()
                .cpu()
                .numpy()
            )

            prr_masks.append(
                batch.prr_mask.cpu()
                .numpy()
                .astype(bool)
            )

    # Combine batches.
    y_severity = np.concatenate(severity_targets)
    pred_severity = np.concatenate(severity_predictions)

    y_binary = np.concatenate(binary_targets, axis=0)
    pred_binary = np.concatenate(binary_predictions, axis=0)

    y_prr = np.concatenate(prr_targets, axis=0)
    pred_prr = np.concatenate(prr_predictions, axis=0)

    prr_mask = np.concatenate(prr_masks, axis=0)

    if not prr_mask.any():
        raise ValueError(
            f"Fold {fold} contains no valid positive PRR targets "
            "for masked RMSE"
        )

    # Per-class severity F1.
    per_class_f1 = {
        class_name: float(
            f1_score(
                y_severity,
                pred_severity,
                labels=[class_id],
                average="macro",
                zero_division=0,
            )
        )
        for class_name, class_id in CLASS_TO_ID.items()
    }

    # Overall severity macro F1.
    severity_macro_f1 = float(
        f1_score(
            y_severity,
            pred_severity,
            labels=list(range(len(CLASS_NAMES))),
            average="macro",
            zero_division=0,
        )
    )

    # Binary side-effect micro F1.
    binary_micro_f1 = float(
        f1_score(
            y_binary,
            pred_binary,
            average="micro",
            zero_division=0,
        )
    )

    # Masked PRR RMSE.
    masked_rmse = float(
        np.sqrt(
            mean_squared_error(
                y_prr[prr_mask],
                pred_prr[prr_mask],
            )
        )
    )

    inverse_masked_rmse = (
        float("inf")
        if masked_rmse == 0.0
        else 1.0 / masked_rmse
    )

    # Competition-style score:
    # 0.4 severity macro F1
    # 0.3 binary micro F1
    # 0.3 inverse masked PRR RMSE
    competition_score = (
        0.4 * severity_macro_f1
        + 0.3 * binary_micro_f1
        + 0.3 * inverse_masked_rmse
    )

    result: dict[str, Any] = {
        "checkpoint": str(checkpoint_file),
        "validation_data": str(Path(train_csv)),
        "validation_fold": fold,
        "n_splits": n_splits,
        "seed": seed,
        "validation_rows": int(y_severity.shape[0]),
        "severity": {
            "accuracy": float(
                accuracy_score(
                    y_severity,
                    pred_severity,
                )
            ),
            "macro_f1": severity_macro_f1,
            "major_f1": per_class_f1["Major"],
            "moderate_f1": per_class_f1["Moderate"],
            "minor_f1": per_class_f1["Minor"],
        },
        "binary_side_effects": {
            "micro_f1": binary_micro_f1,
            "valid_target_entries": int(y_binary.size),
            "threshold": 0.5,
        },
        "prr": {
            "masked_rmse": masked_rmse,
            "valid_positive_target_entries": int(
                prr_mask.sum()
            ),
            "inverse_masked_rmse": inverse_masked_rmse,
        },
        "competition_style_score": competition_score,
    }

    # If --output is explicitly provided, use it.
    # Otherwise automatically create a fold/checkpoint-specific filename.
    if output_path is None:
        output_path = (
            PROJECT_ROOT
            / "artifacts"
            / "training"
            / f"{checkpoint_file.stem}_validation_metrics.json"
        )

    destination = Path(output_path)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an existing multi-task checkpoint "
            "on its pair-grouped validation fold."
        )
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(
            PROJECT_ROOT
            / "artifacts/checkpoints/multitask/"
            "multitask_fold0_best.pt"
        ),
        help="Path to the trained multi-task checkpoint.",
    )

    parser.add_argument(
        "--train-csv",
        type=Path,
        default=PROJECT_ROOT / "data/raw/train.csv",
        help="Path to the training CSV used to construct validation folds.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Optional JSON output path. "
            "If omitted, a checkpoint-specific path is generated."
        ),
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default=None,
        help="Inference device. Defaults to checkpoint configuration.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    result = evaluate_checkpoint(
        args.checkpoint,
        args.train_csv,
        output_path=args.output,
        device_request=args.device,
    )

    print(json.dumps(result, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
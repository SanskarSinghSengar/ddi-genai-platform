"""Train grouped folds and save checkpoints, fitted preprocessing, and OOF predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import pickle
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from rdkit import rdBase
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.device import resolve_device  # noqa: E402
from ddi_platform.training.multitask import (  # noqa: E402
    MultiTaskDDIModel,
    MultiTaskTrainingConfig,
    fit_multitask_model,
)
from ddi_platform.training.multitask_data import (  # noqa: E402
    CLASS_NAMES,
    _load_training_rows,
    collate_multitask_records,
    prepare_multitask_data,
)
from ddi_platform.training.pharmacology_data import (  # noqa: E402
    PharmacologyConfig,
    PharmacologyDataAdapter,
)


# Values captured by the existing five fold checkpoints. Each fold's saved
# epoch is its best validation-loss epoch; configured training length is 5.
TRAINING_DEFAULTS: dict[str, Any] = {
    "epochs": 5,
    "batch_size": 8,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "seed": 42,
    "device": "cuda",
    "amp": True,
    "gradient_clip_norm": 1.0,
    "num_workers": 0,
    "severity_loss_weight": 1.0,
    "severity_class_weight_power": 1.25,
    "binary_loss_weight": 1.0,
    "prr_loss_weight": 1.0,
}
PHARMACOLOGY_CONFIG = PharmacologyConfig(projection_method="truncated_svd")
N_SPLITS = 5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metrics(y_severity: np.ndarray, severity_prob: np.ndarray,
             y_binary: np.ndarray, binary_prob: np.ndarray,
             y_prr: np.ndarray, prr_pred: np.ndarray,
             prr_mask: np.ndarray) -> dict[str, Any]:
    severity_pred = severity_prob.argmax(axis=1)
    binary_train_rate = float(y_binary.mean())
    thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)
    sweep = []
    for threshold in thresholds:
        prediction = binary_prob >= threshold
        sweep.append({
            "threshold": float(threshold),
            "micro_f1": float(f1_score(y_binary, prediction, average="micro", zero_division=0)),
            "precision": float(precision_score(y_binary, prediction, average="micro", zero_division=0)),
            "recall": float(recall_score(y_binary, prediction, average="micro", zero_division=0)),
            "predicted_positive_rate": float(prediction.mean()),
        })
    at_half = min(sweep, key=lambda row: abs(row["threshold"] - 0.5))
    prr_error = prr_pred[prr_mask].astype(np.float64) - y_prr[prr_mask].astype(np.float64)
    recalls = recall_score(
        y_severity, severity_pred, labels=range(len(CLASS_NAMES)),
        average=None, zero_division=0,
    )
    return {
        "severity_accuracy": float(accuracy_score(y_severity, severity_pred)),
        "severity_macro_f1": float(f1_score(
            y_severity, severity_pred, labels=range(len(CLASS_NAMES)),
            average="macro", zero_division=0,
        )),
        "severity_recall": {name: float(value) for name, value in zip(CLASS_NAMES, recalls)},
        "binary_micro_f1_at_0_5": at_half["micro_f1"],
        "binary_precision_at_0_5": at_half["precision"],
        "binary_recall_at_0_5": at_half["recall"],
        "binary_train_positive_rate": binary_train_rate,
        "binary_oof_positive_rate_at_0_5": at_half["predicted_positive_rate"],
        "prr_masked_rmse": float(np.sqrt(np.mean(prr_error ** 2))),
        "prr_valid_entries": int(prr_mask.sum()),
        "binary_valid_entries": int(y_binary.size),
        "threshold_sweep": sweep,
        "best_threshold_same_oof_exploratory": max(sweep, key=lambda row: row["micro_f1"]),
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _preflight_preprocessing() -> None:
    """Fail before creating run outputs if historical SVD is unusable here."""
    adapter = PharmacologyDataAdapter(PHARMACOLOGY_CONFIG)
    smoke_rows = [
        {
            "Indication_A": f"condition {index} common",
            "Indication_B": f"symptom {index} common",
        }
        for index in range(32)
    ]
    try:
        adapter._fit_text_field("preflight", "Indication_A", "Indication_B", smoke_rows, 4)
        features = adapter._text_features(
            "preflight",
            [row["Indication_A"] for row in smoke_rows],
            4,
        )
    except Exception as exc:
        raise RuntimeError(
            "Historical TruncatedSVD preprocessing failed its preflight; "
            "no training or run-directory creation was started."
        ) from exc
    if features.shape != (len(smoke_rows), 4) or not np.isfinite(features).all():
        raise RuntimeError("Historical TruncatedSVD preprocessing preflight returned invalid features")


def run(train_csv: Path, run_dir: Path, *, dry_run: bool = False) -> dict[str, Any] | None:
    train_csv = train_csv.resolve()
    run_dir = run_dir.resolve()
    if not train_csv.is_file():
        raise FileNotFoundError(train_csv)
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {run_dir}")

    resolved_device = resolve_device(TRAINING_DEFAULTS["device"])
    if resolved_device.type != "cuda":
        raise RuntimeError("The captured benchmark configuration requires CUDA")

    rows, binary_columns, prr_columns = _load_training_rows(train_csv)
    fold_rows = [3062, 2994, 3061, 3109, 3058]
    plan = {
        "experiment": "multimodal_multitask_grouped_5fold_repro",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(train_csv),
        "dataset_sha256": _sha256(train_csv),
        "training": {**TRAINING_DEFAULTS, "n_splits": N_SPLITS},
        "preprocessing": asdict(PHARMACOLOGY_CONFIG),
        "preprocessing_implementation": "TruncatedSVD, matching the archived 2026-10-04 benchmark code",
        "validation": {
            "grouping": "canonical unordered raw-SMILES pair",
            "seed": TRAINING_DEFAULTS["seed"],
            "n_splits": N_SPLITS,
            "expected_fold_rows": fold_rows,
        },
        "runtime": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "rdkit": rdBase.rdkitVersion,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(resolved_device),
        },
        "source_sha256": {
            "runner": _sha256(Path(__file__).resolve()),
            "training": _sha256(PROJECT_ROOT / "src/ddi_platform/training/multitask.py"),
            "data": _sha256(PROJECT_ROOT / "src/ddi_platform/training/multitask_data.py"),
            "pharmacology": _sha256(PROJECT_ROOT / "src/ddi_platform/training/pharmacology_data.py"),
        },
        "target_order": {"binary": list(binary_columns), "prr": list(prr_columns)},
        "outputs": {
            "folds": "fold_0/ through fold_4/ (model.pt, configuration.json, preprocessing_metadata.json, pharmacology_adapter.pkl, validation_metrics.json)",
            "oof_predictions": "oof_predictions.npz",
            "oof_metrics": "oof_metrics.json",
            "manifest": "run_manifest.json",
        },
    }
    if dry_run:
        print(json.dumps({"run_dir": str(run_dir), "plan": plan}, indent=2))
        return None

    # Verify the legacy preprocessing before creating any run artifacts.
    _preflight_preprocessing()

    # Establish row-index alignment before training and reserve a fresh output dir.
    run_dir.mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "run_manifest.json", plan)
    row_by_id = {str(row["Pair_ID"]): index for index, row in enumerate(rows)}
    row_fold = np.full(len(rows), -1, dtype=np.int8)
    severity_target = np.full(len(rows), -1, dtype=np.int64)
    severity_prob = np.full((len(rows), len(CLASS_NAMES)), np.nan, dtype=np.float32)
    binary_target = np.full((len(rows), len(binary_columns)), -1, dtype=np.int8)
    binary_prob = np.full((len(rows), len(binary_columns)), np.nan, dtype=np.float32)
    prr_target = np.full((len(rows), len(prr_columns)), np.nan, dtype=np.float32)
    prr_prediction = np.full_like(prr_target, np.nan)
    prr_mask = np.zeros_like(prr_target, dtype=bool)
    group_fold: dict[tuple[str, str], int] = {}
    fold_results: list[dict[str, Any]] = []

    for fold in range(N_SPLITS):
        fold_dir = run_dir / f"fold_{fold}"
        fold_dir.mkdir()
        train_config = MultiTaskTrainingConfig(
            **TRAINING_DEFAULTS,
            n_splits=N_SPLITS,
            validation_fold=fold,
        )
        prepared = prepare_multitask_data(
            train_csv,
            seed=train_config.seed,
            n_splits=N_SPLITS,
            validation_fold=fold,
            pharmacology_config=PHARMACOLOGY_CONFIG,
        )
        if len(prepared.validation) != fold_rows[fold]:
            raise ValueError(f"Unexpected row count in fold {fold}")
        if list(prepared.binary_target_columns) != list(binary_columns) or list(prepared.prr_target_columns) != list(prr_columns):
            raise ValueError("Target order changed while preparing folds")
        _write_json(fold_dir / "configuration.json", {
            "training": asdict(train_config),
            "pharmacology": asdict(PHARMACOLOGY_CONFIG),
            "validation_rows": len(prepared.validation),
        })
        _write_json(fold_dir / "preprocessing_metadata.json", {
            "method": "TruncatedSVD",
            "fit_scope": "training partition only",
            "config": asdict(PHARMACOLOGY_CONFIG),
            "adapter_file": "pharmacology_adapter.pkl",
        })

        checkpoint_path = fold_dir / "model.pt"
        fit_multitask_model(
            prepared,
            config=train_config,
            checkpoint_path=checkpoint_path,
            dataset_path=train_csv,
        )
        with (fold_dir / "pharmacology_adapter.pkl").open("wb") as handle:
            pickle.dump(prepared.pharmacology_adapter, handle, protocol=pickle.HIGHEST_PROTOCOL)

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = MultiTaskDDIModel(
            pharmacology_input_dim=prepared.pharmacology_adapter.config.input_dim,
            num_binary_targets=len(binary_columns),
            num_prr_targets=len(prr_columns),
        ).to(resolved_device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        loader = DataLoader(
            prepared.validation,
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_multitask_records,
            pin_memory=False,
        )
        records = prepared.validation.records
        offset = 0
        with torch.inference_mode():
            for cpu_batch in loader:
                batch = cpu_batch.to(resolved_device)
                with torch.autocast(device_type="cuda", enabled=True):
                    output = model(batch.graph_a, batch.pharmacology_a, batch.graph_b, batch.pharmacology_b)
                current = records[offset : offset + batch.size]
                offset += batch.size
                indices = np.asarray([row_by_id[item.pair_id] for item in current], dtype=np.int64)
                if np.any(row_fold[indices] != -1):
                    raise ValueError("A row received predictions from multiple validation folds")
                severity_prob[indices] = torch.softmax(output["severity_logits"].float(), dim=1).cpu().numpy()
                binary_prob[indices] = torch.sigmoid(output["binary_logits"].float()).cpu().numpy()
                prr_prediction[indices] = output["prr_values"].float().cpu().numpy()
                severity_target[indices] = batch.severity_targets.cpu().numpy()
                binary_target[indices] = batch.binary_targets.cpu().numpy().astype(np.int8)
                prr_target[indices] = batch.prr_targets.cpu().numpy()
                prr_mask[indices] = batch.prr_mask.cpu().numpy().astype(bool)
                row_fold[indices] = fold
                for item in current:
                    previous = group_fold.setdefault(item.pair_key, fold)
                    if previous != fold:
                        raise ValueError("An unordered drug pair crossed validation folds")
        if offset != len(prepared.validation):
            raise ValueError(f"Incomplete inference for fold {fold}")

        mask = row_fold == fold
        result = _metrics(
            severity_target[mask], severity_prob[mask],
            binary_target[mask], binary_prob[mask],
            prr_target[mask], prr_prediction[mask], prr_mask[mask],
        )
        result["fold"] = fold
        result["validation_rows"] = int(mask.sum())
        fold_results.append(result)
        _write_json(fold_dir / "validation_metrics.json", result)
        del model, loader, prepared
        torch.cuda.empty_cache()

    if np.any(row_fold < 0) or np.isnan(severity_prob).any() or np.isnan(binary_prob).any() or np.isnan(prr_prediction).any():
        raise ValueError("OOF output is incomplete")
    if len(group_fold) != 14784:
        raise ValueError("Unexpected unordered pair group count")
    np.savez_compressed(
        run_dir / "oof_predictions.npz",
        pair_ids=np.asarray([row["Pair_ID"] for row in rows]),
        fold=row_fold,
        severity_target=severity_target,
        severity_probabilities=severity_prob,
        binary_targets=binary_target,
        binary_probabilities=binary_prob,
        prr_targets=prr_target,
        prr_predictions=prr_prediction,
        prr_mask=prr_mask,
        binary_target_columns=np.asarray(binary_columns),
        prr_target_columns=np.asarray(prr_columns),
        severity_class_names=np.asarray(CLASS_NAMES),
    )
    pooled = _metrics(severity_target, severity_prob, binary_target, binary_prob, prr_target, prr_prediction, prr_mask)
    summary = {
        "split": {"type": "grouped_5_fold", "seed": train_config.seed, "rows": len(rows), "pair_groups": len(group_fold)},
        "pooled_oof": pooled,
        "folds": fold_results,
    }
    _write_json(run_dir / "oof_metrics.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=PROJECT_ROOT / "data/raw/train.csv")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/runs/multitask_5fold_svd_repro_20261013",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the exact plan without training or creating files.")
    args = parser.parse_args()
    result = run(args.train_csv, args.run_dir, dry_run=args.dry_run)
    if result is not None:
        print(json.dumps(result["pooled_oof"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

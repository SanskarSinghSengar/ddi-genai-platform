"""Nested grouped 5-fold run, up to 50 epochs with inner macro-F1 selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import subprocess
import sys
from dataclasses import asdict, replace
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

from ddi_platform.baseline.splitting import assign_pair_folds  # noqa: E402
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
from ddi_platform.training.pharmacology_data import PharmacologyConfig  # noqa: E402


TRAINING_DEFAULTS: dict[str, Any] = {
    "epochs": 50,
    "batch_size": 8,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "seed": 42,
    "device": "cuda",
    "amp": True,
    "gradient_clip_norm": 1.0,
    "num_workers": 0,
    "severity_loss_weight": 1.0,
    "severity_class_weight_power": 1.0,
    "binary_loss_weight": 1.0,
    "prr_loss_weight": 1.0,
    "checkpoint_selection_metric": "severity_macro_f1",
    "early_stopping_patience": 5,
    "early_stopping_min_delta": 0.001,
    "scheduler_name": "reduce_on_plateau",
    "scheduler_metric": "severity_macro_f1",
    "scheduler_mode": "max",
    "scheduler_factor": 0.5,
    "scheduler_patience": 2,
    "scheduler_threshold": 0.001,
    "scheduler_min_lr": 1e-5,
}
PHARMACOLOGY_CONFIG = PharmacologyConfig(projection_method="truncated_svd")
N_SPLITS = 5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _preflight_svd() -> None:
    adapter = __import__("ddi_platform.training.pharmacology_data", fromlist=["PharmacologyDataAdapter"]).PharmacologyDataAdapter(PHARMACOLOGY_CONFIG)
    rows = [{"Indication_A": f"condition {i} common", "Indication_B": f"response {i} common"} for i in range(32)]
    adapter._fit_text_field("preflight", "Indication_A", "Indication_B", rows, 4)
    features = adapter._text_features("preflight", [row["Indication_A"] for row in rows], 4)
    if features.shape != (32, 4) or not np.isfinite(features).all():
        raise RuntimeError("Training-only TruncatedSVD preflight returned invalid features")


def _metrics(
    y_severity: np.ndarray,
    severity_prob: np.ndarray,
    y_binary: np.ndarray,
    binary_prob: np.ndarray,
    y_prr: np.ndarray,
    prr_pred: np.ndarray,
    prr_mask: np.ndarray,
) -> dict[str, Any]:
    severity_pred = severity_prob.argmax(axis=1)
    labels = list(range(len(CLASS_NAMES)))
    per_class_p = precision_score(y_severity, severity_pred, labels=labels, average=None, zero_division=0)
    per_class_r = recall_score(y_severity, severity_pred, labels=labels, average=None, zero_division=0)
    per_class_f = f1_score(y_severity, severity_pred, labels=labels, average=None, zero_division=0)
    prr_error = prr_pred[prr_mask].astype(np.float64) - y_prr[prr_mask].astype(np.float64)
    return {
        "severity_accuracy": float(accuracy_score(y_severity, severity_pred)),
        "severity_macro_f1": float(f1_score(y_severity, severity_pred, labels=labels, average="macro", zero_division=0)),
        "severity_per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f)}
            for name, p, r, f in zip(CLASS_NAMES, per_class_p, per_class_r, per_class_f, strict=True)
        },
        "severity_recall": {name: float(value) for name, value in zip(CLASS_NAMES, per_class_r, strict=True)},
        "binary_micro_f1_at_0_5": float(f1_score(y_binary, binary_prob >= 0.5, average="micro", zero_division=0)),
        "prr_masked_rmse": float(np.sqrt(np.mean(prr_error ** 2))) if prr_error.size else None,
        "prr_valid_entries": int(prr_mask.sum()),
        "binary_valid_entries": int(y_binary.size),
    }


def _plan(train_csv: Path, run_dir: Path, rows: list[dict[str, str]], binary: list[str], prr: list[str]) -> dict[str, Any]:
    device = resolve_device(TRAINING_DEFAULTS["device"])
    if device.type != "cuda":
        raise RuntimeError("The captured training configuration requires CUDA")
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=False, timeout=2,
        ).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        revision = None
    return {
        "experiment": "multitask_grouped_5fold_nested_longer_50ep",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(train_csv.resolve()),
        "dataset_sha256": _sha256(train_csv),
        "training": {**TRAINING_DEFAULTS, "n_splits": N_SPLITS},
        "selection_protocol": {
            "inner_split": "target-blind canonical unordered raw-SMILES group hash, same seed 42",
            "inner_validation_fold_for_outer_fold": "(outer_fold + 1) % 5",
            "checkpoint_metric": "inner-validation severity macro-F1, maximize",
            "early_stopping": "inner-validation severity macro-F1; max 50 epochs; patience 5 epochs; min_delta 0.001",
            "scheduler": "ReduceLROnPlateau on inner-validation severity macro-F1; mode=max; factor=0.5; patience=2; threshold=0.001 absolute; min_lr=1e-5",
            "outer_validation_use": "final OOF scoring only; never used for scheduler, stopping, or checkpoint selection",
            "refit": "fresh model on all outer-training rows for selected epoch count, replaying inner-selected LR schedule",
        },
        "preprocessing": asdict(PHARMACOLOGY_CONFIG),
        "preprocessing_fit_scope": "inner selection adapter on inner-training rows; final adapter on complete outer-training rows; neither sees outer validation",
        "validation": {
            "type": "nested grouped 5-fold OOF",
            "grouping": "canonical unordered raw-SMILES pair",
            "seed": TRAINING_DEFAULTS["seed"],
            "n_splits": N_SPLITS,
            "rows": len(rows),
            "expected_outer_fold_rows": [3062, 2994, 3061, 3109, 3058],
        },
        "runtime": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "rdkit": rdBase.rdkitVersion,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(device),
        },
        "git_commit": revision,
        "outputs": [
            "fold_i/model.pt", "fold_i/selection_model.pt",
            "fold_i/configuration.json", "fold_i/training_history.json",
            "fold_i/validation_metrics.json", "fold_i/pharmacology_adapter.pkl",
            "fold_i/selection_pharmacology_adapter.pkl", "oof_predictions.npz", "oof_metrics.json",
        ],
        "target_order": {"binary": binary, "prr": prr},
        "max_compute": {
            "selection_epochs": TRAINING_DEFAULTS["epochs"] * N_SPLITS,
            "outer_refit_epochs": TRAINING_DEFAULTS["epochs"] * N_SPLITS,
            "maximum_fold_epoch_runs": 2 * TRAINING_DEFAULTS["epochs"] * N_SPLITS,
            "note": "Early stopping and selected-epoch refit reduce this maximum; selection uses about 60% and refit about 80% of rows per epoch.",
        },
    }


def run(train_csv: Path, run_dir: Path, *, dry_run: bool = False) -> dict[str, Any] | None:
    train_csv = train_csv.resolve()
    run_dir = run_dir.resolve()
    if not train_csv.is_file():
        raise FileNotFoundError(train_csv)
    if run_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {run_dir}")
    rows, binary_columns, prr_columns = _load_training_rows(train_csv)
    plan = _plan(train_csv, run_dir, rows, binary_columns, prr_columns)
    if dry_run:
        print(json.dumps({"run_dir": str(run_dir), "plan": plan}, indent=2))
        return None
    _preflight_svd()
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
        outer_config = MultiTaskTrainingConfig(
            **TRAINING_DEFAULTS, n_splits=N_SPLITS, validation_fold=fold,
        )
        outer = prepare_multitask_data(
            train_csv, seed=outer_config.seed, n_splits=N_SPLITS,
            validation_fold=fold, pharmacology_config=PHARMACOLOGY_CONFIG,
        )
        if len(outer.validation) != [3062, 2994, 3061, 3109, 3058][fold]:
            raise ValueError(f"Unexpected validation row count in outer fold {fold}")
        inner_val_fold = (fold + 1) % N_SPLITS
        outer_train_rows = [rows[index] for index in outer.train_indices]
        inner_assignment = assign_pair_folds(
            [row["SMILES_A"] for row in outer_train_rows],
            [row["SMILES_B"] for row in outer_train_rows],
            seed=outer_config.seed, n_splits=N_SPLITS,
        )
        inner_train_indices = tuple(
            index for index, assignment in zip(outer.train_indices, inner_assignment, strict=True)
            if int(assignment) != inner_val_fold
        )
        inner_validation_indices = tuple(
            index for index, assignment in zip(outer.train_indices, inner_assignment, strict=True)
            if int(assignment) == inner_val_fold
        )
        outer_train_set = set(outer.train_indices)
        outer_validation_set = set(outer.validation_indices)
        if set(inner_train_indices) | set(inner_validation_indices) != outer_train_set:
            raise ValueError("Inner split does not partition exactly the outer training rows")
        if set(inner_train_indices) & outer_validation_set or set(inner_validation_indices) & outer_validation_set:
            raise ValueError("Outer validation rows entered inner training or selection")
        inner = prepare_multitask_data(
            train_csv, seed=outer_config.seed, n_splits=N_SPLITS,
            validation_fold=inner_val_fold, pharmacology_config=PHARMACOLOGY_CONFIG,
            explicit_train_indices=inner_train_indices,
            explicit_validation_indices=inner_validation_indices,
        )
        selection_config = replace(outer_config, validation_fold=inner_val_fold)
        selection_checkpoint = fold_dir / "selection_model.pt"
        selection = fit_multitask_model(
            inner, config=selection_config, checkpoint_path=selection_checkpoint,
            dataset_path=train_csv,
        )
        best_epoch = selection["best_epoch"]
        selected_lr = selection["learning_rates"]
        if best_epoch is None or len(selected_lr) != best_epoch:
            raise RuntimeError(f"Inner selection did not produce a complete best-epoch schedule for fold {fold}")

        refit_config = replace(
            outer_config,
            epochs=best_epoch,
            scheduler_name="none",
            early_stopping_patience=None,
        )
        checkpoint_configuration = {
            "experiment_training": asdict(outer_config),
            "refit_epochs": best_epoch,
            "refit_scheduler": "replay the inner-selected learning-rate sequence",
            "checkpoint_metric": "inner-validation severity_macro_f1",
        }
        checkpoint_path = fold_dir / "model.pt"
        refit = fit_multitask_model(
            outer, config=refit_config, checkpoint_path=checkpoint_path,
            dataset_path=train_csv, checkpoint_selection=False,
            fixed_learning_rates=selected_lr,
            checkpoint_configuration=checkpoint_configuration,
            checkpoint_metadata={
                "outer_fold": fold,
                "inner_validation_fold": inner_val_fold,
                "inner_selection_best_epoch": best_epoch,
                "inner_selection_best_severity_macro_f1": selection["best_selection_value"],
                "refit_learning_rates": selected_lr,
            },
        )

        with (fold_dir / "pharmacology_adapter.pkl").open("wb") as handle:
            pickle.dump(outer.pharmacology_adapter, handle, protocol=pickle.HIGHEST_PROTOCOL)
        with (fold_dir / "selection_pharmacology_adapter.pkl").open("wb") as handle:
            pickle.dump(inner.pharmacology_adapter, handle, protocol=pickle.HIGHEST_PROTOCOL)
        _write_json(fold_dir / "configuration.json", {
            "outer_training": asdict(outer_config),
            "selection_training": asdict(selection_config),
            "refit_training": asdict(refit_config),
            "selection_metric": "inner-validation severity macro-F1 (maximize)",
            "inner_validation_fold": inner_val_fold,
            "outer_training_rows": len(outer.train),
            "outer_validation_rows": len(outer.validation),
            "inner_training_rows": len(inner.train),
            "inner_validation_rows": len(inner.validation),
            "selected_epoch": best_epoch,
        })
        _write_json(fold_dir / "preprocessing_metadata.json", {
            "method": "TruncatedSVD",
            "outer_adapter_fit_scope": "complete outer training partition only",
            "selection_adapter_fit_scope": "inner training partition only",
            "outer_adapter_file": "pharmacology_adapter.pkl",
            "selection_adapter_file": "selection_pharmacology_adapter.pkl",
            "config": asdict(PHARMACOLOGY_CONFIG),
        })
        _write_json(fold_dir / "training_history.json", {
            "selection": selection["history"],
            "selection_best_epoch": best_epoch,
            "selection_best_severity_macro_f1": selection["best_selection_value"],
            "selection_stop_reason": selection["early_stop_reason"],
            "selected_learning_rate_schedule": selected_lr,
            "outer_refit": refit["history"],
            "outer_refit_checkpoint_selection": "fixed selected epoch; outer validation metrics are reporting-only",
        })

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = MultiTaskDDIModel(
            pharmacology_input_dim=outer.pharmacology_adapter.config.input_dim,
            num_binary_targets=len(binary_columns),
            num_prr_targets=len(prr_columns),
        ).to(resolve_device(outer_config.device))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        loader = DataLoader(
            outer.validation, batch_size=outer_config.batch_size, shuffle=False,
            num_workers=0, collate_fn=collate_multitask_records, pin_memory=False,
        )
        records = outer.validation.records
        offset = 0
        with torch.inference_mode():
            for cpu_batch in loader:
                batch = cpu_batch.to(resolve_device(outer_config.device))
                with torch.autocast(device_type="cuda", enabled=True):
                    output = model(batch.graph_a, batch.pharmacology_a, batch.graph_b, batch.pharmacology_b)
                current = records[offset:offset + batch.size]
                offset += batch.size
                indices = np.asarray([row_by_id[item.pair_id] for item in current], dtype=np.int64)
                if np.any(row_fold[indices] != -1):
                    raise ValueError("A row received predictions from multiple outer folds")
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
                        raise ValueError("An unordered drug pair crossed outer validation folds")
        if offset != len(outer.validation):
            raise ValueError(f"Incomplete outer inference for fold {fold}")
        mask = row_fold == fold
        fold_metric = _metrics(
            severity_target[mask], severity_prob[mask], binary_target[mask], binary_prob[mask],
            prr_target[mask], prr_prediction[mask], prr_mask[mask],
        )
        fold_metric.update({
            "fold": fold,
            "validation_rows": int(mask.sum()),
            "inner_selection_best_epoch": best_epoch,
            "inner_selection_best_severity_macro_f1": selection["best_selection_value"],
        })
        fold_results.append(fold_metric)
        _write_json(fold_dir / "validation_metrics.json", fold_metric)
        del model, loader, outer, inner
        torch.cuda.empty_cache()
        print(f"Completed outer fold {fold}: epoch={best_epoch}, macro-F1={fold_metric['severity_macro_f1']:.4f}")

    if np.any(row_fold < 0) or np.isnan(severity_prob).any() or np.isnan(binary_prob).any() or np.isnan(prr_prediction).any():
        raise ValueError("OOF output is incomplete")
    if len(group_fold) != 14784:
        raise ValueError("Unexpected unordered pair group count")
    np.savez_compressed(
        run_dir / "oof_predictions.npz",
        pair_ids=np.asarray([row["Pair_ID"] for row in rows]),
        fold=row_fold, severity_target=severity_target,
        severity_probabilities=severity_prob, binary_targets=binary_target,
        binary_probabilities=binary_prob, prr_targets=prr_target,
        prr_predictions=prr_prediction, prr_mask=prr_mask,
        binary_target_columns=np.asarray(binary_columns), prr_target_columns=np.asarray(prr_columns),
        severity_class_names=np.asarray(CLASS_NAMES),
    )
    pooled = _metrics(severity_target, severity_prob, binary_target, binary_prob, prr_target, prr_prediction, prr_mask)
    summary = {
        "split": {"type": "nested_grouped_5_fold_oof", "seed": outer_config.seed, "rows": len(rows), "pair_groups": len(group_fold)},
        "pooled_oof": pooled,
        "folds": fold_results,
    }
    _write_json(run_dir / "oof_metrics.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=PROJECT_ROOT / "data/raw/train.csv")
    parser.add_argument(
        "--run-dir", type=Path,
        default=PROJECT_ROOT / "artifacts/runs/multitask_5fold_longer_50ep_20261014",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = run(args.train_csv, args.run_dir, dry_run=args.dry_run)
    if result is not None:
        print(json.dumps(result["pooled_oof"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

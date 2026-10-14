"""Run and record exactly one configured pair-grouped validation fold."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import scipy
import sklearn
from scipy import sparse
from .config import BaselineConfig, PROJECT_ROOT
from .data import DDIDataset, load_training_csv
from .features import PairFeatureBuilder
from .metrics import (
    local_composite_score,
    masked_prr_metrics,
    pair_row_weights,
    severity_macro_f1,
    side_effect_micro_f1,
)
from .models import ClassicalBaseline
from .splitting import assign_pair_folds, canonical_pair_key


logger = logging.getLogger(__name__)


def _memory_snapshot() -> dict[str, int] | None:
    """Return process memory using only the standard library where supported."""
    if os.name == "nt":
        try:
            import ctypes

            class ProcessMemoryCountersEx(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                    ("PrivateUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCountersEx()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            process = kernel32.GetCurrentProcess()
            get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_memory_info.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ProcessMemoryCountersEx),
                ctypes.c_ulong,
            ]
            get_memory_info.restype = ctypes.c_int
            ok = get_memory_info(process, ctypes.byref(counters), counters.cb)
            if ok:
                return {
                    "working_set_bytes": int(counters.WorkingSetSize),
                    "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
                    "private_bytes": int(counters.PrivateUsage),
                }
        except (AttributeError, OSError, TypeError, ValueError, ctypes.ArgumentError):
            return None
        return None

    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux reports KiB; macOS reports bytes.
        if platform.system() != "Darwin":
            peak *= 1024
        return {"peak_rss_bytes": peak}
    except (ImportError, OSError, AttributeError):
        return None


def _csr_storage_bytes(matrix: sparse.csr_matrix) -> int:
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def _log_stage(name: str, seconds: float, **details: Any) -> None:
    logger.info(
        "Stage complete: name=%s seconds=%.2f memory=%s details=%s",
        name,
        seconds,
        _memory_snapshot(),
        details,
    )


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _optional_torch_metadata() -> dict[str, Any]:
    """Record the established runtime without making PyTorch a baseline dependency."""
    try:
        torch_version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return {"torch_version": None, "cuda_available": None, "gpu_name": None}
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
        return {
            "torch_version": torch_version,
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
        }
    except Exception as exc:  # Metadata failure must not block this CPU classical model.
        return {
            "torch_version": torch_version,
            "cuda_available": None,
            "gpu_name": None,
            "diagnostic_error": type(exc).__name__,
        }


def _class_distribution(values: np.ndarray) -> dict[str, int]:
    labels, counts = np.unique(values, return_counts=True)
    return {str(label): int(count) for label, count in zip(labels, counts, strict=True)}


def _safe_config_dict(config: BaselineConfig) -> dict[str, Any]:
    result = asdict(config)
    result["train_csv"] = str(config.train_csv)
    result["output_dir"] = str(config.output_dir)
    return result


def run_one_fold(config: BaselineConfig) -> dict[str, Any]:
    """Fit on all non-validation folds and evaluate one selected fold only."""
    started = perf_counter()
    dataset: DDIDataset = load_training_csv(config.train_csv)
    load_seconds = perf_counter() - started
    _log_stage("csv_load", load_seconds, rows=dataset.row_count, columns=len(dataset.schema.columns))
    schema = dataset.schema
    if schema.unpaired_feature_columns:
        logger.warning("Ignoring non-paired input columns: %s", schema.unpaired_feature_columns)

    stage_started = perf_counter()
    folds = assign_pair_folds(
        dataset.smiles_a,
        dataset.smiles_b,
        seed=config.seed,
        n_splits=config.n_splits,
    )
    train_indices = np.flatnonzero(folds != config.validation_fold)
    validation_indices = np.flatnonzero(folds == config.validation_fold)
    if train_indices.size == 0 or validation_indices.size == 0:
        raise ValueError("Selected fold produced an empty training or validation partition")

    train_groups = {
        canonical_pair_key(str(dataset.smiles_a[index]), str(dataset.smiles_b[index]))
        for index in train_indices
    }
    validation_groups = {
        canonical_pair_key(str(dataset.smiles_a[index]), str(dataset.smiles_b[index]))
        for index in validation_indices
    }
    if train_groups & validation_groups:
        raise RuntimeError("Unordered-pair leakage detected across the selected fold")
    split_seconds = perf_counter() - stage_started
    _log_stage(
        "pair_grouped_split",
        split_seconds,
        train_rows=int(train_indices.size),
        validation_rows=int(validation_indices.size),
        train_groups=len(train_groups),
        validation_groups=len(validation_groups),
    )

    logger.info(
        "Loaded training data: rows=%d columns=%d binary_targets=%d prr_targets=%d severity_classes=%s",
        dataset.row_count,
        len(schema.columns),
        len(schema.binary_targets),
        len(schema.prr_targets),
        sorted(np.unique(dataset.severity).tolist()),
    )
    logger.info(
        "Training target supports: severity=%s binary_positive=%s prr_positive=%s",
        _class_distribution(dataset.severity[train_indices]),
        {
            name: int(dataset.binary_targets[train_indices, index].sum())
            for index, name in enumerate(schema.binary_targets)
        },
        {
            name: int((dataset.prr_targets[train_indices, index] > 0).sum())
            for index, name in enumerate(schema.prr_targets)
        },
    )
    logger.info(
        "Selected pair-grouped fold: algorithm=%s seed=%d fold=%d/%d train_rows=%d validation_rows=%d train_groups=%d validation_groups=%d",
        "ddi-pair-fold-v1",
        config.seed,
        config.validation_fold,
        config.n_splits,
        train_indices.size,
        validation_indices.size,
        len(train_groups),
        len(validation_groups),
    )

    feature_fit_started = perf_counter()
    builder = PairFeatureBuilder(config.feature).fit(dataset, train_indices)
    feature_fit_seconds = perf_counter() - feature_fit_started
    _log_stage(
        "tfidf_fit",
        feature_fit_seconds,
        vocabulary_dimensions=builder.text_dimension,
        ngram_range=(config.feature.ngram_min, config.feature.ngram_max),
        max_features=config.feature.max_features,
    )
    transform_started = perf_counter()
    x_train = builder.transform(dataset, train_indices)
    train_transform_seconds = perf_counter() - transform_started
    _log_stage(
        "train_feature_transform",
        train_transform_seconds,
        shape=x_train.shape,
        nnz=x_train.nnz,
        csr_bytes=_csr_storage_bytes(x_train),
    )
    transform_started = perf_counter()
    x_validation = builder.transform(dataset, validation_indices)
    validation_transform_seconds = perf_counter() - transform_started
    _log_stage(
        "validation_feature_transform",
        validation_transform_seconds,
        shape=x_validation.shape,
        nnz=x_validation.nnz,
        csr_bytes=_csr_storage_bytes(x_validation),
    )
    logger.info(
        "Built sparse pair features: vocabulary_dimensions=%d missing_fields=%d output_dimensions=%d train_shape=%s validation_shape=%s train_nnz=%d validation_nnz=%d train_csr_bytes=%d validation_csr_bytes=%d",
        builder.text_dimension,
        builder.field_count,
        builder.output_dimension,
        x_train.shape,
        x_validation.shape,
        x_train.nnz,
        x_validation.nnz,
        _csr_storage_bytes(x_train),
        _csr_storage_bytes(x_validation),
    )

    model_started = perf_counter()
    model = ClassicalBaseline().fit(
        x_train,
        dataset.severity[train_indices],
        dataset.binary_targets[train_indices],
        dataset.prr_targets[train_indices],
        binary_columns=schema.binary_targets,
        prr_columns=schema.prr_targets,
        c=config.logistic_c,
        ridge_alpha=config.ridge_alpha,
        max_iter=config.max_iter,
        logistic_tolerance=config.logistic_tolerance,
        ridge_max_iter=config.ridge_max_iter,
        ridge_tolerance=config.ridge_tolerance,
        seed=config.seed,
    )
    model_fit_seconds = perf_counter() - model_started
    _log_stage(
        "all_model_fits",
        model_fit_seconds,
        severity_seconds=model.severity_fit_seconds,
        binary_seconds=model.binary_fit_seconds,
        prr_seconds=model.prr_fit_seconds,
        feature_shape=x_train.shape,
        feature_nnz=x_train.nnz,
    )
    skipped_binary = [
        name for name, state in model.target_status["binary"].items() if state["status"] != "fitted"
    ]
    skipped_prr = [
        name for name, state in model.target_status["prr"].items() if state["status"] == "no_positive_training_targets"
    ]
    low_support_prr = [
        name for name, state in model.target_status["prr"].items() if state["status"] == "fitted_low_support"
    ]
    logger.info("Target models fitted: binary=%d prr=%d", len(model.binary_models), len(model.prr_models))
    logger.info("Binary targets with constant support: %s", skipped_binary)
    logger.info("PRR targets without positive training support: %s", skipped_prr)
    logger.info("PRR targets fitted with one positive observation: %s", low_support_prr)

    prediction_started = perf_counter()
    predictions = model.predict(x_validation)
    prediction_seconds = perf_counter() - prediction_started
    y_severity = dataset.severity[validation_indices]
    y_binary = dataset.binary_targets[validation_indices]
    y_prr = dataset.prr_targets[validation_indices]
    standard_pair_weights = pair_row_weights(
        [canonical_pair_key(str(dataset.smiles_a[i]), str(dataset.smiles_b[i])) for i in validation_indices]
    )

    severity_score = severity_macro_f1(y_severity, predictions["severity_labels"])
    side_score = side_effect_micro_f1(y_binary, predictions["binary_probabilities"], threshold=0.5)
    prr_score = masked_prr_metrics(y_prr, predictions["prr_values"])
    pair_balanced = {
        "severity_macro_f1": severity_macro_f1(
            y_severity, predictions["severity_labels"], sample_weight=standard_pair_weights
        ),
        "side_effect_micro_f1": side_effect_micro_f1(
            y_binary,
            predictions["binary_probabilities"],
            threshold=0.5,
            row_weight=standard_pair_weights,
        ),
        "prr": masked_prr_metrics(
            y_prr, predictions["prr_values"], row_weight=standard_pair_weights
        ),
    }
    metrics = {
        "local_metrics": {
            "severity_macro_f1": severity_score,
            "severity_class_support": _class_distribution(y_severity),
            "side_effect_micro_f1_threshold_0_5": side_score,
            "side_effect_positive_support_by_target": {
                name: int(y_binary[:, index].sum())
                for index, name in enumerate(schema.binary_targets)
            },
            "prr": prr_score,
            "prr_metric_status": "local masked RMSE; verify exact official evaluator semantics before official-score claims",
        },
        "pair_balanced_diagnostics": pair_balanced,
        "competition_style_composite": local_composite_score(
            {
                "severity_macro_f1": severity_score,
                "side_effect_micro_f1": side_score,
                "prr_inverse_rmse": float(prr_score["inverse_rmse"] or 0.0),
            }
        ),
    }
    evaluation_seconds = perf_counter() - prediction_started
    _log_stage(
        "prediction_and_metrics",
        evaluation_seconds,
        validation_rows=int(validation_indices.size),
        metric_names=("severity_macro_f1", "side_effect_micro_f1", "masked_prr_rmse"),
        prediction_seconds=prediction_seconds,
    )

    timestamp = datetime.now(timezone.utc).isoformat()
    config_json = json.dumps(_safe_config_dict(config), sort_keys=True, default=str)
    metadata: dict[str, Any] = {
        "created_utc": timestamp,
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "runtime": _optional_torch_metadata(),
        "configuration": _safe_config_dict(config),
        "configuration_sha256": hashlib.sha256(config_json.encode("utf-8")).hexdigest(),
        "estimators": {
            "severity": {
                "class": "sklearn.linear_model.LogisticRegression",
                "solver": "saga",
                "C": config.logistic_c,
                "max_iter": config.max_iter,
                "tol": config.logistic_tolerance,
                "class_weight": "balanced",
                "random_state": config.seed,
            },
            "side_effect": {
                "class": "sklearn.linear_model.LogisticRegression",
                "solver": "saga",
                "C": config.logistic_c,
                "max_iter": config.max_iter,
                "tol": config.logistic_tolerance,
                "class_weight": "balanced",
                "random_state": config.seed,
            },
            "prr": {
                "class": "sklearn.linear_model.Ridge",
                "solver": "lsqr",
                "alpha": config.ridge_alpha,
                "max_iter": config.ridge_max_iter,
                "tol": config.ridge_tolerance,
                "training_mask": "target > 0",
            },
        },
        "stage_seconds": {
            "csv_load": load_seconds,
            "pair_grouped_split": split_seconds,
            "tfidf_fit": feature_fit_seconds,
            "train_feature_transform": train_transform_seconds,
            "validation_feature_transform": validation_transform_seconds,
            "model_fits": model_fit_seconds,
            "severity_fit": model.severity_fit_seconds,
            "binary_fits": model.binary_fit_seconds,
            "prr_fits": model.prr_fit_seconds,
            "prediction_and_metrics": evaluation_seconds,
        },
        "dataset": {
            "path": str(dataset.path),
            "sha256": dataset.raw_sha256,
            "rows": dataset.row_count,
            "columns": list(schema.columns),
            "pair_id_order_sha256": hashlib.sha256(
                "\n".join(str(item) for item in dataset.pair_ids).encode("utf-8")
            ).hexdigest(),
        },
        "validation": {
            "algorithm": "ddi-pair-fold-v1",
            "seed": config.seed,
            "fold_count": config.n_splits,
            "validation_fold": config.validation_fold,
            "train_rows": int(train_indices.size),
            "validation_rows": int(validation_indices.size),
            "train_pair_groups": len(train_groups),
            "validation_pair_groups": len(validation_groups),
            "pair_key_disjoint": True,
        },
        "targets": {
            "severity_classes_in_training_partition": sorted(np.unique(dataset.severity[train_indices]).tolist()),
            "binary_columns": list(schema.binary_targets),
            "prr_columns": list(schema.prr_targets),
            "target_model_status": model.target_status,
        },
        "features": {
            "representation": "shared side-level character TF-IDF, fused as sum/absolute-difference/product plus symmetric missingness indicators",
            "vocabulary_dimensions": builder.text_dimension,
            "pair_feature_dimensions": builder.output_dimension,
            "train_nonzero_count": int(x_train.nnz),
            "validation_nonzero_count": int(x_validation.nnz),
            "train_csr_storage_bytes": _csr_storage_bytes(x_train),
            "validation_csr_storage_bytes": _csr_storage_bytes(x_validation),
            "fit_on_training_partition_only": True,
        },
    }

    artifact_started = perf_counter()
    fold_dir = config.output_dir / f"fold_{config.validation_fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    (fold_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (fold_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    fold_manifest = {
        "algorithm": "ddi-pair-fold-v1",
        "seed": config.seed,
        "n_splits": config.n_splits,
        "pair_id_to_fold": {str(pair_id): int(fold) for pair_id, fold in zip(dataset.pair_ids, folds, strict=True)},
    }
    (fold_dir / "fold_manifest.json").write_text(
        json.dumps(fold_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    try:
        import joblib

        joblib.dump({"feature_builder": builder, "model": model}, fold_dir / "baseline.joblib")
    except Exception:
        logger.exception("Could not persist fitted baseline objects")
        raise
    _log_stage(
        "artifact_serialization",
        perf_counter() - artifact_started,
        artifact_dir=str(fold_dir),
        memory=_memory_snapshot(),
    )

    logger.info(
        "Completed one baseline fold: severity_macro_f1=%.5f side_effect_micro_f1=%.5f masked_prr_rmse=%s artifact_dir=%s",
        severity_score,
        side_score,
        prr_score["masked_rmse"],
        fold_dir,
    )
    return {"metrics": metrics, "metadata": metadata, "artifact_dir": str(fold_dir)}

"""Single-fold training pipeline for the three observed severity classes."""

from __future__ import annotations

import json
import logging
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from ddi_platform.device import get_device_info, resolve_device
from ddi_platform.molecular.severity import DDISeverityModel
from ddi_platform.training.losses import build_severity_criterion
from ddi_platform.training.severity_data import (
    CLASS_NAMES,
    CLASS_TO_ID,
    PairGraphDataset,
    SeverityRecord,
    build_graph_cache,
    class_counts,
    collate_graph_pairs,
    grouped_fold_indices,
    load_severity_records,
)

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _git_commit_hash() -> str | None:
    """Return the current repository commit when Git metadata is available."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


@dataclass(frozen=True)
class SeverityTrainingConfig:
    epochs: int = 5
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "auto"
    amp: bool = True
    loss: str = "weighted_ce"
    focal_gamma: float = 2.0
    num_workers: int = 0
    gradient_clip_norm: float = 1.0

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("learning_rate must be positive and weight_decay nonnegative")
        if self.num_workers < 0 or self.gradient_clip_norm <= 0.0:
            raise ValueError("num_workers must be nonnegative and gradient clip positive")
        if self.loss not in {"weighted_ce", "focal"}:
            raise ValueError("loss must be 'weighted_ce' or 'focal'")
        if self.focal_gamma < 0.0 or not np.isfinite(self.focal_gamma):
            raise ValueError("focal_gamma must be finite and nonnegative")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_class_weights(
    training_targets: Sequence[int] | Tensor,
    *,
    num_classes: int = len(CLASS_NAMES),
) -> tuple[Tensor, Tensor]:
    """Compute inverse-frequency weights from training-fold targets only.

    For class ``c``, weight is ``N_train / (num_classes * count_c)``. Missing
    classes are rejected so a supposedly three-class training run cannot
    silently proceed without examples for one of its outputs.
    """
    targets = torch.as_tensor(training_targets, dtype=torch.long, device="cpu")
    if targets.ndim != 1 or targets.numel() == 0:
        raise ValueError("training_targets must be a nonempty one-dimensional sequence")
    counts = torch.bincount(targets, minlength=num_classes)
    if counts.numel() != num_classes or torch.any(counts == 0):
        raise ValueError(
            f"Every observed class must occur in training data; counts={counts.tolist()}"
        )
    weights = targets.numel() / (num_classes * counts.to(torch.float32))
    return weights, counts


def _worker_seed(worker_id: int, *, base_seed: int) -> None:
    worker_seed = (base_seed + worker_id) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _make_loader(
    dataset: PairGraphDataset,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_graph_pairs,
        generator=generator,
        worker_init_fn=partial(_worker_seed, base_seed=seed) if num_workers else None,
        pin_memory=False,
    )


def _evaluate(
    model: DDISeverityModel,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    losses = 0.0
    targets: list[Tensor] = []
    predictions: list[Tensor] = []
    row_count = 0
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                logits = model(batch.graph_a, batch.graph_b)
                loss = criterion(logits, batch.targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Validation loss became non-finite")
            size = int(batch.targets.shape[0])
            losses += float(loss.item()) * size
            row_count += size
            targets.append(batch.targets.cpu())
            predictions.append(logits.argmax(dim=1).cpu())

    y_true = torch.cat(targets).numpy()
    y_pred = torch.cat(predictions).numpy()
    labels = list(range(len(CLASS_NAMES)))
    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "loss": losses / row_count,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(per_class_f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def fit_severity_model(
    training_records: Sequence[SeverityRecord],
    validation_records: Sequence[SeverityRecord],
    *,
    config: SeverityTrainingConfig,
    fold: int,
    checkpoint_path: str | Path,
    result_path: str | Path,
) -> dict[str, Any]:
    """Fit one split, checkpointing the epoch with best validation macro F1."""
    if not training_records or not validation_records:
        raise ValueError("Training and validation records must both be nonempty")
    train_groups = {record.pair_key for record in training_records}
    validation_groups = {record.pair_key for record in validation_records}
    overlap = train_groups.intersection(validation_groups)
    if overlap:
        raise ValueError(f"Unordered pair leakage between train/validation: {len(overlap)} groups")

    seed_everything(config.seed)
    device = resolve_device(config.device)
    use_amp = bool(config.amp and device.type == "cuda")
    LOGGER.info("Device=%s AMP=%s device_info=%s", device, use_amp, get_device_info())

    selected_records = list(training_records) + list(validation_records)
    graph_cache = build_graph_cache(selected_records)
    train_dataset = PairGraphDataset(training_records, graph_cache)
    validation_dataset = PairGraphDataset(validation_records, graph_cache)
    train_loader = _make_loader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        seed=config.seed,
        num_workers=config.num_workers,
    )
    validation_loader = _make_loader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        seed=config.seed,
        num_workers=config.num_workers,
    )

    targets = torch.tensor([record.target for record in training_records], dtype=torch.long)
    class_weights, train_class_counts = compute_class_weights(targets)
    class_weights = class_weights.to(device)
    train_counts = {name: int(train_class_counts[index]) for index, name in enumerate(CLASS_NAMES)}
    validation_counts = class_counts(validation_records)

    model = DDISeverityModel().to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    criterion = build_severity_criterion(
        config.loss,
        class_weights,
        focal_gamma=config.focal_gamma,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    checkpoint = Path(checkpoint_path)
    result_file = Path(result_path)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    result_file.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "Fold %d: train_rows=%d validation_rows=%d train_groups=%d validation_groups=%d "
        "unique_smiles=%d parameters=%d train_class_counts=%s validation_class_counts=%s "
        "class_weights=%s batch_size=%d",
        fold,
        len(training_records),
        len(validation_records),
        len(train_groups),
        len(validation_groups),
        len(graph_cache),
        parameter_count,
        train_counts,
        validation_counts,
        class_weights.detach().cpu().tolist(),
        config.batch_size,
    )

    start_time = time.perf_counter()
    epoch_results: list[dict[str, Any]] = []
    best_macro_f1 = float("-inf")
    best_epoch = 0
    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        train_start = time.perf_counter()
        train_loss_total = 0.0
        train_row_count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(batch.graph_a, batch.graph_b)
                loss = criterion(logits, batch.targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Training loss became non-finite")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            batch_size = int(batch.targets.shape[0])
            train_loss_total += float(loss.detach().item()) * batch_size
            train_row_count += batch_size

        train_seconds = time.perf_counter() - train_start
        validation_metrics = _evaluate(model, validation_loader, criterion, device)
        epoch_seconds = time.perf_counter() - epoch_start
        rows_per_second = train_row_count / max(train_seconds, 1e-9)
        peak_cuda_bytes = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        )
        epoch_result = {
            "epoch": epoch,
            "train_loss": train_loss_total / train_row_count,
            "validation": validation_metrics,
            "train_seconds": train_seconds,
            "epoch_seconds": epoch_seconds,
            "training_rows_per_second": rows_per_second,
            "peak_cuda_memory_bytes": peak_cuda_bytes,
        }
        epoch_results.append(epoch_result)
        per_class_f1 = {
            name: values["f1"] for name, values in validation_metrics["per_class"].items()
        }
        LOGGER.info(
            "Epoch %d/%d train_loss=%.5f val_loss=%.5f macro_f1=%.5f accuracy=%.5f "
            "per_class_f1=%s epoch_seconds=%.2f train_rows_per_second=%.2f peak_cuda_bytes=%s",
            epoch,
            config.epochs,
            epoch_result["train_loss"],
            validation_metrics["loss"],
            validation_metrics["macro_f1"],
            validation_metrics["accuracy"],
            per_class_f1,
            epoch_seconds,
            rows_per_second,
            peak_cuda_bytes,
        )

        if validation_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = validation_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "validation_macro_f1": best_macro_f1,
                    "seed": config.seed,
                    "configuration": asdict(config),
                    "class_mapping": CLASS_TO_ID,
                    "unlearnable_classes": {"Contraindication": "zero training examples"},
                    "training_class_counts": train_counts,
                    "fold": fold,
                    "loss": config.loss,
                    "focal_gamma": config.focal_gamma,
                    "git_commit": _git_commit_hash(),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                },
                checkpoint,
            )

    runtime_seconds = time.perf_counter() - start_time
    device_info = get_device_info()
    result: dict[str, Any] = {
        "task": "severity_classification",
        "fold": fold,
        "python_version": platform.python_version(),
        "git_commit": _git_commit_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": asdict(config),
        "loss": config.loss,
        "focal_gamma": config.focal_gamma if config.loss == "focal" else None,
        "class_mapping": CLASS_TO_ID,
        "unlearnable_classes": {"Contraindication": "zero training examples"},
        "training_class_counts": train_counts,
        "validation_class_counts": validation_counts,
        "training_rows": len(training_records),
        "validation_rows": len(validation_records),
        "training_pair_groups": len(train_groups),
        "validation_pair_groups": len(validation_groups),
        "unique_smiles_graphs": len(graph_cache),
        "parameter_count": parameter_count,
        "device": str(device),
        "device_info": device_info,
        "amp_enabled": use_amp,
        "best_epoch": best_epoch,
        "best_validation_macro_f1": best_macro_f1,
        "best_validation_metrics": epoch_results[best_epoch - 1]["validation"],
        "epochs": epoch_results,
        "runtime_seconds": runtime_seconds,
        "checkpoint_path": str(checkpoint),
    }
    result_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Best epoch=%d macro_f1=%.5f checkpoint=%s", best_epoch, best_macro_f1, checkpoint)
    return result


def train_severity_fold(
    dataset_path: str | Path,
    *,
    fold: int,
    config: SeverityTrainingConfig,
    checkpoint_dir: str | Path = "artifacts/checkpoints/severity",
    result_dir: str | Path = "artifacts/training",
) -> dict[str, Any]:
    """Load training CSV, create the approved group split, and train one fold."""
    records = load_severity_records(dataset_path)
    train_indices, validation_indices, fold_ids = grouped_fold_indices(
        records, fold, seed=config.seed, num_folds=5
    )
    if len(fold_ids) != len(records):
        raise RuntimeError("Fold assignment count does not match input rows")
    suffix = "" if config.loss == "weighted_ce" else f"_{config.loss}"
    checkpoint_path = Path(checkpoint_dir) / f"severity_fold{fold}{suffix}_best.pt"
    result_path = Path(result_dir) / f"severity_fold{fold}{suffix}.json"
    return fit_severity_model(
        [records[index] for index in train_indices],
        [records[index] for index in validation_indices],
        config=config,
        fold=fold,
        checkpoint_path=checkpoint_path,
        result_path=result_path,
    )


__all__ = (
    "SeverityTrainingConfig",
    "compute_class_weights",
    "fit_severity_model",
    "seed_everything",
    "train_severity_fold",
)

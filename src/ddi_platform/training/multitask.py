"""Multi-task heads, masked losses, and reproducible training utilities."""

from __future__ import annotations

import os
import math
import platform
import random
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from ddi_platform.device import resolve_device
from ddi_platform.molecular.multimodal import MultimodalDrugPairEncoder
from ddi_platform.training.multitask_data import (
    CLASS_NAMES,
    MultiTaskBatch,
    PreparedMultiTaskData,
    collate_multitask_records,
)


class MultiTaskDDIModel(nn.Module):
    """Shared multimodal pair trunk with severity, binary, and PRR heads."""

    def __init__(
        self,
        *,
        pharmacology_input_dim: int = 115,
        num_binary_targets: int = 50,
        num_prr_targets: int = 50,
    ) -> None:
        super().__init__()

        if num_binary_targets <= 0 or num_prr_targets <= 0:
            raise ValueError("The binary and PRR heads need at least one target each")

        self.pair_encoder = MultimodalDrugPairEncoder(
            pharmacology_input_dim=pharmacology_input_dim
        )

        pair_dim = self.pair_encoder.output_dim
        self.severity_head = nn.Linear(pair_dim, len(CLASS_NAMES))
        self.binary_head = nn.Linear(pair_dim, num_binary_targets)
        self.prr_head = nn.Linear(pair_dim, num_prr_targets)

        self.num_binary_targets = num_binary_targets
        self.num_prr_targets = num_prr_targets

    def forward(
        self,
        graph_a: Any,
        pharmacology_a: Tensor,
        graph_b: Any,
        pharmacology_b: Tensor,
    ) -> dict[str, Tensor]:
        pair = self.pair_encoder(
            graph_a,
            pharmacology_a,
            graph_b,
            pharmacology_b,
        )

        if pair.ndim not in (1, 2) or pair.shape[-1] != self.pair_encoder.output_dim:
            raise RuntimeError("The multimodal pair encoder returned an invalid representation")

        return {
            "severity_logits": self.severity_head(pair),
            "binary_logits": self.binary_head(pair),
            "prr_values": self.prr_head(pair),
        }


@dataclass(frozen=True)
class LossWeights:
    severity: float = 1.0
    binary: float = 1.0
    prr: float = 1.0

    def __post_init__(self) -> None:
        if any(
            not np.isfinite(value) or value < 0.0
            for value in (self.severity, self.binary, self.prr)
        ):
            raise ValueError("Loss weights must be finite and nonnegative")

        if self.severity + self.binary + self.prr <= 0.0:
            raise ValueError("At least one task loss weight must be positive")


def compute_severity_class_weights(targets: Tensor, power: float = 1.0) -> Tensor:
    """Return normalized inverse-frequency weights from training labels only."""

    if not math.isfinite(power) or power < 0.0:
        raise ValueError("Severity class weight power must be finite and nonnegative")

    targets = torch.as_tensor(targets, dtype=torch.long, device="cpu")

    if targets.ndim != 1 or targets.numel() == 0:
        raise ValueError("Severity training targets must be a nonempty vector")

    if torch.any((targets < 0) | (targets >= len(CLASS_NAMES))):
        raise ValueError("Severity targets must use only the three observed class IDs")

    counts = torch.bincount(targets, minlength=len(CLASS_NAMES))

    if torch.any(counts == 0):
        raise ValueError(
            f"All three observed severity classes must occur in training: {counts.tolist()}"
        )

    inverse_frequency = targets.numel() / (len(CLASS_NAMES) * counts.to(torch.float32))
    powered = inverse_frequency.pow(power)
    mean_weight = (counts.to(torch.float32) * powered).sum() / targets.numel()
    return powered / mean_weight


def compute_multitask_loss(
    outputs: Mapping[str, Tensor],
    batch: MultiTaskBatch,
    class_weights: Tensor,
    weights: LossWeights | None = None,
) -> dict[str, Tensor]:
    """Compute weighted CE, BCE-with-logits, and positive-masked Smooth L1."""

    weights = weights or LossWeights()

    required = {"severity_logits", "binary_logits", "prr_values"}
    missing = required.difference(outputs)

    if missing:
        raise ValueError(f"Model outputs are missing task tensors: {sorted(missing)}")

    severity_logits = outputs["severity_logits"]
    binary_logits = outputs["binary_logits"]
    prr_values = outputs["prr_values"]

    if severity_logits.ndim != 2 or severity_logits.shape != (
        batch.size,
        len(CLASS_NAMES),
    ):
        raise ValueError("severity_logits must have shape [batch, 3]")

    if binary_logits.shape != batch.binary_targets.shape:
        raise ValueError("binary_logits and binary targets must have matching [batch, labels] shapes")

    if prr_values.shape != batch.prr_targets.shape or batch.prr_mask.shape != prr_values.shape:
        raise ValueError("PRR predictions, targets, and mask must have matching shapes")

    if batch.severity_targets.shape != (batch.size,):
        raise ValueError("severity targets must have shape [batch]")

    if class_weights.shape != (len(CLASS_NAMES),):
        raise ValueError("class_weights must contain one weight for each severity class")

    tensors = (severity_logits, binary_logits, prr_values)

    if any(not torch.isfinite(tensor).all().item() for tensor in tensors):
        raise FloatingPointError("Model outputs contain non-finite values")

    severity_loss = F.cross_entropy(
        severity_logits.float(),
        batch.severity_targets,
        weight=class_weights.float(),
    )

    binary_loss = F.binary_cross_entropy_with_logits(
        binary_logits.float(),
        batch.binary_targets.float(),
    )

    mask = batch.prr_mask.bool()

    safe_targets = torch.where(
        mask,
        batch.prr_targets.float(),
        torch.zeros_like(prr_values.float()),
    )

    element_losses = F.smooth_l1_loss(
        prr_values.float(),
        safe_targets,
        reduction="none",
    )

    prr_loss = (
        element_losses[mask].mean()
        if torch.any(mask)
        else prr_values.float().sum() * 0.0
    )

    total = (
        weights.severity * severity_loss
        + weights.binary * binary_loss
        + weights.prr * prr_loss
    )

    return {
        "total": total,
        "severity": severity_loss,
        "binary": binary_loss,
        "prr": prr_loss,
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class MultiTaskTrainingConfig:
    epochs: int = 10
    batch_size: int = 8
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    seed: int = 42
    device: str = "auto"
    amp: bool = True
    gradient_clip_norm: float = 1.0
    num_workers: int = 0
    n_splits: int = 5
    validation_fold: int = 0
    severity_loss_weight: float = 1.0
    severity_class_weight_power: float = 1.0
    binary_loss_weight: float = 1.0
    prr_loss_weight: float = 1.0
    checkpoint_selection_metric: str = "validation_total_loss"
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.0
    scheduler_name: str = "none"
    scheduler_metric: str = "validation_total_loss"
    scheduler_mode: str = "min"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 2
    scheduler_threshold: float = 0.001
    scheduler_min_lr: float = 1e-5

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")

        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("learning_rate must be positive and weight_decay nonnegative")

        if self.gradient_clip_norm <= 0.0 or self.num_workers < 0:
            raise ValueError("gradient_clip_norm must be positive and num_workers nonnegative")

        if self.n_splits < 1 or not 0 <= self.validation_fold < self.n_splits:
            raise ValueError("Invalid pair-grouped split settings")

        if not math.isfinite(self.severity_class_weight_power) or self.severity_class_weight_power < 0.0:
            raise ValueError("severity_class_weight_power must be finite and nonnegative")

        if self.checkpoint_selection_metric not in {"validation_total_loss", "severity_macro_f1"}:
            raise ValueError("Unsupported checkpoint_selection_metric")
        if self.early_stopping_patience is not None and self.early_stopping_patience <= 0:
            raise ValueError("early_stopping_patience must be positive when enabled")
        if not math.isfinite(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0.0:
            raise ValueError("early_stopping_min_delta must be finite and nonnegative")
        if self.scheduler_name not in {"none", "reduce_on_plateau"}:
            raise ValueError("scheduler_name must be 'none' or 'reduce_on_plateau'")
        if self.scheduler_metric not in {"validation_total_loss", "severity_macro_f1"}:
            raise ValueError("Unsupported scheduler_metric")
        if self.scheduler_mode not in {"min", "max"}:
            raise ValueError("scheduler_mode must be 'min' or 'max'")
        expected_mode = "max" if self.scheduler_metric == "severity_macro_f1" else "min"
        if self.scheduler_mode != expected_mode:
            raise ValueError(f"scheduler_mode must be '{expected_mode}' for {self.scheduler_metric}")
        if self.scheduler_name == "reduce_on_plateau":
            if not 0.0 < self.scheduler_factor < 1.0 or self.scheduler_patience < 0:
                raise ValueError("Invalid ReduceLROnPlateau factor or patience")
            if not math.isfinite(self.scheduler_threshold) or self.scheduler_threshold < 0.0:
                raise ValueError("scheduler_threshold must be finite and nonnegative")
            if self.scheduler_min_lr < 0.0 or self.scheduler_min_lr >= self.learning_rate:
                raise ValueError("scheduler_min_lr must be nonnegative and below learning_rate")

        LossWeights(
            self.severity_loss_weight,
            self.binary_loss_weight,
            self.prr_loss_weight,
        )


def save_checkpoint(
    path: str | Path,
    model: MultiTaskDDIModel,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    configuration: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Atomically save model state and minimal training metadata."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "configuration": dict(configuration or {}),
        "metadata": dict(metadata or {}),
        "class_mapping": {name: index for index, name in enumerate(CLASS_NAMES)},
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
    )

    os.close(descriptor)

    try:
        torch.save(checkpoint, temporary_name)
        os.replace(temporary_name, target)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_checkpoint(
    path: str | Path,
    model: MultiTaskDDIModel,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=True,
    )

    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain model_state_dict")

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        if "optimizer_state_dict" not in checkpoint:
            raise ValueError("Checkpoint does not contain optimizer_state_dict")
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


def _loader(
    dataset: Any,
    config: MultiTaskTrainingConfig,
    *,
    shuffle: bool,
) -> DataLoader:
    generator = torch.Generator().manual_seed(config.seed)

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        collate_fn=collate_multitask_records,
        generator=generator,
        pin_memory=False,
    )


def _run_epoch(
    model: MultiTaskDDIModel,
    loader: DataLoader,
    *,
    device: torch.device,
    class_weights: Tensor,
    loss_weights: LossWeights,
    optimizer: torch.optim.Optimizer | None,
    scaler: Any,
    amp: bool,
    gradient_clip_norm: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)

    totals = {name: 0.0 for name in ("total", "severity", "binary", "prr")}
    row_count = 0

    context = torch.enable_grad if training else torch.inference_mode

    with context():
        for cpu_batch in loader:
            batch: MultiTaskBatch = cpu_batch.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=amp,
            ):
                outputs = model(
                    batch.graph_a,
                    batch.pharmacology_a,
                    batch.graph_b,
                    batch.pharmacology_b,
                )

                losses = compute_multitask_loss(
                    outputs,
                    batch,
                    class_weights,
                    loss_weights,
                )

            if not torch.isfinite(losses["total"]).item():
                raise FloatingPointError("Multi-task loss became non-finite")

            if training:
                scaler.scale(losses["total"]).backward()
                scaler.unscale_(optimizer)

                clip_grad_norm_(
                    model.parameters(),
                    gradient_clip_norm,
                )

                scaler.step(optimizer)
                scaler.update()

            count = batch.size
            row_count += count

            for name, loss in losses.items():
                totals[name] += float(loss.detach().item()) * count

    if row_count == 0:
        raise ValueError("Cannot run an epoch over an empty data loader")

    return {
        name: value / row_count
        for name, value in totals.items()
    }


def _run_validation_epoch(
    model: MultiTaskDDIModel,
    loader: DataLoader,
    *,
    device: torch.device,
    class_weights: Tensor,
    loss_weights: LossWeights,
    amp: bool,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Evaluate validation loss and fixed-threshold task metrics in one pass."""
    model.eval()
    totals = {name: 0.0 for name in ("total", "severity", "binary", "prr")}
    severity_targets: list[np.ndarray] = []
    severity_probabilities: list[np.ndarray] = []
    binary_targets: list[np.ndarray] = []
    binary_probabilities: list[np.ndarray] = []
    prr_targets: list[np.ndarray] = []
    prr_predictions: list[np.ndarray] = []
    prr_masks: list[np.ndarray] = []
    row_count = 0

    with torch.inference_mode():
        for cpu_batch in loader:
            batch: MultiTaskBatch = cpu_batch.to(device)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                outputs = model(
                    batch.graph_a,
                    batch.pharmacology_a,
                    batch.graph_b,
                    batch.pharmacology_b,
                )
                losses = compute_multitask_loss(outputs, batch, class_weights, loss_weights)
            if not torch.isfinite(losses["total"]).item():
                raise FloatingPointError("Validation loss became non-finite")
            row_count += batch.size
            for name, loss in losses.items():
                totals[name] += float(loss.detach().item()) * batch.size
            severity_targets.append(batch.severity_targets.cpu().numpy())
            severity_probabilities.append(torch.softmax(outputs["severity_logits"].float(), dim=1).cpu().numpy())
            binary_targets.append(batch.binary_targets.cpu().numpy())
            binary_probabilities.append(torch.sigmoid(outputs["binary_logits"].float()).cpu().numpy())
            prr_targets.append(batch.prr_targets.cpu().numpy())
            prr_predictions.append(outputs["prr_values"].float().cpu().numpy())
            prr_masks.append(batch.prr_mask.cpu().numpy().astype(bool))

    if row_count == 0:
        raise ValueError("Cannot evaluate an empty validation data loader")
    validation_losses = {name: value / row_count for name, value in totals.items()}
    y_severity = np.concatenate(severity_targets)
    severity_prob = np.concatenate(severity_probabilities)
    severity_pred = severity_prob.argmax(axis=1)
    labels = list(range(len(CLASS_NAMES)))
    class_precision = precision_score(y_severity, severity_pred, labels=labels, average=None, zero_division=0)
    class_recall = recall_score(y_severity, severity_pred, labels=labels, average=None, zero_division=0)
    class_f1 = f1_score(y_severity, severity_pred, labels=labels, average=None, zero_division=0)
    y_binary = np.concatenate(binary_targets)
    binary_pred = np.concatenate(binary_probabilities) >= 0.5
    y_prr = np.concatenate(prr_targets)
    prr_pred = np.concatenate(prr_predictions)
    prr_mask = np.concatenate(prr_masks)
    prr_error = prr_pred[prr_mask].astype(np.float64) - y_prr[prr_mask].astype(np.float64)
    metrics = {
        "severity_accuracy": float(accuracy_score(y_severity, severity_pred)),
        "severity_macro_f1": float(f1_score(y_severity, severity_pred, labels=labels, average="macro", zero_division=0)),
        "severity_per_class": {
            name: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
            }
            for name, p, r, f in zip(CLASS_NAMES, class_precision, class_recall, class_f1, strict=True)
        },
        "binary_micro_f1_at_0_5": float(f1_score(y_binary, binary_pred, average="micro", zero_division=0)),
        "prr_masked_rmse": float(np.sqrt(np.mean(prr_error ** 2))) if prr_error.size else None,
    }
    return validation_losses, metrics


def fit_multitask_model(
    data: PreparedMultiTaskData,
    *,
    config: MultiTaskTrainingConfig,
    checkpoint_path: str | Path,
    dataset_path: str | Path | None = None,
    checkpoint_selection: bool = True,
    fixed_learning_rates: Sequence[float] | None = None,
    checkpoint_configuration: Mapping[str, Any] | None = None,
    checkpoint_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit the multi-task model with optional validation."""

    if not len(data.train):
        raise ValueError("Training dataset must be nonempty")

    has_validation = len(data.validation) > 0

    if fixed_learning_rates is not None and len(fixed_learning_rates) != config.epochs:
        raise ValueError("fixed_learning_rates must contain one value per refit epoch")
    if not checkpoint_selection and fixed_learning_rates is None:
        raise ValueError("A non-selecting refit requires the preselected learning-rate schedule")

    if has_validation:
        train_groups = {
            record.pair_key
            for record in data.train.records
        }

        validation_groups = {
            record.pair_key
            for record in data.validation.records
        }

        if train_groups.intersection(validation_groups):
            raise ValueError(
                "Unordered pair leakage between training and validation data"
            )

    seed_everything(config.seed)

    device = resolve_device(config.device)

    amp_enabled = bool(
        config.amp and device.type == "cuda"
    )

    class_weights = compute_severity_class_weights(
        torch.tensor(
            [
                record.severity
                for record in data.train.records
            ],
            dtype=torch.long,
        ),
        power=config.severity_class_weight_power,
    ).to(device)

    model = MultiTaskDDIModel(
        pharmacology_input_dim=data.pharmacology_adapter.config.input_dim,
        num_binary_targets=len(data.binary_target_columns),
        num_prr_targets=len(data.prr_target_columns),
    ).to(device)

    try:
        git_revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        ).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        git_revision = None
    runtime_metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git_commit": git_revision,
        "dataset_path": str(Path(dataset_path).resolve()) if dataset_path is not None else None,
        "model_configuration": {
            "pharmacology_input_dim": data.pharmacology_adapter.config.input_dim,
            "pharmacology_embedding_dim": model.pair_encoder.pharmacology_embedding_dim,
            "molecular_embedding_dim": model.pair_encoder.molecular_embedding_dim,
            "pair_embedding_dim": model.pair_encoder.output_dim,
            "binary_targets": len(data.binary_target_columns),
            "prr_targets": len(data.prr_target_columns),
        },
    }

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
    )

    task_weights = LossWeights(
        config.severity_loss_weight,
        config.binary_loss_weight,
        config.prr_loss_weight,
    )

    train_loader = _loader(
        data.train,
        config,
        shuffle=True,
    )

    validation_loader = (
        _loader(
            data.validation,
            config,
            shuffle=False,
        )
        if has_validation
        else None
    )

    history: list[dict[str, Any]] = []
    best_validation_loss = float("inf")
    best_selection_value = (
        float("inf") if config.checkpoint_selection_metric == "validation_total_loss" else -float("inf")
    )
    early_stopping_best_value = best_selection_value
    best_epoch: int | None = None
    early_stop_bad_epochs = 0
    early_stop_reason = "maximum_epochs"
    learning_rates: list[float] = []
    scheduler = None
    if (
        has_validation
        and checkpoint_selection
        and fixed_learning_rates is None
        and config.scheduler_name == "reduce_on_plateau"
    ):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=config.scheduler_mode,
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
            threshold=config.scheduler_threshold,
            threshold_mode="abs",
            min_lr=config.scheduler_min_lr,
        )

    for epoch in range(1, config.epochs + 1):

        if fixed_learning_rates is not None:
            selected_lr = float(fixed_learning_rates[epoch - 1])
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = selected_lr
        learning_rates.append(float(optimizer.param_groups[0]["lr"]))

        train_losses = _run_epoch(
            model,
            train_loader,
            device=device,
            class_weights=class_weights,
            loss_weights=task_weights,
            optimizer=optimizer,
            scaler=scaler,
            amp=amp_enabled,
            gradient_clip_norm=config.gradient_clip_norm,
        )

        if has_validation:
            assert validation_loader is not None

            validation_losses, validation_metrics = _run_validation_epoch(
                model,
                validation_loader,
                device=device,
                class_weights=class_weights,
                loss_weights=task_weights,
                amp=amp_enabled,
            )

            history.append(
                {
                    "epoch": epoch,
                    "train": train_losses,
                    "validation": validation_losses,
                    "validation_metrics": validation_metrics,
                    "learning_rate": learning_rates[-1],
                }
            )
            best_validation_loss = min(best_validation_loss, validation_losses["total"])

            if checkpoint_selection:
                selection_value = (
                    validation_metrics["severity_macro_f1"]
                    if config.checkpoint_selection_metric == "severity_macro_f1"
                    else validation_losses["total"]
                )
                improved = (
                    selection_value > best_selection_value
                    if config.checkpoint_selection_metric == "severity_macro_f1"
                    else selection_value < best_selection_value
                )
                significant_improvement = (
                    selection_value > early_stopping_best_value + config.early_stopping_min_delta
                    if config.checkpoint_selection_metric == "severity_macro_f1"
                    else selection_value < early_stopping_best_value - config.early_stopping_min_delta
                )
                if improved:
                    best_selection_value = float(selection_value)
                    best_epoch = epoch
                    save_checkpoint(
                        checkpoint_path,
                        model,
                        optimizer=optimizer,
                        epoch=epoch,
                        configuration=dict(checkpoint_configuration or asdict(config)),
                        metadata={
                            **runtime_metadata,
                            **dict(checkpoint_metadata or {}),
                            "training_mode": "folded_validation_selection",
                            "checkpoint_selection_metric": config.checkpoint_selection_metric,
                            "checkpoint_selection_value": float(selection_value),
                            "binary_target_columns": list(data.binary_target_columns),
                            "prr_target_columns": list(data.prr_target_columns),
                            "training_rows": len(data.train),
                            "validation_rows": len(data.validation),
                            "pharmacology_config": asdict(data.pharmacology_adapter.config),
                        },
                    )
                if significant_improvement:
                    early_stopping_best_value = float(selection_value)
                    early_stop_bad_epochs = 0
                else:
                    early_stop_bad_epochs += 1
                if scheduler is not None:
                    scheduler.step(float(validation_metrics[config.scheduler_metric]) if config.scheduler_metric == "severity_macro_f1" else validation_losses["total"])
                if config.early_stopping_patience is not None and early_stop_bad_epochs >= config.early_stopping_patience:
                    early_stop_reason = "early_stopping_patience_exhausted"
                else:
                    early_stop_reason = "maximum_epochs"
            else:
                # Outer-fold validation is observed for reporting only; never use it
                # to select epochs, stop training, or schedule the learning rate.
                best_epoch = epoch
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer=optimizer,
                    epoch=epoch,
                    configuration=dict(checkpoint_configuration or asdict(config)),
                    metadata={
                        **runtime_metadata,
                        **dict(checkpoint_metadata or {}),
                        "training_mode": "outer_fold_refit",
                        "training_rows": len(data.train),
                        "validation_rows": len(data.validation),
                        "pharmacology_config": asdict(data.pharmacology_adapter.config),
                    },
                )

        else:
            history.append(
                {
                    "epoch": epoch,
                    "train": train_losses,
                }
            )

            save_checkpoint(
                checkpoint_path,
                model,
                optimizer=optimizer,
                epoch=epoch,
                configuration=asdict(config),
                metadata={
                    **runtime_metadata,
                    "training_mode": "full_train",
                    "binary_target_columns": list(
                        data.binary_target_columns
                    ),
                    "prr_target_columns": list(
                        data.prr_target_columns
                    ),
                    "training_rows": len(data.train),
                    "validation_rows": 0,
                    "pharmacology_config": asdict(data.pharmacology_adapter.config),
                },
            )

        print(
            f"Epoch {epoch}/{config.epochs} | "
            f"train_loss={train_losses['total']:.5f} | "
            f"severity={train_losses['severity']:.5f} | "
            f"binary={train_losses['binary']:.5f} | "
            f"prr={train_losses['prr']:.5f}"
        )

        if has_validation:
            print(
                f"  validation_loss="
                f"{validation_losses['total']:.5f}"
                f" | severity_macro_f1={validation_metrics['severity_macro_f1']:.4f}"
            )

        if checkpoint_selection and has_validation and config.early_stopping_patience is not None and early_stop_bad_epochs >= config.early_stopping_patience:
            early_stop_reason = "early_stopping_patience_exhausted"
            break

    if checkpoint_selection and has_validation and best_epoch is not None:
        # The learning-rate history returned is the schedule observed during
        # selection; only the segment through the selected checkpoint is refit.
        learning_rates = learning_rates[:best_epoch]

    return {
        "history": history,
        "best_validation_loss": (
            best_validation_loss
            if has_validation
            else None
        ),
        "best_epoch": best_epoch,
        "best_selection_metric": config.checkpoint_selection_metric if has_validation else None,
        "best_selection_value": best_selection_value if has_validation and checkpoint_selection else None,
        "early_stop_reason": early_stop_reason,
        "learning_rates": learning_rates,
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "training_mode": (
            "folded_validation"
            if has_validation
            else "full_train"
        ),
        "training_rows": len(data.train),
        "validation_rows": len(data.validation),
    }


__all__ = (
    "LossWeights",
    "MultiTaskDDIModel",
    "MultiTaskTrainingConfig",
    "compute_multitask_loss",
    "compute_severity_class_weights",
    "fit_multitask_model",
    "load_checkpoint",
    "save_checkpoint",
    "seed_everything",
)

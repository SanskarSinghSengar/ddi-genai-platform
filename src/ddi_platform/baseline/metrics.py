"""Reusable local baseline metrics, kept distinct from the official evaluator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error


def severity_macro_f1(
    y_true: np.ndarray, y_pred: np.ndarray, *, sample_weight: np.ndarray | None = None
) -> float:
    truth = np.asarray(y_true).reshape(-1)
    prediction = np.asarray(y_pred).reshape(-1)
    if truth.shape != prediction.shape or truth.size == 0:
        raise ValueError("Severity truth and prediction must be non-empty vectors of equal length")
    return float(f1_score(truth, prediction, average="macro", zero_division=0, sample_weight=sample_weight))


def side_effect_micro_f1(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float | np.ndarray = 0.5,
    row_weight: np.ndarray | None = None,
) -> float:
    truth = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if truth.ndim != 2 or truth.shape != probabilities.shape or truth.size == 0:
        raise ValueError("Side-effect arrays must be non-empty two-dimensional arrays of equal shape")
    if not np.isin(truth, (0, 1)).all():
        raise ValueError("Side-effect truth values must be binary")
    if row_weight is not None and np.asarray(row_weight).shape != (truth.shape[0],):
        raise ValueError("row_weight must contain one weight per row")
    predicted = probabilities >= np.asarray(threshold)
    return float(
        f1_score(
            truth,
            predicted.astype(np.int8),
            average="micro",
            zero_division=0,
            sample_weight=row_weight,
        )
    )


def masked_prr_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, *, row_weight: np.ndarray | None = None
) -> dict[str, float | int | None]:
    truth = np.asarray(y_true, dtype=np.float64)
    prediction = np.asarray(y_pred, dtype=np.float64)
    if truth.shape != prediction.shape or truth.ndim != 2:
        raise ValueError("PRR truth and prediction must be two-dimensional arrays of equal shape")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("PRR truth and prediction must be finite")
    if row_weight is not None and np.asarray(row_weight).shape != (truth.shape[0],):
        raise ValueError("row_weight must contain one weight per row")
    mask = truth > 0
    count = int(mask.sum())
    if count == 0:
        return {"masked_rmse": None, "masked_mae": None, "inverse_rmse": None, "positive_count": 0}
    observed = truth[mask]
    predicted = prediction[mask]
    weights = None if row_weight is None else np.repeat(np.asarray(row_weight), truth.shape[1])[mask.reshape(-1)]
    rmse = float(np.sqrt(mean_squared_error(observed, predicted, sample_weight=weights)))
    mae = float(mean_absolute_error(observed, predicted, sample_weight=weights))
    inverse = 1.0 / rmse if rmse > 0 else None
    return {
        "masked_rmse": rmse,
        "masked_mae": mae,
        "inverse_rmse": inverse,
        "positive_count": count,
    }


def pair_row_weights(pair_keys: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> np.ndarray:
    """Give each row inverse group-count weight for pair-balanced diagnostics."""
    counts: dict[tuple[str, str], int] = {}
    for key in pair_keys:
        counts[key] = counts.get(key, 0) + 1
    return np.asarray([1.0 / counts[key] for key in pair_keys], dtype=np.float64)


def local_composite_score(
    components: Mapping[str, float], weights: Mapping[str, float] | None = None
) -> dict[str, Any]:
    """Compute only an explicitly weighted local proxy; official weights are unknown."""
    if weights is None:
        return {
            "local_weighted_score": None,
            "official_score": None,
            "status": "unavailable",
            "reason": "Local project documentation does not specify the official composite formula or weights.",
        }
    if not weights or set(weights) != set(components):
        raise ValueError("Weights must be provided for exactly the supplied component names")
    weight_values = np.asarray(list(weights.values()), dtype=np.float64)
    component_values = np.asarray([components[name] for name in weights], dtype=np.float64)
    if not np.isfinite(weight_values).all() or not np.isfinite(component_values).all():
        raise ValueError("Composite weights and components must be finite")
    if (weight_values < 0).any() or weight_values.sum() <= 0:
        raise ValueError("Composite weights must be non-negative with a positive sum")
    score = float(np.dot(weight_values, component_values) / weight_values.sum())
    return {
        "local_weighted_score": score,
        "official_score": None,
        "status": "local_proxy_only",
        "reason": "Explicit caller-supplied weights; not verified against the official competition evaluator.",
    }

"""Classical estimators with explicit constant/unsupported-target handling."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from time import perf_counter
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge

logger = logging.getLogger(__name__)


@dataclass
class BinaryTargetModel:
    column: str
    estimator: LogisticRegression | None = None
    constant_probability: float | None = None
    status: str = "unfit"
    support: dict[str, int] = field(default_factory=dict)
    fit_seconds: float = 0.0
    iterations: int | None = None

    def fit(
        self,
        features: sparse.spmatrix,
        target: np.ndarray,
        *,
        c: float,
        max_iter: int,
        tolerance: float,
        seed: int,
    ) -> "BinaryTargetModel":
        values = np.asarray(target, dtype=np.int8).reshape(-1)
        classes, counts = np.unique(values, return_counts=True)
        self.support = {str(int(label)): int(count) for label, count in zip(classes, counts, strict=True)}
        if classes.size < 2:
            self.constant_probability = float(values.mean()) if values.size else 0.0
            self.status = "constant_target"
            return self
        self.estimator = LogisticRegression(
            C=c,
            max_iter=max_iter,
            tol=tolerance,
            class_weight="balanced",
            solver="saga",
            random_state=seed,
        )
        started = perf_counter()
        self.estimator.fit(features, values)
        self.fit_seconds = perf_counter() - started
        self.iterations = int(np.max(self.estimator.n_iter_))
        self.status = "fitted"
        logger.info(
            "Fitted binary target %s: rows=%d features=%d nnz=%d iterations=%d seconds=%.2f",
            self.column,
            features.shape[0],
            features.shape[1],
            features.nnz,
            self.iterations,
            self.fit_seconds,
        )
        return self

    def predict_probability(self, features: sparse.spmatrix) -> np.ndarray:
        if self.estimator is not None:
            return self.estimator.predict_proba(features)[:, 1]
        if self.constant_probability is None:
            raise RuntimeError(f"Target model {self.column} has not been fitted")
        return np.full(features.shape[0], self.constant_probability, dtype=np.float64)


@dataclass
class PRRTargetModel:
    column: str
    estimator: Ridge | None = None
    status: str = "unfit"
    positive_support: int = 0
    fit_seconds: float = 0.0
    iterations: int | None = None

    def fit(
        self,
        features: sparse.spmatrix,
        target: np.ndarray,
        *,
        alpha: float,
        max_iter: int,
        tolerance: float,
    ) -> "PRRTargetModel":
        values = np.asarray(target, dtype=np.float64).reshape(-1)
        mask = values > 0
        self.positive_support = int(mask.sum())
        if self.positive_support == 0:
            self.status = "no_positive_training_targets"
            return self
        self.estimator = Ridge(
            alpha=alpha,
            solver="lsqr",
            max_iter=max_iter,
            tol=tolerance,
        )
        started = perf_counter()
        self.estimator.fit(features[mask], values[mask])
        self.fit_seconds = perf_counter() - started
        iterations = self.estimator.n_iter_
        self.iterations = int(np.max(iterations)) if iterations is not None else None
        self.status = "fitted" if self.positive_support >= 2 else "fitted_low_support"
        logger.info(
            "Fitted PRR target %s: positive_rows=%d features=%d iterations=%s seconds=%.2f",
            self.column,
            self.positive_support,
            features.shape[1],
            self.iterations if self.iterations is not None else "not_reported",
            self.fit_seconds,
        )
        return self

    def predict(self, features: sparse.spmatrix) -> np.ndarray:
        if self.estimator is None:
            if self.status == "no_positive_training_targets":
                return np.zeros(features.shape[0], dtype=np.float64)
            raise RuntimeError(f"PRR model {self.column} has not been fitted")
        return np.maximum(0.0, np.asarray(self.estimator.predict(features), dtype=np.float64))


@dataclass
class ClassicalBaseline:
    severity_model: LogisticRegression | None = None
    severity_classes: np.ndarray | None = None
    severity_fit_seconds: float = 0.0
    binary_fit_seconds: float = 0.0
    prr_fit_seconds: float = 0.0
    binary_models: list[BinaryTargetModel] = field(default_factory=list)
    prr_models: list[PRRTargetModel] = field(default_factory=list)
    target_status: dict[str, Any] = field(default_factory=dict)

    def fit(
        self,
        features: sparse.spmatrix,
        severity: np.ndarray,
        binary: np.ndarray,
        prr: np.ndarray,
        *,
        binary_columns: tuple[str, ...],
        prr_columns: tuple[str, ...],
        c: float = 1.0,
        ridge_alpha: float = 1.0,
        max_iter: int = 150,
        logistic_tolerance: float = 1e-3,
        ridge_max_iter: int = 100,
        ridge_tolerance: float = 1e-3,
        seed: int = 42,
    ) -> "ClassicalBaseline":
        severity = np.asarray(severity).reshape(-1)
        self.severity_classes = np.unique(severity)
        if self.severity_classes.size < 2:
            raise ValueError("Severity training partition contains fewer than two classes")
        self.severity_model = LogisticRegression(
            C=c,
            max_iter=max_iter,
            tol=logistic_tolerance,
            class_weight="balanced",
            solver="saga",
            random_state=seed,
        )
        started = perf_counter()
        self.severity_model.fit(features, severity)
        self.severity_fit_seconds = perf_counter() - started
        logger.info(
            "Fitted severity model: rows=%d features=%d nnz=%d iterations=%d seconds=%.2f",
            features.shape[0],
            features.shape[1],
            features.nnz,
            int(np.max(self.severity_model.n_iter_)),
            self.severity_fit_seconds,
        )

        binary = np.asarray(binary, dtype=np.int8)
        if binary.ndim != 2 or binary.shape[1] != len(binary_columns):
            raise ValueError("Binary target matrix does not align with target column names")
        self.binary_models = []
        binary_started = perf_counter()
        for index, column in enumerate(binary_columns):
            model = BinaryTargetModel(column).fit(
                features,
                binary[:, index],
                c=c,
                max_iter=max_iter,
                tolerance=logistic_tolerance,
                seed=seed,
            )
            self.binary_models.append(model)
        self.binary_fit_seconds = perf_counter() - binary_started
        logger.info(
            "Completed binary model stage: targets=%d seconds=%.2f",
            len(self.binary_models),
            self.binary_fit_seconds,
        )

        prr = np.asarray(prr, dtype=np.float64)
        if prr.ndim != 2 or prr.shape[1] != len(prr_columns):
            raise ValueError("PRR target matrix does not align with target column names")
        self.prr_models = []
        prr_started = perf_counter()
        for index, column in enumerate(prr_columns):
            model = PRRTargetModel(column).fit(
                features,
                prr[:, index],
                alpha=ridge_alpha,
                max_iter=ridge_max_iter,
                tolerance=ridge_tolerance,
            )
            self.prr_models.append(model)
        self.prr_fit_seconds = perf_counter() - prr_started
        logger.info(
            "Completed PRR model stage: targets=%d seconds=%.2f",
            len(self.prr_models),
            self.prr_fit_seconds,
        )

        self.target_status = {
            "binary": {
                item.column: {"status": item.status, "support": item.support}
                for item in self.binary_models
                if item.status != "fitted"
            },
            "prr": {
                item.column: {"status": item.status, "positive_support": item.positive_support}
                for item in self.prr_models
                if item.status != "fitted"
            },
        }
        return self

    def predict(self, features: sparse.spmatrix) -> dict[str, np.ndarray]:
        if self.severity_model is None:
            raise RuntimeError("ClassicalBaseline has not been fitted")
        severity_probability = self.severity_model.predict_proba(features)
        binary_probability = np.column_stack(
            [model.predict_probability(features) for model in self.binary_models]
        ) if self.binary_models else np.empty((features.shape[0], 0))
        prr_values = np.column_stack([model.predict(features) for model in self.prr_models]) if self.prr_models else np.empty((features.shape[0], 0))
        return {
            "severity_labels": self.severity_model.classes_[np.argmax(severity_probability, axis=1)],
            "severity_probabilities": severity_probability,
            "severity_classes": self.severity_model.classes_.copy(),
            "binary_probabilities": binary_probability,
            "prr_values": prr_values,
        }

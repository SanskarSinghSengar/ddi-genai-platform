"""TOML configuration for one selected pair-grouped baseline fold."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .features import FeatureConfig


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "baseline.toml"


@dataclass(frozen=True)
class BaselineConfig:
    train_csv: Path
    output_dir: Path
    seed: int = 42
    n_splits: int = 5
    validation_fold: int = 0
    logistic_c: float = 1.0
    ridge_alpha: float = 1.0
    max_iter: int = 150
    logistic_tolerance: float = 1e-3
    ridge_max_iter: int = 100
    ridge_tolerance: float = 1e-3
    feature: FeatureConfig = FeatureConfig()


def load_baseline_config(path: str | Path = DEFAULT_CONFIG) -> BaselineConfig:
    selected = Path(path)
    if not selected.is_absolute():
        selected = PROJECT_ROOT / selected
    try:
        with selected.open("rb") as stream:
            raw: dict[str, Any] = tomllib.load(stream)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Baseline configuration not found: {selected}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid baseline TOML at {selected}: {exc}") from exc

    paths = raw.get("paths", {})
    validation = raw.get("validation", {})
    features = raw.get("features", {})
    models = raw.get("models", {})

    def resolve(value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate

    config = BaselineConfig(
        train_csv=resolve(str(paths.get("train_csv", "data/raw/train.csv"))),
        output_dir=resolve(str(paths.get("output_dir", "artifacts/experiments/baseline"))),
        seed=int(validation.get("seed", 42)),
        n_splits=int(validation.get("n_splits", 5)),
        validation_fold=int(validation.get("validation_fold", 0)),
        logistic_c=float(models.get("logistic_c", 1.0)),
        ridge_alpha=float(models.get("ridge_alpha", 1.0)),
        max_iter=int(models.get("max_iter", 150)),
        logistic_tolerance=float(models.get("tolerance", 1e-3)),
        ridge_max_iter=int(models.get("ridge_max_iter", 100)),
        ridge_tolerance=float(models.get("ridge_tolerance", 1e-3)),
        feature=FeatureConfig(
            ngram_min=int(features.get("ngram_min", 2)),
            ngram_max=int(features.get("ngram_max", 4)),
            max_features=int(features.get("max_features", 12_000)),
            min_df=int(features.get("min_df", 3)),
        ),
    )
    if config.n_splits != 5:
        raise ValueError("The approved primary baseline split uses exactly 5 folds")
    if not 0 <= config.validation_fold < config.n_splits:
        raise ValueError("validation_fold must be in [0, n_splits)")
    if (
        config.logistic_c <= 0
        or config.ridge_alpha < 0
        or config.max_iter < 1
        or config.logistic_tolerance <= 0
        or config.ridge_max_iter < 1
        or config.ridge_tolerance <= 0
    ):
        raise ValueError("Invalid baseline estimator hyperparameters")
    return config

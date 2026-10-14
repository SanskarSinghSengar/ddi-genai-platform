"""Pandas-free classical baselines for DDI prediction."""

from .data import DDIDataset, DatasetSchema, load_training_csv
from .features import PairFeatureBuilder
from .splitting import assign_pair_folds, canonical_pair_key

__all__ = [
    "DDIDataset",
    "DatasetSchema",
    "PairFeatureBuilder",
    "assign_pair_folds",
    "canonical_pair_key",
    "load_training_csv",
]

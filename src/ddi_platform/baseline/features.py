"""Sparse character TF-IDF features with symmetric drug-pair fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import DDIDataset


@dataclass(frozen=True)
class FeatureConfig:
    ngram_min: int = 2
    ngram_max: int = 4
    max_features: int = 12_000
    min_df: int = 3


def _field_value(value: str | None) -> tuple[str, int]:
    if value is None or not value.strip():
        return "__MISSING__", 1
    return value.casefold(), 0


class PairFeatureBuilder:
    """Fit one shared drug-side text vectorizer and fuse drug vectors symmetrically.

    The same dimensions/vocabulary are applied to both drugs. Pair fusion uses
    sum, absolute difference, and elementwise product; no independent feature
    sorting or A/B positional concatenation is performed.
    """

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        if self.config.ngram_min < 1 or self.config.ngram_max < self.config.ngram_min:
            raise ValueError("Invalid character n-gram range")
        if self.config.max_features < 1 or self.config.min_df < 1:
            raise ValueError("max_features and min_df must be positive")
        self.vectorizer: TfidfVectorizer | None = None
        self.field_count = 0

    def _side_document(
        self, row: dict[str, str | None], dataset: DDIDataset, side: str
    ) -> tuple[str, np.ndarray]:
        smiles_col = dataset.schema.smiles_a if side == "A" else dataset.schema.smiles_b
        smiles = row[smiles_col]
        if smiles is None:
            raise ValueError(f"Missing {smiles_col} while constructing features")
        parts = [f"SMILES={smiles}"]
        masks: list[int] = []
        for base, column_a, column_b in dataset.schema.pharmacology_pairs:
            column = column_a if side == "A" else column_b
            value, missing = _field_value(row[column])
            parts.append(f"{base}={value}")
            masks.append(missing)
        return "\n".join(parts), np.asarray(masks, dtype=np.float32)

    def _side_documents(
        self, rows: Sequence[dict[str, str | None]], dataset: DDIDataset
    ) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
        docs_a: list[str] = []
        docs_b: list[str] = []
        masks_a: list[np.ndarray] = []
        masks_b: list[np.ndarray] = []
        for row in rows:
            doc_a, mask_a = self._side_document(row, dataset, "A")
            doc_b, mask_b = self._side_document(row, dataset, "B")
            docs_a.append(doc_a)
            docs_b.append(doc_b)
            masks_a.append(mask_a)
            masks_b.append(mask_b)
        width = len(dataset.schema.pharmacology_pairs)
        return (
            docs_a,
            docs_b,
            np.vstack(masks_a) if masks_a else np.empty((0, width), dtype=np.float32),
            np.vstack(masks_b) if masks_b else np.empty((0, width), dtype=np.float32),
        )

    def fit(self, dataset: DDIDataset, row_indices: Sequence[int] | np.ndarray) -> "PairFeatureBuilder":
        selected = [dataset.rows[int(index)] for index in row_indices]
        if not selected:
            raise ValueError("Cannot fit text features on an empty training partition")
        docs_a, docs_b, _, _ = self._side_documents(selected, dataset)
        self.field_count = len(dataset.schema.pharmacology_pairs)
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(self.config.ngram_min, self.config.ngram_max),
            max_features=self.config.max_features,
            min_df=self.config.min_df,
            lowercase=False,
            dtype=np.float32,
            sublinear_tf=True,
        )
        # Fit only on the training partition; both molecular sides share the vocabulary.
        self.vectorizer.fit(docs_a + docs_b)
        return self

    def transform(
        self, dataset: DDIDataset, row_indices: Sequence[int] | np.ndarray
    ) -> sparse.csr_matrix:
        if self.vectorizer is None:
            raise RuntimeError("PairFeatureBuilder must be fitted before transform")
        selected = [dataset.rows[int(index)] for index in row_indices]
        docs_a, docs_b, masks_a, masks_b = self._side_documents(selected, dataset)
        # Transform both sides in one call with the shared vocabulary. This keeps
        # the fitted representation identical for A and B and avoids a second
        # vectorizer dispatch for every partition.
        row_count = len(docs_a)
        matrix_both = self.vectorizer.transform(docs_a + docs_b).tocsr()
        matrix_a = matrix_both[:row_count]
        matrix_b = matrix_both[row_count:]
        symmetric_text = (
            matrix_a + matrix_b,
            abs(matrix_a - matrix_b),
            matrix_a.multiply(matrix_b),
        )
        missing_a = sparse.csr_matrix(masks_a)
        missing_b = sparse.csr_matrix(masks_b)
        symmetric_missing = (
            missing_a + missing_b,
            abs(missing_a - missing_b),
            missing_a.multiply(missing_b),
        )
        return sparse.hstack((*symmetric_text, *symmetric_missing), format="csr", dtype=np.float32)

    @property
    def text_dimension(self) -> int:
        if self.vectorizer is None:
            return 0
        return len(self.vectorizer.vocabulary_)

    @property
    def output_dimension(self) -> int:
        return 3 * self.text_dimension + 3 * self.field_count

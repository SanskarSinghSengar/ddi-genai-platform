"""Leakage-safe fitting and transformation of per-drug pharmacology fields."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ddi_platform.pharmacology.text_encoder import clean_text, parse_cyp450


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "pharmacology.toml"
SIDE_FIELD_COLUMNS = {
    "A": ("Indication_A", "Warning_A", "CYP450_Enzymes_A"),
    "B": ("Indication_B", "Warning_B", "CYP450_Enzymes_B"),
}


@dataclass(frozen=True)
class PharmacologyConfig:
    indication_dim: int = 32
    warning_dim: int = 64
    cyp450_dim: int = 16
    embedding_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.1
    max_text_features: int = 20_000
    min_df: int = 1
    random_state: int = 42
    projection_method: str = "random_projection"

    @property
    def input_dim(self) -> int:
        return self.indication_dim + self.warning_dim + self.cyp450_dim + 3

    @classmethod
    def from_toml(cls, path: str | Path = DEFAULT_CONFIG) -> "PharmacologyConfig":
        """Load the ``[pharmacology]`` configuration section."""
        parser = configparser.ConfigParser()
        loaded = parser.read(Path(path), encoding="utf-8")
        if not loaded or "pharmacology" not in parser:
            raise ValueError(f"Missing [pharmacology] configuration section in {path}")
        section = parser["pharmacology"]
        return cls(
            indication_dim=section.getint("indication_dim", fallback=32),
            warning_dim=section.getint("warning_dim", fallback=64),
            cyp450_dim=section.getint("cyp450_dim", fallback=16),
            embedding_dim=section.getint("embedding_dim", fallback=128),
            hidden_dim=section.getint("hidden_dim", fallback=128),
            dropout=section.getfloat("dropout", fallback=0.1),
            max_text_features=section.getint("max_text_features", fallback=20_000),
            min_df=section.getint("min_df", fallback=1),
            random_state=section.getint("random_state", fallback=42),
            projection_method=section.get("projection_method", fallback="random_projection"),
        )


class PharmacologyDataAdapter:
    """Fit text transforms on training rows, then transform either drug side.

    The adapter fits separate Indication and Warning vocabularies/SVD bases
    over both drug sides of the supplied training rows. Validation/test rows
    are accepted only by :meth:`transform` and never influence fitted state.
    """

    def __init__(self, config: PharmacologyConfig | None = None) -> None:
        self.config = config or PharmacologyConfig()
        if min(
            self.config.indication_dim,
            self.config.warning_dim,
            self.config.cyp450_dim,
            self.config.embedding_dim,
            self.config.hidden_dim,
            self.config.max_text_features,
            self.config.min_df,
        ) <= 0:
            raise ValueError("Feature dimensions and vectorizer limits must be positive")
        if self.config.cyp450_dim < 2:
            raise ValueError("cyp450_dim must reserve unknown and missing categories")
        if self.config.projection_method not in {"random_projection", "truncated_svd"}:
            raise ValueError("projection_method must be 'random_projection' or 'truncated_svd'")
        self.vectorizers: dict[str, TfidfVectorizer | None] = {}
        self.projections: dict[str, np.ndarray | None] = {}
        self.svd_models: dict[str, TruncatedSVD | None] = {}
        self.cyp_vocabulary: dict[str, int] = {}
        self._fitted = False

    @staticmethod
    def _field(row: Mapping[str, Any], column: str) -> Any:
        if column not in row:
            raise ValueError(f"Missing required pharmacology column {column!r}")
        return row[column]

    def _fit_text_field(
        self, field_name: str, column_a: str, column_b: str, rows: Sequence[Mapping[str, Any]], dim: int
    ) -> None:
        documents = [
            clean_text(self._field(row, column)) or ""
            for row in rows
            for column in (column_a, column_b)
        ]
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.config.max_text_features,
            min_df=self.config.min_df,
            dtype=np.float32,
            sublinear_tf=True,
        )
        try:
            matrix = vectorizer.fit_transform(documents)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc).lower():
                raise
            self.vectorizers[field_name] = None
            self.projections[field_name] = None
            self.svd_models[field_name] = None
            return

        self.vectorizers[field_name] = vectorizer
        components = min(dim, matrix.shape[1] - 1)
        if components < 1:
            self.projections[field_name] = None
            self.svd_models[field_name] = None
            return
        if self.config.projection_method == "truncated_svd":
            svd = TruncatedSVD(
                n_components=components,
                random_state=self.config.random_state,
            )
            svd.fit(matrix)
            self.svd_models[field_name] = svd
            self.projections[field_name] = None
            return

        # Seeded sparse random projection avoids a dense vocabulary matrix.
        rng = np.random.default_rng(self.config.random_state + len(self.projections))
        projection = rng.normal(
            loc=0.0,
            scale=1.0 / np.sqrt(components),
            size=(matrix.shape[1], components),
        ).astype(np.float32)
        self.projections[field_name] = projection
        self.svd_models[field_name] = None

    def fit(self, training_rows: Sequence[Mapping[str, Any]]) -> "PharmacologyDataAdapter":
        """Fit all learned text/CYP state using training rows only."""
        rows = list(training_rows)
        if not rows:
            raise ValueError("Cannot fit pharmacology preprocessing on an empty training set")
        for row in rows:
            for columns in SIDE_FIELD_COLUMNS.values():
                for column in columns:
                    self._field(row, column)

        self._fit_text_field(
            "indication", "Indication_A", "Indication_B", rows, self.config.indication_dim
        )
        self._fit_text_field("warning", "Warning_A", "Warning_B", rows, self.config.warning_dim)

        counts: dict[str, int] = {}
        for row in rows:
            for column in ("CYP450_Enzymes_A", "CYP450_Enzymes_B"):
                for enzyme in parse_cyp450(self._field(row, column)):
                    counts[enzyme] = counts.get(enzyme, 0) + 1
        known_slots = self.config.cyp450_dim - 2
        ranked = sorted(counts, key=lambda name: (-counts[name], name))[:known_slots]
        self.cyp_vocabulary = {name: index for index, name in enumerate(ranked)}
        self._fitted = True
        return self

    def _text_features(self, field_name: str, values: list[str | None], dim: int) -> np.ndarray:
        output = np.zeros((len(values), dim), dtype=np.float32)
        vectorizer = self.vectorizers[field_name]
        projection = self.projections[field_name]
        svd = self.svd_models[field_name]
        if vectorizer is None or not values:
            return output
        present_indices = [index for index, value in enumerate(values) if value is not None]
        if not present_indices:
            return output
        matrix = vectorizer.transform([values[index] for index in present_indices])
        if svd is not None:
            projected = svd.transform(matrix).astype(np.float32, copy=False)
        elif projection is None and matrix.shape[1] == 1:
            projected = matrix.toarray().astype(np.float32, copy=False)
        elif projection is None:
            return output
        else:
            projected = np.asarray(matrix @ projection, dtype=np.float32)
        output[np.asarray(present_indices), : projected.shape[1]] = projected
        return output

    def transform(self, rows: Sequence[Mapping[str, Any]], side: str) -> np.ndarray:
        """Return ``[rows, input_dim]`` float32 features for drug side A or B."""
        if not self._fitted:
            raise RuntimeError("PharmacologyDataAdapter must be fitted on training rows first")
        normalized_side = side.upper()
        if normalized_side not in SIDE_FIELD_COLUMNS:
            raise ValueError("side must be 'A' or 'B'")
        indication_col, warning_col, cyp_col = SIDE_FIELD_COLUMNS[normalized_side]
        selected = list(rows)
        indications = [clean_text(self._field(row, indication_col)) for row in selected]
        warnings = [clean_text(self._field(row, warning_col)) for row in selected]
        cyp_values = [clean_text(self._field(row, cyp_col)) for row in selected]
        enzymes = [parse_cyp450(value) for value in cyp_values]

        indication_features = self._text_features("indication", indications, self.config.indication_dim)
        warning_features = self._text_features("warning", warnings, self.config.warning_dim)
        cyp_features = np.zeros((len(selected), self.config.cyp450_dim), dtype=np.float32)
        unknown_index = self.config.cyp450_dim - 2
        missing_index = self.config.cyp450_dim - 1
        for row_index, tokens in enumerate(enzymes):
            if not tokens:
                category_index = missing_index if cyp_values[row_index] is None else unknown_index
                cyp_features[row_index, category_index] = 1.0
                continue
            for token in tokens:
                known_index = self.cyp_vocabulary.get(token)
                cyp_features[row_index, unknown_index if known_index is None else known_index] = 1.0

        missing = np.asarray(
            [[value is None for value in (indication, warning, cyp)] for indication, warning, cyp in zip(indications, warnings, cyp_values)],
            dtype=np.float32,
        ).reshape(len(selected), 3)
        combined = np.concatenate(
            (indication_features, warning_features, cyp_features, missing), axis=1
        )
        if combined.shape[1] != self.config.input_dim:
            raise RuntimeError("Pharmacology feature width does not match configured input dimension")
        return combined


__all__ = ("PharmacologyConfig", "PharmacologyDataAdapter", "SIDE_FIELD_COLUMNS")

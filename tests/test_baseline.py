"""Focused unit tests for the pandas-free classical DDI baseline."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddi_platform.baseline.data import load_training_csv  # noqa: E402
from ddi_platform.baseline.config import load_baseline_config  # noqa: E402
from ddi_platform.baseline.features import FeatureConfig, PairFeatureBuilder  # noqa: E402
from ddi_platform.baseline.metrics import (  # noqa: E402
    local_composite_score,
    masked_prr_metrics,
    pair_row_weights,
    severity_macro_f1,
    side_effect_micro_f1,
)
from ddi_platform.baseline.models import ClassicalBaseline  # noqa: E402
from ddi_platform.baseline.splitting import assign_pair_folds, canonical_pair_key  # noqa: E402


def _write_toy_csv(path: Path) -> None:
    columns = [
        "Pair_ID",
        "SMILES_A",
        "SMILES_B",
        "Mechanism_A",
        "Mechanism_B",
        "Indication_A",
        "Indication_B",
        "Severity",
        "Target_Binary_Test_event",
        "Target_PRR_Test_event",
    ]
    rows = [
        ["P1", "CCO", "NCC", "binds, strongly", "inhibitor\ntext", "NA", "uses A", "Major", "1", "2.5"],
        ["P2", "NCC", "CCO", "inhibitor\ntext", "binds, strongly", "uses A", "", "Moderate", "0", "0"],
        ["P3", "CCC", "CO", "other mechanism", "metabolism", "indication", "different", "Minor", "1", "1.5"],
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


class BaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "toy.csv"
        _write_toy_csv(self.csv_path)
        self.dataset = load_training_csv(self.csv_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_canonical_pair_symmetry(self) -> None:
        self.assertEqual(canonical_pair_key(" CCO ", "NCC"), canonical_pair_key("NCC", "CCO"))

    def test_csv_loading_preserves_schema_and_extracts_targets(self) -> None:
        self.assertEqual(self.dataset.row_count, 3)
        self.assertEqual(self.dataset.schema.columns[0], "Pair_ID")
        self.assertEqual(self.dataset.schema.binary_targets, ("Target_Binary_Test_event",))
        self.assertEqual(self.dataset.schema.prr_targets, ("Target_PRR_Test_event",))
        np.testing.assert_array_equal(self.dataset.binary_targets[:, 0], [1, 0, 1])
        np.testing.assert_allclose(self.dataset.prr_targets[:, 0], [2.5, 0.0, 1.5])
        self.assertEqual(self.dataset.rows[0]["Mechanism_A"], "binds, strongly")
        self.assertEqual(self.dataset.rows[0]["Mechanism_B"], "inhibitor\ntext")

    def test_missing_text_is_explicit_and_pair_features_are_symmetric(self) -> None:
        self.assertIsNone(self.dataset.rows[0]["Indication_A"])
        self.assertIsNone(self.dataset.rows[1]["Indication_B"])
        builder = PairFeatureBuilder(FeatureConfig(ngram_min=2, ngram_max=3, max_features=500, min_df=1))
        builder.fit(self.dataset, np.asarray([0, 1, 2]))
        features = builder.transform(self.dataset, np.asarray([0]))

        first = dict(self.dataset.rows[0])
        for base, col_a, col_b in self.dataset.schema.pharmacology_pairs:
            first[col_a], first[col_b] = first[col_b], first[col_a]
        first["SMILES_A"], first["SMILES_B"] = first["SMILES_B"], first["SMILES_A"]
        swapped_dataset = replace(self.dataset, rows=(first,))
        swapped = builder.transform(swapped_dataset, np.asarray([0]))
        self.assertEqual(features.shape[1], builder.output_dimension)
        self.assertEqual((features != swapped).nnz, 0)

    def test_default_configuration_uses_bounded_sparse_feature_budget(self) -> None:
        config = load_baseline_config()
        self.assertEqual(config.feature.max_features, 12_000)
        self.assertEqual((config.feature.ngram_min, config.feature.ngram_max), (2, 4))
        self.assertEqual(config.feature.min_df, 3)
        self.assertEqual(config.max_iter, 150)
        self.assertAlmostEqual(config.logistic_tolerance, 1e-3)
        self.assertEqual(config.ridge_max_iter, 100)
        self.assertAlmostEqual(config.ridge_tolerance, 1e-3)

    def test_fold_assignment_is_deterministic_and_groups_reversals(self) -> None:
        smiles_a = ["CCO", "NCC", "CCC", "CCO"]
        smiles_b = ["NCC", "CCO", "CO", "NCC"]
        fold_a = assign_pair_folds(smiles_a, smiles_b, seed=42, n_splits=5)
        fold_b = assign_pair_folds(smiles_a, smiles_b, seed=42, n_splits=5)
        np.testing.assert_array_equal(fold_a, fold_b)
        self.assertEqual(int(fold_a[0]), int(fold_a[1]))
        self.assertEqual(int(fold_a[0]), int(fold_a[3]))

    def test_target_models_handle_degenerate_targets(self) -> None:
        x = sparse.csr_matrix(np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float32))
        model = ClassicalBaseline().fit(
            x,
            np.asarray(["Major", "Moderate", "Major", "Moderate"]),
            np.asarray([[0, 1], [1, 1], [0, 1], [1, 1]], dtype=np.int8),
            np.asarray([[0, 0], [1.0, 0], [2.0, 0], [0, 0]], dtype=np.float64),
            binary_columns=("varying", "constant"),
            prr_columns=("observed", "absent"),
            max_iter=50,
            logistic_tolerance=1e-2,
            ridge_max_iter=20,
            ridge_tolerance=1e-2,
        )
        prediction = model.predict(x)
        self.assertEqual(prediction["binary_probabilities"].shape, (4, 2))
        self.assertEqual(prediction["prr_values"].shape, (4, 2))
        self.assertEqual(model.target_status["binary"]["constant"]["status"], "constant_target")
        self.assertEqual(model.target_status["prr"]["absent"]["status"], "no_positive_training_targets")
        self.assertEqual(model.severity_model.solver, "saga")
        self.assertAlmostEqual(model.severity_model.tol, 1e-2)
        self.assertEqual(model.binary_models[0].estimator.solver, "saga")
        self.assertAlmostEqual(model.binary_models[0].estimator.tol, 1e-2)
        self.assertEqual(model.prr_models[0].estimator.solver, "lsqr")
        self.assertEqual(model.prr_models[0].estimator.max_iter, 20)
        np.testing.assert_array_equal(prediction["prr_values"][:, 1], np.zeros(4))

    def test_metric_calculations_and_unavailable_official_composite(self) -> None:
        self.assertAlmostEqual(
            severity_macro_f1(np.asarray(["a", "b", "a"]), np.asarray(["a", "b", "b"])),
            2.0 / 3.0,
        )
        truth_binary = np.asarray([[1, 0], [0, 1]], dtype=np.int8)
        probability = np.asarray([[0.9, 0.6], [0.4, 0.8]])
        self.assertAlmostEqual(side_effect_micro_f1(truth_binary, probability), 0.8)
        prr = masked_prr_metrics(
            np.asarray([[0.0, 2.0], [3.0, 0.0]]),
            np.asarray([[99.0, 1.0], [5.0, 88.0]]),
        )
        self.assertEqual(prr["positive_count"], 2)
        self.assertAlmostEqual(float(prr["masked_rmse"]), np.sqrt(2.5))
        self.assertAlmostEqual(float(prr["masked_mae"]), 1.5)
        self.assertAlmostEqual(float(prr["inverse_rmse"]), 1.0 / np.sqrt(2.5))
        np.testing.assert_allclose(pair_row_weights((("a", "b"), ("a", "b"), ("c", "d"))), [0.5, 0.5, 1.0])
        self.assertIsNone(local_composite_score({"a": 0.5})["official_score"])


if __name__ == "__main__":
    unittest.main()

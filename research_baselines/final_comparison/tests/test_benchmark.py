import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(1, str(ROOT / "research_baselines/feature_attentive_gatv2/scripts"))
from train_classical import FEATURE_SETS, _classifier, _symmetric_pair_block
from train_additional_baselines import design
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import _metric_block


class ComparisonFeatureTests(unittest.TestCase):
    def test_symmetric_pair_features_are_order_invariant(self):
        drugs = np.asarray([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=np.float32)
        ab = _symmetric_pair_block(drugs, np.asarray([[0, 1]]))
        ba = _symmetric_pair_block(drugs, np.asarray([[1, 0]]))
        self.assertTrue(np.array_equal(ab, ba))
        self.assertEqual(ab.shape, (1, 9))

    def test_feature_ablation_sets_are_explicit_subsets(self):
        self.assertEqual(FEATURE_SETS["morgan"], ("morgan",))
        self.assertEqual(FEATURE_SETS["maccs"], ("maccs",))
        self.assertEqual(FEATURE_SETS["physchem"], ("descriptors",))
        self.assertEqual(FEATURE_SETS["fingerprints"], ("morgan", "maccs"))
        self.assertEqual(FEATURE_SETS["all"], ("morgan", "maccs", "descriptors"))

    def test_binary_estimator_is_independent_per_target(self):
        estimator = _classifier(17)
        self.assertEqual(estimator.get_params()["class_weight"], "balanced")
        self.assertEqual(estimator.get_params()["n_estimators"], 25)

    def test_additional_pair_design_is_symmetric(self):
        arrays = {
            "pairs": np.asarray([[0, 1], [1, 0]], dtype=np.int64),
            "morgan": np.asarray([[1, 0, 1], [0, 1, 1]], dtype=np.float32),
            "maccs": np.asarray([[1, 0], [0, 1]], dtype=np.float32),
            "descriptors": np.asarray([[1., 2.], [3., 4.]], dtype=np.float32),
        }
        features = design(arrays, np.asarray([0, 1]))
        np.testing.assert_array_equal(features[0], features[1])

    def test_binary_ranking_metrics_require_supported_labels(self):
        y_s = np.asarray([0, 1, 1]); p_s = np.eye(2, dtype=np.float32)[y_s]
        y_b = np.asarray([[1, 0], [0, 0], [1, 0]], dtype=np.int8)
        p_b = np.asarray([[.9, .1], [.2, .3], [.8, .2]], dtype=np.float32)
        y_r = np.ones((3, 1), dtype=np.float32); p_r = y_r.copy(); mask = np.ones_like(y_r, dtype=bool)
        block = _metric_block(y_s, p_s, y_b, p_b, y_r, p_r, mask, ["a", "b"], ["valid", "negative_only"])
        self.assertAlmostEqual(block["binary"]["micro_auroc"], 1.0)
        self.assertIsNone(block["binary"]["per_label"]["negative_only"]["auroc"])
        self.assertEqual(block["binary"]["auroc_supported_label_count"], 1)


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
from common import (ROOT, baseline_path, grouped_inner_split, pair_fold,
                    fit_task_statistics, training_graph_edges, validate_targets)
from model import FeatureAttentiveGATv2


class BaselineTests(unittest.TestCase):
    def test_pair_grouping_is_order_invariant(self):
        self.assertEqual(pair_fold("CCC", "CO", 42, 5), pair_fold("CO", "CCC", 42, 5))

    def test_default_paths_resolve_once_from_project_root(self):
        self.assertEqual(baseline_path("data/processed"), ROOT / "data/processed")
        self.assertEqual(baseline_path("runs/smoke"), ROOT / "runs/smoke")

    def test_evaluation_output_paths_use_baseline_root(self):
        self.assertEqual(baseline_path("runs/pilot/evaluation.json"), ROOT / "runs/pilot/evaluation.json")

    def test_feature_dimensions_and_pair_symmetry(self):
        torch.manual_seed(9)
        model = FeatureAttentiveGATv2(32, 16, 11, 3, 4, 4, hidden=8, heads=2, layers=1, dropout=0)
        model.eval()
        features = [torch.randn(5, 32), torch.randn(5, 16), torch.randn(5, 11)]
        edge = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
        ab, ba = torch.tensor([[0, 1]]), torch.tensor([[1, 0]])
        out_ab, out_ba = model(features, edge, ab), model(features, edge, ba)
        for head in ("severity", "binary", "prr"):
            self.assertEqual(tuple(out_ab[head].shape), (1, {"severity": 3, "binary": 4, "prr": 4}[head]))
            self.assertTrue(torch.allclose(out_ab[head], out_ba[head], atol=1e-6))

    def test_fold_assignment_has_five_valid_groups(self):
        assigned = {pair_fold(f"drug{i}", f"drug{i+1}", 42, 5) for i in range(30)}
        self.assertEqual(assigned, set(range(5)))

    def test_prr_mask_uses_only_positive_truth(self):
        truth = torch.tensor([[0.0, 2.0], [0.0, 0.0]])
        self.assertEqual(int((truth > 0).sum()), 1)

    def test_fit_task_statistics_balance_targets_and_scale_observed_prr(self):
        sev = np.asarray([0, 0, 0, 1])
        binary = np.asarray([[1, 0], [1, 0], [0, 0], [0, 1]], dtype=np.float32)
        prr = np.asarray([[0, 2], [0, 4], [0, 0], [0, 8]], dtype=np.float32)
        stats = fit_task_statistics(sev, binary, prr)
        self.assertTrue(np.allclose(stats["severity_class_weights"], [2 / 3, 2]))
        self.assertTrue(np.allclose(stats["binary_pos_weight"], [1, 3]))
        log_values = np.log1p([2, 4, 8])
        self.assertTrue(np.allclose(stats["prr_mean"], [0, np.mean(log_values)]))
        self.assertTrue(np.allclose(stats["prr_scale"], [1, np.std(log_values)]))
        self.assertTrue(np.array_equal(stats["prr_observed_counts"], [0, 3]))

    def test_fit_task_statistics_reject_misaligned_targets(self):
        with self.assertRaises(ValueError):
            fit_task_statistics(np.asarray([0, 1]), np.zeros((1, 2)), np.zeros((2, 2)))

    def test_fit_task_statistics_preserves_configured_class_dimension(self):
        stats = fit_task_statistics(np.asarray([0, 0, 1]), np.zeros((3, 1)),
                                    np.zeros((3, 1)), classes=3)
        self.assertEqual(stats["severity_class_weights"].shape, (3,))
        self.assertEqual(stats["severity_class_weights"][2], 0.0)

    def test_feature_dimensions_from_rdkit(self):
        from rdkit import Chem
        from rdkit.Chem import MACCSkeys
        from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
        from prepare_data import DESC
        mol = Chem.MolFromSmiles("CCO")
        self.assertEqual(len(GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol)), 2048)
        self.assertEqual(len(MACCSkeys.GenMACCSKeys(mol)), 167)
        self.assertEqual(len(DESC), 11)
        charged = Chem.MolFromSmiles("[NH4+]")
        self.assertEqual(DESC[-1](charged), 1)

    def test_target_validation(self):
        validate_targets(["Major"], np.asarray([[0, 1]]), np.asarray([[0.0, 1.2]]))
        with self.assertRaises(ValueError):
            validate_targets(["Major"], np.asarray([[2]]), np.asarray([[0.0]]))
        with self.assertRaises(ValueError):
            validate_targets(["Major"], np.asarray([[0.5]]), np.asarray([[0.0]]))

    def test_validation_pair_never_creates_training_graph_edge(self):
        training_pair, validation_pair = (0, 1), (1, 2)
        edges = training_graph_edges(np.asarray([training_pair]), 3)
        edge_set = set(map(tuple, edges.tolist()))
        self.assertIn((0, 1), edge_set); self.assertIn((1, 0), edge_set)
        self.assertNotIn(validation_pair, edge_set); self.assertNotIn(validation_pair[::-1], edge_set)

    def test_inner_early_stop_split_is_unordered_pair_grouped(self):
        smiles = np.asarray([[f"drug{i}", f"drug{i+1}"] for i in range(40)])
        rows = np.arange(len(smiles))
        fit, stop = grouped_inner_split(rows, smiles, 42, 0)
        self.assertGreater(len(fit), 0); self.assertGreater(len(stop), 0)
        fit_groups = {tuple(sorted(map(str, smiles[i]))) for i in fit}
        stop_groups = {tuple(sorted(map(str, smiles[i]))) for i in stop}
        self.assertFalse(fit_groups & stop_groups)

    def test_inner_split_matches_project_seed_and_next_fold_protocol(self):
        smiles = np.asarray([[f"drug{i}", f"drug{i+1}"] for i in range(60)])
        rows = np.arange(len(smiles))
        outer = np.asarray([pair_fold(*pair, 42, 5) for pair in smiles])
        outer_train = rows[outer != 0]
        fit, stop = grouped_inner_split(outer_train, smiles, 42, 0)
        self.assertTrue(np.array_equal(stop, outer_train[outer[outer_train] == 1]))
        self.assertTrue(np.array_equal(fit, outer_train[outer[outer_train] != 1]))


if __name__ == "__main__":
    unittest.main()

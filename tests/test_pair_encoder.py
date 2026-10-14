"""Focused tests for symmetric drug-pair fusion and real-data integration."""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = PROJECT_ROOT / "data" / "raw" / "train.csv"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.molecular.graph import smiles_to_graph  # noqa: E402
from ddi_platform.molecular.gnn import MolecularGNNEncoder  # noqa: E402
from ddi_platform.molecular.pair_encoder import SymmetricDrugPairEncoder  # noqa: E402


class SymmetricDrugPairEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(23)
        cls.encoder = SymmetricDrugPairEncoder().eval()

    def assert_finite(self, value: torch.Tensor) -> None:
        self.assertTrue(torch.isfinite(value).all().item())

    def test_single_pair_shape_and_symmetry(self) -> None:
        drug_a = torch.randn(64)
        drug_b = torch.randn(64)
        ab = self.encoder(drug_a, drug_b)
        ba = self.encoder(drug_b, drug_a)
        self.assertEqual(tuple(ab.shape), (64,))
        torch.testing.assert_close(ab, ba, rtol=0.0, atol=0.0)
        self.assert_finite(ab)

    def test_batched_pairs_shape_and_symmetry(self) -> None:
        drug_a = torch.randn(5, 64)
        drug_b = torch.randn(5, 64)
        ab = self.encoder(drug_a, drug_b)
        ba = self.encoder(drug_b, drug_a)
        self.assertEqual(tuple(ab.shape), (5, 64))
        torch.testing.assert_close(ab, ba, rtol=0.0, atol=0.0)
        self.assert_finite(ab)

    def test_identical_inputs(self) -> None:
        drug = torch.randn(64)
        output = self.encoder(drug, drug)
        self.assertEqual(tuple(output.shape), (64,))
        self.assert_finite(output)

    def test_zero_vectors(self) -> None:
        zeros = torch.zeros(64)
        output = self.encoder(zeros, zeros)
        self.assertEqual(tuple(output.shape), (64,))
        self.assert_finite(output)

    def test_negative_embeddings(self) -> None:
        drug_a = -torch.rand(64) * 10.0
        drug_b = torch.rand(64) * -5.0
        output = self.encoder(drug_a, drug_b)
        self.assertEqual(tuple(output.shape), (64,))
        self.assert_finite(output)

    def test_cpu_forward(self) -> None:
        encoder = SymmetricDrugPairEncoder().cpu().eval()
        with torch.inference_mode():
            output = encoder(torch.randn(3, 64), torch.randn(3, 64))
        self.assertEqual(output.device.type, "cpu")
        self.assertEqual(tuple(output.shape), (3, 64))
        self.assert_finite(output)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_forward_with_external_device_placement(self) -> None:
        device = torch.device("cuda")
        encoder = SymmetricDrugPairEncoder().to(device).eval()
        drug_a = torch.randn(2, 64).to(device)
        drug_b = torch.randn(2, 64).to(device)
        with torch.inference_mode():
            output = encoder(drug_a, drug_b)
        self.assertEqual(output.device.type, "cuda")
        self.assertEqual(tuple(output.shape), (2, 64))
        self.assert_finite(output)

    def test_parameter_count(self) -> None:
        parameter_count = sum(parameter.numel() for parameter in self.encoder.parameters())
        self.assertEqual(parameter_count, 32_960)

    def test_real_csv_smiles_gnn_pair_integration(self) -> None:
        self.assertTrue(TRAIN_CSV.is_file(), f"Missing dataset: {TRAIN_CSV}")
        with TRAIN_CSV.open("r", encoding="utf-8", newline="") as handle:
            rows = []
            for row in csv.DictReader(handle):
                rows.append(row)
                if len(rows) == 4:
                    break
        self.assertEqual(len(rows), 4)

        molecular_encoder = MolecularGNNEncoder().cpu().eval()
        pair_encoder = SymmetricDrugPairEncoder().cpu().eval()
        with torch.inference_mode():
            for row in rows:
                graph_a = smiles_to_graph(row["SMILES_A"])
                graph_b = smiles_to_graph(row["SMILES_B"])
                embedding_a = molecular_encoder(graph_a)
                embedding_b = molecular_encoder(graph_b)
                output_ab = pair_encoder(embedding_a, embedding_b)
                output_ba = pair_encoder(embedding_b, embedding_a)
                self.assertEqual(tuple(output_ab.shape), (64,))
                self.assert_finite(output_ab)
                torch.testing.assert_close(output_ab, output_ba, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()

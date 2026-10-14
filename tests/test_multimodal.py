"""Focused tests for shared multimodal drug and symmetric pair encoding."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddi_platform.molecular.batching import MolecularGraphBatch, batch_graphs  # noqa: E402
from ddi_platform.molecular.graph import MolecularGraph, smiles_to_graph  # noqa: E402
from ddi_platform.molecular.multimodal import MultimodalDrugPairEncoder  # noqa: E402


def _graph_on(graph: MolecularGraph, device: torch.device) -> MolecularGraph:
    return replace(
        graph,
        x=graph.x.to(device),
        edge_index=graph.edge_index.to(device),
        edge_attr=graph.edge_attr.to(device),
        component_id=graph.component_id.to(device),
    )


def _batch_on(batch: MolecularGraphBatch, device: torch.device) -> MolecularGraphBatch:
    return batch.to(device)


class MultimodalDrugPairEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(71)
        cls.graph_a = smiles_to_graph("CCO")
        cls.graph_b = smiles_to_graph("c1ccncc1")
        cls.features_a = torch.randn(115)
        cls.features_b = torch.randn(115)

    def setUp(self) -> None:
        self.model = MultimodalDrugPairEncoder().cpu().eval()

    def test_single_forward_shape_finite_and_swap_invariant(self) -> None:
        with torch.inference_mode():
            ab = self.model(self.graph_a, self.features_a, self.graph_b, self.features_b)
            ba = self.model(self.graph_b, self.features_b, self.graph_a, self.features_a)
        self.assertEqual(tuple(ab.shape), (64,))
        self.assertTrue(torch.isfinite(ab).all().item())
        torch.testing.assert_close(ab, ba, rtol=0.0, atol=0.0)

    def test_batch_forward_shape_finite_and_swap_invariant(self) -> None:
        graph_a = batch_graphs([self.graph_a, self.graph_b])
        graph_b = batch_graphs([self.graph_b, self.graph_a])
        features_a = torch.randn(2, 115)
        features_b = torch.randn(2, 115)
        with torch.inference_mode():
            ab = self.model(graph_a, features_a, graph_b, features_b)
            ba = self.model(graph_b, features_b, graph_a, features_a)
        self.assertEqual(tuple(ab.shape), (2, 64))
        self.assertTrue(torch.isfinite(ab).all().item())
        torch.testing.assert_close(ab, ba, rtol=0.0, atol=0.0)

    def test_repeated_eval_forward_is_deterministic(self) -> None:
        with torch.inference_mode():
            first = self.model(self.graph_a, self.features_a, self.graph_b, self.features_b)
            second = self.model(self.graph_a, self.features_a, self.graph_b, self.features_b)
        torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)

    def test_training_mode_remains_deterministic_and_symmetric(self) -> None:
        self.model.train()
        with torch.inference_mode():
            ab = self.model(self.graph_a, self.features_a, self.graph_b, self.features_b)
            ba = self.model(self.graph_b, self.features_b, self.graph_a, self.features_a)
        torch.testing.assert_close(ab, ba, rtol=0.0, atol=0.0)

    def test_autocast_reconciles_mixed_modality_dtypes_at_fusion(self) -> None:
        molecular_embeddings = [torch.randn(64, dtype=torch.float16) for _ in range(2)]
        pharmacology_embeddings = [torch.randn(128, dtype=torch.float32) for _ in range(2)]
        with patch.object(
            self.model, "_molecular_embedding", side_effect=molecular_embeddings
        ), patch.object(
            self.model.pharmacology_encoder,
            "forward",
            side_effect=pharmacology_embeddings,
        ), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            pair = self.model(
                self.graph_a, self.features_a, self.graph_b, self.features_b
            )
        self.assertEqual(tuple(pair.shape), (64,))
        self.assertTrue(torch.isfinite(pair).all().item())

    def test_encoders_are_shared_and_pair_encoder_is_reused(self) -> None:
        self.assertEqual(self.model.molecular_encoder.embedding_dim, 64)
        self.assertEqual(self.model.pharmacology_encoder.embedding_dim, 128)
        self.assertEqual(self.model.pair_encoder.drug_embedding_dim, 128)
        self.assertEqual(self.model.output_dim, 64)
        self.assertLess(sum(parameter.numel() for parameter in self.model.parameters()), 500_000)

    def test_pharmacology_batch_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "same number of drugs"):
            self.model(
                self.graph_a,
                torch.randn(2, 115),
                self.graph_b,
                self.features_b,
            )

    def test_single_graph_and_graph_batch_cannot_be_mixed(self) -> None:
        batch = batch_graphs([self.graph_b])
        with self.assertRaisesRegex(ValueError, "both be single graphs or both be graph batches"):
            self.model(self.graph_a, self.features_a, batch, self.features_b.unsqueeze(0))

    def test_pharmacology_width_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "Expected 115"):
            self.model(self.graph_a, torch.randn(114), self.graph_b, self.features_b)

    def test_cpu_forward(self) -> None:
        with torch.inference_mode():
            output = self.model(self.graph_a, self.features_a, self.graph_b, self.features_b)
        self.assertEqual(output.device.type, "cpu")
        self.assertEqual(tuple(output.shape), (64,))
        self.assertTrue(torch.isfinite(output).all().item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_batch_forward(self) -> None:
        device = torch.device("cuda")
        graph_a = _batch_on(batch_graphs([self.graph_a, self.graph_b]), device)
        graph_b = _batch_on(batch_graphs([self.graph_b, self.graph_a]), device)
        model = MultimodalDrugPairEncoder().to(device).eval()
        with torch.inference_mode():
            output = model(
                graph_a,
                torch.randn(2, 115, device=device),
                graph_b,
                torch.randn(2, 115, device=device),
            )
        self.assertEqual(output.device.type, "cuda")
        self.assertEqual(tuple(output.shape), (2, 64))
        self.assertTrue(torch.isfinite(output).all().item())


if __name__ == "__main__":
    unittest.main()

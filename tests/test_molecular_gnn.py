"""Unit and small real-data smoke tests for the plain-PyTorch molecular GNN."""

from __future__ import annotations

import csv
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from rdkit import Chem


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = PROJECT_ROOT / "data" / "raw" / "train.csv"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.molecular.graph import MolecularGraph, smiles_to_graph  # noqa: E402
from ddi_platform.molecular.gnn import MolecularGNNEncoder  # noqa: E402


def graph_on(graph: MolecularGraph, device: torch.device) -> MolecularGraph:
    """Move graph tensors externally, as required by the encoder contract."""
    return replace(
        graph,
        x=graph.x.to(device),
        edge_index=graph.edge_index.to(device),
        edge_attr=graph.edge_attr.to(device),
        component_id=graph.component_id.to(device),
    )


def largest_real_smiles(path: Path) -> str:
    """Find the largest input molecule without retaining/materializing the dataset."""
    largest_count = -1
    largest = ""
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            for column in ("SMILES_A", "SMILES_B"):
                smiles = row[column]
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None:
                    raise AssertionError(f"Invalid dataset SMILES in {column}: {smiles!r}")
                atom_count = molecule.GetNumAtoms()
                if atom_count > largest_count:
                    largest_count = atom_count
                    largest = smiles
    if not largest:
        raise AssertionError(f"No molecule rows found in {path}")
    return largest


class MolecularGNNEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(17)
        cls.model = MolecularGNNEncoder()
        cls.model.eval()

    def assert_finite_embedding(self, graph: MolecularGraph) -> torch.Tensor:
        with torch.inference_mode():
            embedding = self.model(graph)
        self.assertEqual(tuple(embedding.shape), (64,))
        self.assertTrue(torch.isfinite(embedding).all().item())
        return embedding

    def test_encoder_is_compact_and_has_exactly_two_message_passing_layers(self) -> None:
        self.assertEqual(len(self.model.message_passing_layers), 2)
        parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        self.assertLess(parameter_count, 100_000)

    def test_cco_graph_returns_64_dimensional_embedding(self) -> None:
        embedding = self.assert_finite_embedding(smiles_to_graph("CCO"))
        self.assertEqual(embedding.dtype, torch.float32)

    def test_one_atom_and_zero_edge_graph(self) -> None:
        graph = smiles_to_graph("[Na+]")
        self.assertEqual(graph.num_atoms, 1)
        self.assertEqual(tuple(graph.edge_index.shape), (2, 0))
        self.assert_finite_embedding(graph)

    def test_zero_bond_molecule(self) -> None:
        self.assert_finite_embedding(smiles_to_graph("[He]"))

    def test_disconnected_components_are_pooled_together(self) -> None:
        graph = smiles_to_graph("CC.O")
        self.assertEqual(graph.num_components, 2)
        self.assert_finite_embedding(graph)

    def test_largest_real_dataset_molecule(self) -> None:
        self.assertTrue(TRAIN_CSV.is_file(), f"Missing real dataset: {TRAIN_CSV}")
        graph = smiles_to_graph(largest_real_smiles(TRAIN_CSV))
        self.assertEqual(graph.num_atoms, 457)
        self.assert_finite_embedding(graph)

    def test_deterministic_shape_and_eval_output(self) -> None:
        graph = smiles_to_graph("N[C@@](C)(O)C(=O)O")
        first = self.assert_finite_embedding(graph)
        second = self.assert_finite_embedding(graph)
        torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)

    def test_cpu_forward(self) -> None:
        model = MolecularGNNEncoder().cpu().eval()
        graph = graph_on(smiles_to_graph("c1ccncc1"), torch.device("cpu"))
        with torch.inference_mode():
            embedding = model(graph)
        self.assertEqual(embedding.device.type, "cpu")
        self.assertEqual(tuple(embedding.shape), (64,))
        self.assertTrue(torch.isfinite(embedding).all().item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_forward_with_external_device_placement(self) -> None:
        device = torch.device("cuda")
        model = MolecularGNNEncoder().to(device).eval()
        graph = graph_on(smiles_to_graph("CC.O"), device)
        with torch.inference_mode():
            embedding = model(graph)
        self.assertEqual(embedding.device.type, "cuda")
        self.assertEqual(tuple(embedding.shape), (64,))
        self.assertTrue(torch.isfinite(embedding).all().item())

    def test_real_training_csv_sample(self) -> None:
        self.assertTrue(TRAIN_CSV.is_file(), f"Missing real dataset: {TRAIN_CSV}")
        with TRAIN_CSV.open("r", encoding="utf-8", newline="") as handle:
            rows = []
            for row in csv.DictReader(handle):
                rows.append(row)
                if len(rows) == 8:
                    break
        self.assertEqual(len(rows), 8)

        for row in rows:
            for column in ("SMILES_A", "SMILES_B"):
                graph = smiles_to_graph(row[column])
                self.assert_finite_embedding(graph)


if __name__ == "__main__":
    unittest.main()

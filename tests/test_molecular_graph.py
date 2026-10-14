"""Unit and dataset smoke tests for SMILES-to-PyTorch graph conversion."""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddi_platform.molecular import (  # noqa: E402
    InvalidSmilesError,
    smiles_to_graph,
)


class MolecularGraphTests(unittest.TestCase):
    def assert_graph_valid(self, graph) -> None:
        self.assertEqual(graph.x.dtype, torch.long)
        self.assertEqual(graph.edge_index.dtype, torch.long)
        self.assertEqual(graph.edge_attr.dtype, torch.long)
        self.assertEqual(graph.component_id.dtype, torch.long)
        self.assertEqual(graph.x.shape, (graph.num_atoms, 7))
        self.assertEqual(graph.edge_index.shape, (2, graph.edge_attr.shape[0]))
        self.assertEqual(graph.edge_attr.shape[1], 4)
        self.assertEqual(graph.component_id.shape, (graph.num_atoms,))
        self.assertEqual(graph.x.device.type, "cpu")
        self.assertEqual(graph.edge_index.device.type, "cpu")
        self.assertEqual(graph.edge_attr.device.type, "cpu")
        self.assertTrue(bool(torch.isfinite(graph.x).all()))
        self.assertTrue(bool(torch.isfinite(graph.edge_index).all()))
        self.assertTrue(bool(torch.isfinite(graph.edge_attr).all()))
        if graph.edge_index.numel():
            self.assertGreaterEqual(int(graph.edge_index.min()), 0)
            self.assertLess(int(graph.edge_index.max()), graph.num_atoms)
            self.assertEqual(graph.edge_index.shape[1], 2 * graph.num_bonds)
            edges = {
                (int(source), int(destination)): tuple(map(int, features))
                for (source, destination), features in zip(
                    graph.edge_index.t().tolist(), graph.edge_attr.tolist(), strict=True
                )
            }
            for (source, destination), features in edges.items():
                self.assertEqual(edges[(destination, source)], features)

    def test_simple_ethanol_has_bidirectional_bonds(self) -> None:
        graph = smiles_to_graph("CCO")
        self.assert_graph_valid(graph)
        self.assertEqual(graph.num_atoms, 3)
        self.assertEqual(graph.num_bonds, 2)
        self.assertEqual(graph.edge_index.shape, (2, 4))
        self.assertEqual(graph.num_components, 1)

    def test_one_atom_molecule(self) -> None:
        graph = smiles_to_graph("C")
        self.assert_graph_valid(graph)
        self.assertEqual(graph.num_atoms, 1)
        self.assertEqual(graph.num_bonds, 0)
        self.assertEqual(tuple(graph.edge_index.shape), (2, 0))
        self.assertEqual(tuple(graph.edge_attr.shape), (0, 4))

    def test_zero_bond_ion(self) -> None:
        graph = smiles_to_graph("[Na+]")
        self.assert_graph_valid(graph)
        self.assertEqual(graph.num_atoms, 1)
        self.assertEqual(graph.num_bonds, 0)
        self.assertEqual(int(graph.x[0, 0]), 11)
        self.assertEqual(int(graph.x[0, 2]), 1)

    def test_disconnected_fragments_remain_one_graph(self) -> None:
        graph = smiles_to_graph("CC.O")
        self.assert_graph_valid(graph)
        self.assertEqual(graph.num_atoms, 3)
        self.assertEqual(graph.num_bonds, 1)
        self.assertEqual(graph.num_components, 2)
        self.assertEqual(sorted(torch.unique(graph.component_id).tolist()), [0, 1])

    def test_charged_atom_and_attached_hydrogens(self) -> None:
        graph = smiles_to_graph("C[NH3+]")
        self.assert_graph_valid(graph)
        nitrogen_rows = graph.x[graph.x[:, 0] == 7]
        self.assertEqual(nitrogen_rows.shape[0], 1)
        self.assertEqual(int(nitrogen_rows[0, 2]), 1)
        self.assertEqual(int(nitrogen_rows[0, 6]), 3)

    def test_aromatic_atoms_and_bonds(self) -> None:
        graph = smiles_to_graph("c1ccccc1")
        self.assert_graph_valid(graph)
        self.assertTrue(bool((graph.x[:, 4] == 1).all()))
        self.assertEqual(graph.num_bonds, 6)
        self.assertTrue(bool((graph.edge_attr[:, 0] > 0).all()))

    def test_double_bond_stereochemistry_is_encoded(self) -> None:
        graph = smiles_to_graph("F/C=C/F")
        self.assert_graph_valid(graph)
        self.assertTrue(bool((graph.edge_attr[:, 3] > 0).any()))

    def test_invalid_and_empty_smiles_raise(self) -> None:
        with self.assertRaises(InvalidSmilesError):
            smiles_to_graph("not_a_smiles")
        with self.assertRaises(InvalidSmilesError):
            smiles_to_graph("  ")

    def test_real_training_csv_all_smiles_graph_smoke(self) -> None:
        train_csv = ROOT / "data" / "raw" / "train.csv"
        if not train_csv.exists():
            self.skipTest(f"Real training CSV is unavailable at {train_csv}")

        row_count = 0
        smiles_count = 0
        with train_csv.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertIn("SMILES_A", reader.fieldnames or ())
            self.assertIn("SMILES_B", reader.fieldnames or ())
            for row_number, row in enumerate(reader, start=2):
                row_count += 1
                pair_id = row.get("Pair_ID", f"row {row_number}")
                for column in ("SMILES_A", "SMILES_B"):
                    try:
                        graph = smiles_to_graph(row[column] or "")
                        self.assert_graph_valid(graph)
                    except Exception as exc:
                        self.fail(f"{pair_id} {column} failed graph validation: {exc}")
                    smiles_count += 1

        self.assertEqual(row_count, 15_284)
        self.assertEqual(smiles_count, 30_568)


if __name__ == "__main__":
    unittest.main()

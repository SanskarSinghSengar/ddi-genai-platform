"""Focused tests for sparse graph batching and severity training utilities."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = PROJECT_ROOT / "data" / "raw" / "train.csv"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.molecular.batching import batch_graphs  # noqa: E402
from ddi_platform.molecular.graph import smiles_to_graph  # noqa: E402
from ddi_platform.molecular.severity import DDISeverityModel  # noqa: E402
from ddi_platform.training.severity import (  # noqa: E402
    SeverityTrainingConfig,
    compute_class_weights,
    fit_severity_model,
)
from ddi_platform.training.severity_data import (  # noqa: E402
    CLASS_NAMES,
    SeverityRecord,
    canonical_pair,
    grouped_fold_indices,
    load_severity_records,
    select_smoke_indices,
)


class SeverityTrainingTests(unittest.TestCase):
    def test_canonical_pair_is_order_independent(self) -> None:
        self.assertEqual(canonical_pair(" CCO ", "CCN"), canonical_pair("CCN", "CCO"))

    def test_grouped_folds_are_deterministic_and_leak_free(self) -> None:
        records = [
            SeverityRecord("1", "CCO", "CCN", "Major", 0),
            SeverityRecord("2", "CCN", "CCO", "Moderate", 1),
            SeverityRecord("3", "CCC", "CO", "Minor", 2),
            SeverityRecord("4", "C", "N", "Major", 0),
            SeverityRecord("5", "CC", "O", "Minor", 2),
        ]
        train_a, validation_a, fold_ids_a = grouped_fold_indices(records, 0, seed=17)
        train_b, validation_b, fold_ids_b = grouped_fold_indices(records, 0, seed=17)
        self.assertEqual((train_a, validation_a, fold_ids_a), (train_b, validation_b, fold_ids_b))
        train_pairs = {records[index].pair_key for index in train_a}
        validation_pairs = {records[index].pair_key for index in validation_a}
        self.assertFalse(train_pairs.intersection(validation_pairs))
        self.assertEqual(fold_ids_a[0], fold_ids_a[1])

    def test_sparse_graph_batch_offsets_edges_and_preserves_graph_ids(self) -> None:
        graphs = [smiles_to_graph("CCO"), smiles_to_graph("c1ccncc1")]
        batch = batch_graphs(graphs)
        self.assertEqual(batch.num_graphs, 2)
        self.assertEqual(batch.x.shape[0], sum(graph.num_atoms for graph in graphs))
        self.assertTrue(torch.all(batch.edge_index >= 0).item())
        self.assertTrue(torch.all(batch.edge_index < batch.x.shape[0]).item())
        self.assertEqual(batch.graph_ids.tolist(), [0] * graphs[0].num_atoms + [1] * graphs[1].num_atoms)
        self.assertEqual(batch.edge_index.shape[1], sum(graph.edge_index.shape[1] for graph in graphs))

    def test_zero_edge_graph_batching(self) -> None:
        graphs = [smiles_to_graph("[Na+]"), smiles_to_graph("CCO")]
        batch = batch_graphs(graphs)
        self.assertEqual(tuple(batch.edge_index.shape), (2, 4))
        self.assertEqual(tuple(batch.edge_attr.shape), (4, 4))
        self.assertEqual(batch.graph_ids.tolist(), [0, 1, 1, 1])

    def test_multicomponent_graph_batching(self) -> None:
        graph = smiles_to_graph("CC.O")
        batch = batch_graphs([graph, smiles_to_graph("[He]")])
        self.assertEqual(graph.num_components, 2)
        self.assertEqual(set(batch.component_id[: graph.num_atoms].tolist()), {0, 1})
        self.assertEqual(int(batch.graph_ids[-1]), 1)

    def test_gnn_returns_one_embedding_per_batched_graph(self) -> None:
        model = DDISeverityModel().eval()
        batch = batch_graphs([smiles_to_graph("CCO"), smiles_to_graph("CC.O")])
        with torch.inference_mode():
            embeddings = model.shared_gnn.forward_batch(batch)
        self.assertEqual(tuple(embeddings.shape), (2, 64))
        self.assertTrue(torch.isfinite(embeddings).all().item())

    def test_pair_encoder_receives_batched_embedding_dimensions(self) -> None:
        model = DDISeverityModel().eval()
        batch_a = batch_graphs([smiles_to_graph("CCO"), smiles_to_graph("CCN")])
        batch_b = batch_graphs([smiles_to_graph("CO"), smiles_to_graph("CN")])
        observed = []
        handle = model.pair_encoder.register_forward_pre_hook(
            lambda _module, inputs: observed.append((tuple(inputs[0].shape), tuple(inputs[1].shape)))
        )
        with torch.inference_mode():
            model(batch_a, batch_b)
        handle.remove()
        self.assertEqual(observed, [((2, 64), (2, 64))])

    def test_severity_model_output_and_finite_logits(self) -> None:
        model = DDISeverityModel().eval()
        graph_a = batch_graphs([smiles_to_graph("CCO"), smiles_to_graph("CCN")])
        graph_b = batch_graphs([smiles_to_graph("CO"), smiles_to_graph("CN")])
        with torch.inference_mode():
            logits = model(graph_a, graph_b)
        self.assertEqual(tuple(logits.shape), (2, 3))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_class_weights_use_only_passed_training_targets(self) -> None:
        weights, counts = compute_class_weights([0, 0, 0, 1, 2])
        self.assertEqual(counts.tolist(), [3, 1, 1])
        expected = torch.tensor([5.0 / 9.0, 5.0 / 3.0, 5.0 / 3.0])
        torch.testing.assert_close(weights, expected)

    def test_cpu_forward(self) -> None:
        model = DDISeverityModel().cpu().eval()
        batch_a = batch_graphs([smiles_to_graph("CCO")]).to(torch.device("cpu"))
        batch_b = batch_graphs([smiles_to_graph("CCN")]).to(torch.device("cpu"))
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(batch_a, batch_b)
        self.assertEqual(logits.device.type, "cpu")
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertTrue(torch.isfinite(logits).all().item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_forward(self) -> None:
        device = torch.device("cuda")
        model = DDISeverityModel().to(device).eval()
        batch_a = batch_graphs([smiles_to_graph("CCO")]).to(device)
        batch_b = batch_graphs([smiles_to_graph("CCN")]).to(device)
        with torch.inference_mode():
            logits = model(batch_a, batch_b)
        self.assertEqual(logits.device.type, "cuda")
        self.assertEqual(tuple(logits.shape), (1, 3))
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_real_data_one_epoch_smoke_and_checkpoint(self) -> None:
        records = load_severity_records(TRAIN_CSV)
        train_indices, validation_indices, _ = grouped_fold_indices(records, 0, seed=42)
        tiny_train_indices = select_smoke_indices(records, train_indices, per_class=1)

        tiny_validation_indices = []
        validation_pairs = set()
        for index in validation_indices:
            record = records[index]
            if record.pair_key not in validation_pairs:
                tiny_validation_indices.append(index)
                validation_pairs.add(record.pair_key)
            if len(tiny_validation_indices) == 3:
                break
        tiny_train = [records[index] for index in tiny_train_indices]
        tiny_validation = [records[index] for index in tiny_validation_indices]
        self.assertEqual(len(tiny_train), 3)
        self.assertEqual(len(tiny_validation), 3)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            smoke_device = "cuda" if torch.cuda.is_available() else "cpu"
            result = fit_severity_model(
                tiny_train,
                tiny_validation,
                config=SeverityTrainingConfig(
                    epochs=1,
                    batch_size=3,
                    learning_rate=1e-3,
                    weight_decay=1e-4,
                    seed=42,
                    device=smoke_device,
                    amp=True,
                ),
                fold=0,
                checkpoint_path=root / "severity.pt",
                result_path=root / "severity.json",
            )
            self.assertTrue(torch.isfinite(torch.tensor(result["epochs"][0]["train_loss"])))
            self.assertTrue(torch.isfinite(torch.tensor(result["best_validation_metrics"]["macro_f1"])))
            self.assertEqual(len(result["best_validation_metrics"]["per_class"]), len(CLASS_NAMES))
            self.assertTrue((root / "severity.pt").is_file())
            self.assertTrue((root / "severity.json").is_file())
            self.assertEqual(result["device"], smoke_device)
            self.assertEqual(result["amp_enabled"], smoke_device == "cuda")


if __name__ == "__main__":
    unittest.main()

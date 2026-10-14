"""Unit tests for multi-task DDI heads, losses, batching, and checkpointing."""

from __future__ import annotations

import csv
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddi_platform.molecular.batching import batch_graphs  # noqa: E402
from ddi_platform.molecular.graph import smiles_to_graph  # noqa: E402
from ddi_platform.training.multitask import (  # noqa: E402
    LossWeights,
    MultiTaskDDIModel,
    compute_multitask_loss,
    compute_severity_class_weights,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
    MultiTaskTrainingConfig,
    fit_multitask_model,
)
from ddi_platform.training.multitask_data import (  # noqa: E402
    CLASS_NAMES,
    MultiTaskBatch,
    collate_multitask_records,
    prepare_multitask_data,
)


def _make_batch(batch_size: int = 3) -> MultiTaskBatch:
    graph_values = [smiles_to_graph(smiles) for smiles in ("CCO", "CCN", "c1ccncc1")[:batch_size]]
    return MultiTaskBatch(
        graph_a=batch_graphs(graph_values),
        graph_b=batch_graphs(list(reversed(graph_values))),
        pharmacology_a=torch.randn(batch_size, 115),
        pharmacology_b=torch.randn(batch_size, 115),
        severity_targets=torch.tensor([index % 3 for index in range(batch_size)], dtype=torch.long),
        binary_targets=torch.randint(0, 2, (batch_size, 50), dtype=torch.int64).float(),
        prr_targets=torch.rand(batch_size, 50),
        prr_mask=torch.rand(batch_size, 50) > 0.3,
    )


def _write_training_csv(path: Path, row_count: int = 20) -> None:
    base_columns = [
        "Pair_ID", "SMILES_A", "SMILES_B", "Severity",
        "Indication_A", "Indication_B", "Warning_A", "Warning_B",
        "CYP450_Enzymes_A", "CYP450_Enzymes_B",
    ]
    binary_columns = [f"Target_Binary_event_{index}" for index in range(50)]
    prr_columns = [f"Target_PRR_event_{index}" for index in range(50)]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(base_columns + binary_columns + prr_columns)
        for index in range(row_count):
            row = [
                f"P{index}",
                "C" * (index + 1),
                "N" + "C" * (index + 1),
                CLASS_NAMES[index % 3],
                f"indication treatment condition uniqueindicationmarker{index}",
                f"indication response profile uniqueindicationmarker{index}",
                f"monitor patient carefully uniquewarningmarker{index}",
                f"avoid prolonged use uniquewarningmarker{index}",
                "CYP3A4, CYP2D6" if index % 2 else "CYP2C9",
                "CYP2D6",
            ]
            row.extend(str((index + target) % 2) for target in range(50))
            row.extend(
                "" if target == index % 50 else ("0" if target == (index + 1) % 50 else "1.25")
                for target in range(50)
            )
            writer.writerow(row)


class MultiTaskTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        seed_everything(31)
        cls.batch = _make_batch()
        cls.model = MultiTaskDDIModel().cpu().eval()

    def test_forward_output_shapes_and_finite_values(self) -> None:
        with torch.inference_mode():
            outputs = self.model(
                self.batch.graph_a,
                self.batch.pharmacology_a,
                self.batch.graph_b,
                self.batch.pharmacology_b,
            )
        self.assertEqual(tuple(outputs["severity_logits"].shape), (3, 3))
        self.assertEqual(tuple(outputs["binary_logits"].shape), (3, 50))
        self.assertEqual(tuple(outputs["prr_values"].shape), (3, 50))
        self.assertTrue(all(torch.isfinite(value).all().item() for value in outputs.values()))

    def test_forward_is_symmetric_for_all_task_heads(self) -> None:
        with torch.inference_mode():
            ab = self.model(
                self.batch.graph_a, self.batch.pharmacology_a,
                self.batch.graph_b, self.batch.pharmacology_b,
            )
            ba = self.model(
                self.batch.graph_b, self.batch.pharmacology_b,
                self.batch.graph_a, self.batch.pharmacology_a,
            )
        for name in ab:
            torch.testing.assert_close(ab[name], ba[name], rtol=0.0, atol=0.0)

    def test_losses_are_finite_and_backward_reaches_all_heads(self) -> None:
        model = MultiTaskDDIModel().cpu().train()
        outputs = model(
            self.batch.graph_a, self.batch.pharmacology_a,
            self.batch.graph_b, self.batch.pharmacology_b,
        )
        class_weights = compute_severity_class_weights(self.batch.severity_targets)
        losses = compute_multitask_loss(
            outputs,
            self.batch,
            class_weights,
            LossWeights(severity=1.0, binary=0.5, prr=0.25),
        )
        self.assertTrue(all(torch.isfinite(loss).item() for loss in losses.values()))
        losses["total"].backward()
        for head in (model.severity_head, model.binary_head, model.prr_head):
            self.assertIsNotNone(head.weight.grad)
            self.assertTrue(torch.isfinite(head.weight.grad).all().item())

    def test_masked_prr_loss_ignores_missing_invalid_and_nonpositive_values(self) -> None:
        batch = self.batch
        targets = batch.prr_targets.clone()
        mask = batch.prr_mask.clone()
        targets[0, 0] = float("nan")
        mask[0, 0] = False
        outputs = {
            "severity_logits": torch.zeros(3, 3, requires_grad=True),
            "binary_logits": torch.zeros(3, 50, requires_grad=True),
            "prr_values": torch.zeros(3, 50, requires_grad=True),
        }
        masked_batch = MultiTaskBatch(
            batch.graph_a, batch.graph_b, batch.pharmacology_a, batch.pharmacology_b,
            batch.severity_targets, batch.binary_targets, targets, mask,
        )
        losses = compute_multitask_loss(outputs, masked_batch, torch.ones(3))
        self.assertTrue(torch.isfinite(losses["prr"]).item())
        losses["total"].backward()
        self.assertIsNotNone(outputs["prr_values"].grad)

    def test_all_masked_prr_targets_produce_zero_finite_loss(self) -> None:
        outputs = {
            "severity_logits": torch.zeros(3, 3),
            "binary_logits": torch.zeros(3, 50),
            "prr_values": torch.randn(3, 50),
        }
        batch = MultiTaskBatch(
            self.batch.graph_a, self.batch.graph_b,
            self.batch.pharmacology_a, self.batch.pharmacology_b,
            self.batch.severity_targets, self.batch.binary_targets,
            torch.zeros(3, 50), torch.zeros(3, 50, dtype=torch.bool),
        )
        losses = compute_multitask_loss(outputs, batch, torch.ones(3))
        self.assertEqual(losses["prr"].item(), 0.0)
        self.assertTrue(torch.isfinite(losses["total"]).item())

    def test_cpu_forward(self) -> None:
        model = MultiTaskDDIModel().cpu().eval()
        with torch.inference_mode():
            outputs = model(
                self.batch.graph_a, self.batch.pharmacology_a,
                self.batch.graph_b, self.batch.pharmacology_b,
            )
        self.assertTrue(all(value.device.type == "cpu" for value in outputs.values()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_forward(self) -> None:
        device = torch.device("cuda")
        model = MultiTaskDDIModel().to(device).eval()
        batch = self.batch.to(device)
        with torch.inference_mode():
            outputs = model(
                batch.graph_a, batch.pharmacology_a,
                batch.graph_b, batch.pharmacology_b,
            )
        self.assertTrue(all(value.device.type == "cuda" for value in outputs.values()))
        self.assertEqual(tuple(outputs["binary_logits"].shape), (3, 50))

    def test_checkpoint_save_and_load_restores_predictions(self) -> None:
        model = MultiTaskDDIModel().cpu().eval()
        inputs = (
            self.batch.graph_a, self.batch.pharmacology_a,
            self.batch.graph_b, self.batch.pharmacology_b,
        )
        with torch.inference_mode():
            expected = model(*inputs)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, model, epoch=2, configuration={"seed": 9})
            restored = MultiTaskDDIModel().cpu().eval()
            checkpoint = load_checkpoint(path, restored)
            with torch.inference_mode():
                actual = restored(*inputs)
        self.assertEqual(checkpoint["epoch"], 2)
        self.assertEqual(checkpoint["configuration"]["seed"], 9)
        for name in expected:
            torch.testing.assert_close(expected[name], actual[name], rtol=0.0, atol=0.0)

    def test_seed_behavior_is_reproducible(self) -> None:
        seed_everything(123)
        first = (random.random(), np.random.random(), torch.rand(3))
        seed_everything(123)
        second = (random.random(), np.random.random(), torch.rand(3))
        self.assertEqual(first[:2], second[:2])
        torch.testing.assert_close(first[2], second[2], rtol=0.0, atol=0.0)

    def test_data_split_is_pair_grouped_and_targets_are_batched(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            _write_training_csv(path)
            data = prepare_multitask_data(path, seed=42, n_splits=5, validation_fold=0)
            train_pairs = {record.pair_key for record in data.train.records}
            validation_pairs = {record.pair_key for record in data.validation.records}
            self.assertFalse(train_pairs & validation_pairs)
            batch = collate_multitask_records(data.train.records[:2])
            self.assertEqual(tuple(batch.graph_a.graph_ids.shape), (batch.graph_a.x.shape[0],))
            self.assertEqual(tuple(batch.pharmacology_a.shape), (2, 115))
            self.assertEqual(tuple(batch.binary_targets.shape), (2, 50))
            self.assertEqual(tuple(batch.prr_targets.shape), (2, 50))
            self.assertFalse(batch.prr_mask.all().item())
            indication_vocab = data.pharmacology_adapter.vectorizers["indication"].vocabulary_
            warning_vocab = data.pharmacology_adapter.vectorizers["warning"].vocabulary_
            for index in data.validation_indices:
                self.assertNotIn(f"uniqueindicationmarker{index}", indication_vocab)
                self.assertNotIn(f"uniquewarningmarker{index}", warning_vocab)

    def test_explicit_inner_split_fits_preprocessing_on_inner_train_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            _write_training_csv(path, row_count=20)
            train_indices = tuple(range(16))
            validation_indices = tuple(range(16, 20))
            data = prepare_multitask_data(
                path,
                n_splits=5,
                validation_fold=1,
                explicit_train_indices=train_indices,
                explicit_validation_indices=validation_indices,
            )
            self.assertEqual(data.train_indices, train_indices)
            self.assertEqual(data.validation_indices, validation_indices)
            self.assertFalse(
                {record.pair_key for record in data.train.records}
                & {record.pair_key for record in data.validation.records}
            )
            vocab = data.pharmacology_adapter.vectorizers["indication"].vocabulary_
            for index in validation_indices:
                self.assertNotIn(f"uniqueindicationmarker{index}", vocab)

    def test_validation_metrics_scheduler_and_early_stopping_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "train.csv"
            _write_training_csv(path, row_count=20)
            data = prepare_multitask_data(path, seed=42, n_splits=5, validation_fold=0)
            config = MultiTaskTrainingConfig(
                epochs=2,
                batch_size=8,
                device="cpu",
                amp=False,
                n_splits=5,
                validation_fold=0,
                checkpoint_selection_metric="severity_macro_f1",
                early_stopping_patience=1,
                early_stopping_min_delta=0.001,
                scheduler_name="reduce_on_plateau",
                scheduler_metric="severity_macro_f1",
                scheduler_mode="max",
            )
            result = fit_multitask_model(
                data,
                config=config,
                checkpoint_path=root / "selection.pt",
            )
            self.assertIsNotNone(result["best_epoch"])
            self.assertGreaterEqual(result["best_epoch"], 1)
            self.assertLessEqual(result["best_epoch"], config.epochs)
            self.assertLessEqual(len(result["history"]), config.epochs)
            for epoch in result["history"]:
                self.assertEqual(set(epoch["train"]), {"total", "severity", "binary", "prr"})
                self.assertEqual(set(epoch["validation"]), {"total", "severity", "binary", "prr"})
                metrics = epoch["validation_metrics"]
                self.assertIn("severity_accuracy", metrics)
                self.assertIn("severity_macro_f1", metrics)
                self.assertEqual(set(metrics["severity_per_class"]["Minor"]), {"precision", "recall", "f1"})
                self.assertIn("binary_micro_f1_at_0_5", metrics)
                self.assertIn("prr_masked_rmse", metrics)

    def test_full_data_training_and_submission_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.csv"
            test_path = root / "test.csv"
            template_path = root / "sample_submission.csv"
            output_path = root / "submission.csv"
            checkpoint_path = root / "model.pt"
            _write_training_csv(train_path, row_count=12)

            # Full-data mode must not invoke fold assignment and must retain every row.
            with patch("ddi_platform.training.multitask_data.assign_pair_folds", side_effect=AssertionError("fold assignment called")):
                prepared = prepare_multitask_data(train_path, n_splits=1)
            self.assertEqual(len(prepared.train), 12)
            self.assertEqual(len(prepared.validation), 0)
            self.assertEqual(prepared.train_indices, tuple(range(12)))
            self.assertEqual(prepared.validation_indices, ())

            fit_multitask_model(
                prepared,
                config=MultiTaskTrainingConfig(
                    epochs=1, batch_size=12, device="cpu", amp=False,
                    n_splits=1, validation_fold=0,
                ),
                checkpoint_path=checkpoint_path,
                dataset_path=train_path,
            )
            saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            for key in ("timestamp_utc", "python_version", "pytorch_version", "cuda_available", "gpu_name", "git_commit", "dataset_path", "model_configuration"):
                self.assertIn(key, saved["metadata"])
            self.assertEqual(saved["metadata"]["dataset_path"], str(train_path.resolve()))

            input_columns = [
                "Pair_ID", "SMILES_A", "SMILES_B", "Indication_A", "Indication_B",
                "Warning_A", "Warning_B", "CYP450_Enzymes_A", "CYP450_Enzymes_B",
            ]
            test_rows = [
                ["T0", "CCO", "CCN", "indication", "response", "monitor", "avoid", "CYP3A4", "CYP2D6"],
                ["T1", "c1ccncc1", "CCO", "indication", "response", "monitor", "avoid", "CYP2C9", "CYP2D6"],
            ]
            with test_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(input_columns)
                writer.writerows(test_rows)
            binary_columns = [f"Target_Binary_event_{index}" for index in range(50)]
            prr_columns = [f"Target_PRR_event_{index}" for index in range(50)]
            submission_columns = ["Pair_ID", "Severity", *binary_columns, *prr_columns]
            with template_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(submission_columns)
                writer.writerows([[row[0], *([""] * (len(submission_columns) - 1))] for row in test_rows])

            sys.path.insert(0, str(ROOT / "scripts"))
            from predict_multitask_submission import generate_submission

            result = generate_submission(
                checkpoint_path, train_path, test_path, template_path, output_path,
                device_request="cpu", batch_size=2,
            )
            with output_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                generated_rows = list(reader)
                self.assertEqual(reader.fieldnames, submission_columns)
            self.assertEqual(result["rows"], 2)
            self.assertEqual([row["Pair_ID"] for row in generated_rows], ["T0", "T1"])
            self.assertTrue(all(row["Severity"] in CLASS_NAMES for row in generated_rows))
            self.assertTrue(all(row[column] in {"0", "1"} for row in generated_rows for column in binary_columns))
            self.assertTrue(all(np.isfinite(float(row[column])) for row in generated_rows for column in prr_columns))


if __name__ == "__main__":
    unittest.main()

"""Run the frozen five-fold focal-loss severity baseline sequentially."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.device import get_device_info, resolve_device  # noqa: E402
from ddi_platform.molecular.severity import DDISeverityModel  # noqa: E402
from ddi_platform.training.severity import (  # noqa: E402
    SeverityTrainingConfig,
    train_severity_fold,
)
from ddi_platform.training.severity_data import (  # noqa: E402
    CLASS_NAMES,
    class_counts,
    grouped_fold_indices,
    load_severity_records,
)


DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
CHECKPOINT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints" / "severity_5fold"
RESULT_DIR = PROJECT_ROOT / "artifacts" / "training" / "severity_5fold"
SUMMARY_PATH = PROJECT_ROOT / "artifacts" / "training" / "severity_5fold_summary.json"
REPORT_PATH = PROJECT_ROOT / "docs" / "severity_5fold_results.md"
FOLDS = tuple(range(5))
CONFIG = SeverityTrainingConfig(
    epochs=5,
    batch_size=8,
    learning_rate=1e-3,
    weight_decay=1e-4,
    seed=42,
    device="cuda",
    amp=True,
    loss="focal",
    focal_gamma=2.0,
    num_workers=0,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_preflight() -> dict[str, Any]:
    """Read train.csv and verify all five deterministic pair-grouped folds."""
    resolve_device("cuda")
    records = load_severity_records(DATASET_PATH)
    row_fold_assignments: list[int | None] = [None] * len(records)
    seen_validation_pairs: set[tuple[str, str]] = set()
    fold_details: list[dict[str, Any]] = []

    for fold in FOLDS:
        train_indices, validation_indices, fold_ids = grouped_fold_indices(
            records, fold, seed=CONFIG.seed, num_folds=len(FOLDS)
        )
        for row_index, assigned_fold in enumerate(fold_ids):
            previous = row_fold_assignments[row_index]
            if previous is not None and previous != assigned_fold:
                raise RuntimeError("Fold assignments changed between split calls")
            row_fold_assignments[row_index] = assigned_fold

        train_pairs = {records[index].pair_key for index in train_indices}
        validation_pairs = {records[index].pair_key for index in validation_indices}
        if train_pairs.intersection(validation_pairs):
            raise RuntimeError(f"Fold {fold} has unordered pair leakage")
        if seen_validation_pairs.intersection(validation_pairs):
            raise RuntimeError("A pair group was assigned to more than one validation fold")
        seen_validation_pairs.update(validation_pairs)

        fold_details.append(
            {
                "fold": fold,
                "training_rows": len(train_indices),
                "validation_rows": len(validation_indices),
                "training_groups": len(train_pairs),
                "validation_groups": len(validation_pairs),
                "training_class_counts": class_counts([records[i] for i in train_indices]),
                "validation_class_counts": class_counts(
                    [records[i] for i in validation_indices]
                ),
            }
        )

    if any(fold is None for fold in row_fold_assignments):
        raise RuntimeError("At least one row did not receive a fold assignment")
    all_pairs = {record.pair_key for record in records}
    if seen_validation_pairs != all_pairs:
        raise RuntimeError("Validation folds do not cover every canonical pair group")

    import csv

    with DATASET_PATH.open("r", encoding="utf-8", newline="") as handle:
        column_count = len(csv.DictReader(handle).fieldnames or ())

    model = DDISeverityModel()
    device_info = get_device_info()
    if not device_info["cuda_available"]:
        raise RuntimeError("CUDA availability changed during fold preflight")
    return {
        "dataset": {
            "path": str(DATASET_PATH),
            "rows": len(records),
            "columns": column_count,
            "sha256": _sha256_file(DATASET_PATH),
            "unique_unordered_pair_groups": len(all_pairs),
        },
        "folds": fold_details,
        "split": {
            "strategy": "deterministic 5-fold grouped split by canonical unordered raw-SMILES pair",
            "canonical_pair": "tuple(sorted((SMILES_A.strip(), SMILES_B.strip())))",
            "assignment": "sha256 ddi-pair-fold-v1, first 8 digest bytes modulo 5",
            "seed": CONFIG.seed,
            "pair_leakage_verified": True,
            "validation_rows_partitioned_once": True,
        },
        "model_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "gpu": device_info,
        "configuration": {
            "folds": len(FOLDS),
            "epochs": CONFIG.epochs,
            "batch_size": CONFIG.batch_size,
            "learning_rate": CONFIG.learning_rate,
            "weight_decay": CONFIG.weight_decay,
            "seed": CONFIG.seed,
            "device": CONFIG.device,
            "amp": CONFIG.amp,
            "loss": CONFIG.loss,
            "focal_gamma": CONFIG.focal_gamma,
            "classes": list(CLASS_NAMES),
            "Contraindication": "excluded: zero training examples",
        },
    }


def _format_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{name} {counts[name]}" for name in CLASS_NAMES)


def _per_fold_summary(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result["best_validation_metrics"]
    peak = max(
        epoch["peak_cuda_memory_bytes"] or 0 for epoch in result["epochs"]
    )
    mean_epoch_seconds = float(np.mean([epoch["epoch_seconds"] for epoch in result["epochs"]]))
    mean_throughput = float(
        np.mean([epoch["training_rows_per_second"] for epoch in result["epochs"]])
    )
    return {
        "fold": result["fold"],
        "training_rows": result["training_rows"],
        "validation_rows": result["validation_rows"],
        "training_groups": result["training_pair_groups"],
        "validation_groups": result["validation_pair_groups"],
        "training_class_counts": result["training_class_counts"],
        "validation_class_counts": result["validation_class_counts"],
        "best_epoch": result["best_epoch"],
        "best_validation_macro_f1": metrics["macro_f1"],
        "accuracy": metrics["accuracy"],
        "weighted_f1": metrics["weighted_f1"],
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "training_runtime_seconds": result["runtime_seconds"],
        "mean_epoch_seconds": mean_epoch_seconds,
        "mean_training_rows_per_second": mean_throughput,
        "peak_cuda_memory_bytes": peak,
        "checkpoint_path": result["checkpoint_path"],
        "result_json_path": str(RESULT_DIR / f"severity_fold{result['fold']}_focal.json"),
    }


def _build_markdown(summary: dict[str, Any]) -> str:
    folds = summary["per_fold_results"]
    lines = [
        "# Five-Fold Molecular Severity Baseline",
        "",
        "## Experiment configuration",
        "",
        "- Architecture: one shared two-layer `MolecularGNNEncoder` for both drugs, "
        "`SymmetricDrugPairEncoder`, and a three-class severity head.",
        "- Loss: class-weighted multiclass focal loss; `gamma = 2.0`; alpha weights are "
        "computed independently from each training fold only.",
        "- Validation: deterministic five-fold grouping by `tuple(sorted((SMILES_A.strip(), "
        "SMILES_B.strip())))`, assigned by the documented SHA-256 pair-fold rule (seed 42). "
        "The same pair group is kept wholly in train or validation.",
        "- Hyperparameters: 5 epochs, batch size 8, learning rate 0.001, weight decay "
        "0.0001, seed 42, CUDA, AMP enabled.",
        "- Classes: Major, Moderate, Minor. Contraindication is excluded because it has "
        "zero training examples and is not learnable in this experiment.",
        "- Data: training CSV only; no external data or test labels were used.",
        "",
        "## Per-fold results",
        "",
        "Class counts are shown as Major / Moderate / Minor. Class metric cells are "
        "precision / recall / F1.",
        "",
        "| Fold | Train rows / groups | Validation rows / groups | Train counts | Val counts | Best epoch | Macro F1 | Accuracy | Major P/R/F1 | Moderate P/R/F1 | Minor P/R/F1 | Runtime (s) | Peak CUDA (MiB) |",
        "|---:|---:|---:|---|---|---:|---:|---:|---|---|---|---:|---:|",
    ]
    for fold in folds:
        per_class = fold["per_class"]
        def prf(name: str) -> str:
            values = per_class[name]
            return f"{values['precision']:.3f}/{values['recall']:.3f}/{values['f1']:.3f}"

        lines.append(
            f"| {fold['fold']} | {fold['training_rows']} / {fold['training_groups']} "
            f"| {fold['validation_rows']} / {fold['validation_groups']} "
            f"| {_format_counts(fold['training_class_counts'])} "
            f"| {_format_counts(fold['validation_class_counts'])} "
            f"| {fold['best_epoch']} | {fold['best_validation_macro_f1']:.5f} "
            f"| {fold['accuracy']:.5f} | {prf('Major')} | {prf('Moderate')} | {prf('Minor')} "
            f"| {fold['training_runtime_seconds']:.2f} "
            f"| {fold['peak_cuda_memory_bytes'] / (1024 ** 2):.1f} |"
        )

    aggregates = summary["aggregate_metrics"]
    lines.extend(
        [
            "",
            "## Aggregate results",
            "",
            f"- Macro F1: **{aggregates['macro_f1']['mean']:.5f} ± {aggregates['macro_f1']['std']:.5f}** (population standard deviation across folds).",
            f"- Accuracy: **{aggregates['accuracy']['mean']:.5f}** mean across folds.",
            f"- Major F1: **{aggregates['class_f1']['Major']['mean']:.5f} ± {aggregates['class_f1']['Major']['std']:.5f}**.",
            f"- Moderate F1: **{aggregates['class_f1']['Moderate']['mean']:.5f} ± {aggregates['class_f1']['Moderate']['std']:.5f}**.",
            f"- Minor F1: **{aggregates['class_f1']['Minor']['mean']:.5f} ± {aggregates['class_f1']['Minor']['std']:.5f}**.",
            f"- Total training wall time: {summary['total_wall_clock_training_seconds']:.2f} seconds.",
            f"- Mean epoch time: {summary['mean_epoch_seconds']:.2f} seconds.",
            f"- Mean training throughput: {summary['mean_training_rows_per_second']:.2f} rows/second.",
            f"- Maximum CUDA allocation: {summary['maximum_cuda_memory_bytes'] / (1024 ** 2):.1f} MiB.",
            "",
            "## Aggregate confusion matrix",
            "",
            "Rows are actual labels; columns are predicted labels. Class order: Major, Moderate, Minor.",
            "",
            "```text",
            json.dumps(summary["aggregate_confusion_matrix"], indent=2),
            "```",
            "",
            "## Limitations",
            "",
            "- These are internal pair-grouped validation results on this dataset; they do not establish performance on new datasets, unseen drugs, or unseen chemical scaffolds.",
            "- Pair grouping blocks exact unordered raw-SMILES pair leakage, but drugs and related scaffolds can occur across folds; alternate SMILES encodings of the same molecule may not share a raw-SMILES key.",
            "- Contraindication has no training examples and was not evaluated or predicted.",
            "- Conflicting row labels for repeated pairs are retained; grouping prevents those rows from crossing folds but does not remove label ambiguity.",
            "- Fold metrics vary; report mean and fold standard deviation rather than treating one best fold as a generalization estimate.",
            "",
            f"Per-fold JSON and checkpoints are listed in `{SUMMARY_PATH.relative_to(PROJECT_ROOT).as_posix()}`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_experiment(*, preflight_only: bool = False) -> dict[str, Any]:
    preflight = build_preflight()
    print("PREFLIGHT")
    print(json.dumps(preflight, indent=2, ensure_ascii=False))
    if preflight_only:
        return preflight

    results: list[dict[str, Any]] = []
    wall_start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    for fold in FOLDS:
        logging.getLogger(__name__).info("Starting frozen focal-loss fold %d/%d", fold, len(FOLDS) - 1)
        result = train_severity_fold(
            DATASET_PATH,
            fold=fold,
            config=CONFIG,
            checkpoint_dir=CHECKPOINT_DIR,
            result_dir=RESULT_DIR,
        )
        results.append(result)
        logging.getLogger(__name__).info(
            "Fold %d complete: best_epoch=%d macro_f1=%.5f accuracy=%.5f",
            fold,
            result["best_epoch"],
            result["best_validation_metrics"]["macro_f1"],
            result["best_validation_metrics"]["accuracy"],
        )

    total_wall_seconds = time.perf_counter() - wall_start
    finished_at = datetime.now(timezone.utc).isoformat()
    per_fold = [_per_fold_summary(result) for result in results]
    macro_values = np.array([fold["best_validation_macro_f1"] for fold in per_fold])
    accuracy_values = np.array([fold["accuracy"] for fold in per_fold])
    class_f1_values = {
        name: np.array([fold["per_class"][name]["f1"] for fold in per_fold])
        for name in CLASS_NAMES
    }
    aggregate_confusion = np.sum(
        np.array([fold["confusion_matrix"] for fold in per_fold], dtype=np.int64), axis=0
    ).tolist()
    all_epoch_results = [epoch for result in results for epoch in result["epochs"]]
    summary: dict[str, Any] = {
        "experiment": "five_fold_molecular_severity_focal_baseline",
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "configuration": preflight["configuration"],
        "model": {
            "architecture": "shared MolecularGNNEncoder + SymmetricDrugPairEncoder + linear severity head",
            "parameter_count": preflight["model_parameter_count"],
        },
        "dataset_metadata": preflight["dataset"],
        "validation_metadata": preflight["split"],
        "per_fold_results": per_fold,
        "aggregate_metrics": {
            "macro_f1": {"mean": float(macro_values.mean()), "std": float(macro_values.std(ddof=0))},
            "accuracy": {"mean": float(accuracy_values.mean()), "std": float(accuracy_values.std(ddof=0))},
            "class_f1": {
                name: {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
                for name, values in class_f1_values.items()
            },
        },
        "aggregate_confusion_matrix": aggregate_confusion,
        "confusion_matrix_class_order": list(CLASS_NAMES),
        "total_wall_clock_training_seconds": total_wall_seconds,
        "mean_epoch_seconds": float(np.mean([epoch["epoch_seconds"] for epoch in all_epoch_results])),
        "mean_training_rows_per_second": float(
            np.mean([epoch["training_rows_per_second"] for epoch in all_epoch_results])
        ),
        "maximum_cuda_memory_bytes": max(
            int(epoch["peak_cuda_memory_bytes"] or 0) for epoch in all_epoch_results
        ),
        "standard_deviation_method": "population standard deviation (ddof=0) across five folds",
        "contraindication_status": "excluded; zero training examples, not learnable or evaluated",
        "summary_json_path": str(SUMMARY_PATH),
        "report_path": str(REPORT_PATH),
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_PATH.write_text(_build_markdown(summary), encoding="utf-8")
    print("FIVE_FOLD_SUMMARY")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Human-readable report: {REPORT_PATH}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Print and verify fold counts without starting training.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_experiment(preflight_only=args.preflight_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

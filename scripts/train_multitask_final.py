"""Train the final multimodal DDI model on all labeled rows (explicit invocation only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.training.multitask import MultiTaskTrainingConfig, fit_multitask_model  # noqa: E402
from ddi_platform.training.multitask_data import _load_training_rows, prepare_multitask_data  # noqa: E402
from ddi_platform.training.pharmacology_data import PharmacologyConfig  # noqa: E402

BEST_RUN = PROJECT_ROOT / "artifacts/runs/multitask_5fold_longer_50ep_20261014"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/checkpoints/multitask_final_20261014"
SELECTED_EPOCHS = [18, 31, 17, 17, 21]


def _median_lr_schedule() -> list[float]:
    schedules = []
    for fold in range(5):
        history_path = BEST_RUN / f"fold_{fold}" / "training_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8"))
        schedule = history["selected_learning_rate_schedule"]
        if len(schedule) != SELECTED_EPOCHS[fold]:
            raise ValueError(f"Fold {fold} selected LR schedule length is inconsistent")
        schedules.append([float(lr) for lr in schedule])
    epochs = sorted(SELECTED_EPOCHS)[len(SELECTED_EPOCHS) // 2]
    # At each epoch, replay the median LR among folds that reached that epoch.
    return [
        sorted(schedule[epoch] for schedule in schedules if len(schedule) > epoch)[
            len([schedule for schedule in schedules if len(schedule) > epoch]) // 2
        ]
        for epoch in range(epochs)
    ]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=PROJECT_ROOT / "data/raw/train.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and show the immutable output plan.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {args.output_dir}")
    if not args.train_csv.is_file() or not (BEST_RUN / "run_manifest.json").is_file():
        raise FileNotFoundError("Training CSV or winning experiment artifacts are missing")
    training_rows, binary_columns, prr_columns = _load_training_rows(args.train_csv)
    if len(training_rows) != 15284:
        raise ValueError(f"Expected 15,284 labeled rows, found {len(training_rows)}")
    winning_manifest = json.loads((BEST_RUN / "run_manifest.json").read_text(encoding="utf-8"))
    dataset_sha256 = _sha256(args.train_csv)
    if dataset_sha256 != winning_manifest["dataset_sha256"]:
        raise ValueError("train.csv does not match the dataset used by the winning OOF experiment")
    schedule = _median_lr_schedule()
    config = MultiTaskTrainingConfig(
        epochs=len(schedule), batch_size=8, learning_rate=1e-3, weight_decay=1e-4,
        seed=42, device=args.device, amp=True, gradient_clip_norm=1.0,
        num_workers=0, n_splits=1, validation_fold=0,
        severity_loss_weight=1.0, severity_class_weight_power=1.0,
        binary_loss_weight=1.0, prr_loss_weight=1.0,
        checkpoint_selection_metric="severity_macro_f1", early_stopping_patience=None,
        scheduler_name="none",
    )
    plan = {
        "training_rows": len(training_rows),
        "validation_rows": 0,
        "epoch_rule": "median of selected fold epochs [18,31,17,17,21] = 18",
        "lr_rule": "per-epoch median of winning-run selected inner-validation LR schedules",
        "configuration": asdict(config),
        "learning_rates": schedule,
        "preprocessing": asdict(PharmacologyConfig(projection_method="truncated_svd")),
        "dataset_sha256": dataset_sha256,
        "binary_target_count": len(binary_columns),
        "prr_target_count": len(prr_columns),
        "outputs": [
            str(args.output_dir / "model.pt"),
            str(args.output_dir / "pharmacology_adapter.pkl"),
            str(args.output_dir / "configuration.json"),
            str(args.output_dir / "preprocessing_metadata.json"),
        ],
        "full_data_model_validation_metrics": None,
    }
    print(json.dumps(plan, indent=2))
    if args.dry_run:
        return 0

    data = prepare_multitask_data(
        args.train_csv, seed=42, n_splits=1, validation_fold=0,
        pharmacology_config=PharmacologyConfig(projection_method="truncated_svd"),
    )
    if len(data.train) != 15284 or len(data.validation):
        raise ValueError(f"Expected all 15,284 rows for training, got train={len(data.train)}, validation={len(data.validation)}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_configuration = {
        "experiment": "multitask_final_full_data_20261014",
        "training": asdict(config),
        "epoch_rule": plan["epoch_rule"],
        "learning_rate_rule": plan["lr_rule"],
        "learning_rates": schedule,
        "source_experiment": str(BEST_RUN.relative_to(PROJECT_ROOT)),
    }
    result = fit_multitask_model(
        data, config=config, checkpoint_path=args.output_dir / "model.pt",
        dataset_path=args.train_csv, checkpoint_selection=False,
        fixed_learning_rates=schedule,
        checkpoint_configuration=checkpoint_configuration,
        checkpoint_metadata={"training_rows": len(data.train), "validation_rows": 0,
                            "binary_target_columns": list(data.binary_target_columns),
                            "prr_target_columns": list(data.prr_target_columns)},
    )
    with (args.output_dir / "pharmacology_adapter.pkl").open("wb") as handle:
        pickle.dump(data.pharmacology_adapter, handle, protocol=pickle.HIGHEST_PROTOCOL)
    (args.output_dir / "configuration.json").write_text(json.dumps({**plan, "result": result}, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "preprocessing_metadata.json").write_text(json.dumps({
        "method": "TruncatedSVD", "fit_scope": "all labeled training rows only",
        "adapter_file": "pharmacology_adapter.pkl", "config": asdict(data.pharmacology_adapter.config),
    }, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Train the multimodal multi-task DDI model."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.training.multitask import (  # noqa: E402
    MultiTaskTrainingConfig,
    fit_multitask_model,
)
from ddi_platform.training.multitask_data import prepare_multitask_data  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the multimodal multi-task DDI model."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=PROJECT_ROOT / "data/raw/train.csv",
    )
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument(
        "--full-train",
        action="store_true",
        help="Train on all training rows without a validation split.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic mixed precision on CUDA.",
    )
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--severity-loss-weight", type=float, default=1.0)
    parser.add_argument("--binary-loss-weight", type=float, default=1.0)
    parser.add_argument("--prr-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "artifacts/checkpoints/multitask/model.pt",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.full_train:
        # Single-split mode explicitly bypasses pair-fold assignment.
        n_splits = 1
        validation_fold = 0
    else:
        n_splits = 5
        validation_fold = args.fold

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = MultiTaskTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        amp=args.amp,
        gradient_clip_norm=args.gradient_clip_norm,
        num_workers=args.num_workers,
        n_splits=n_splits,
        validation_fold=validation_fold,
        severity_loss_weight=args.severity_loss_weight,
        binary_loss_weight=args.binary_loss_weight,
        prr_loss_weight=args.prr_loss_weight,
    )

    data = prepare_multitask_data(
        args.train_csv,
        seed=args.seed,
        n_splits=config.n_splits,
        validation_fold=config.validation_fold,
    )

    result = fit_multitask_model(
        data,
        config=config,
        checkpoint_path=args.checkpoint,
        dataset_path=args.train_csv,
    )

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

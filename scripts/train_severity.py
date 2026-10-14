"""Train one pair-grouped fold of the severity-only molecular model."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ddi_platform.training.severity import (  # noqa: E402
    SeverityTrainingConfig,
    train_severity_fold,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train one deterministic pair-grouped fold of the molecular severity model."
    )
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "data/raw/train.csv")
    parser.add_argument("--fold", type=int, default=0, choices=range(5))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--loss", choices=("weighted_ce", "focal"), default="weighted_ce"
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable CUDA automatic mixed precision (default: enabled on CUDA).",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "artifacts/checkpoints/severity")
    parser.add_argument("--result-dir", type=Path, default=PROJECT_ROOT / "artifacts/training")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = SeverityTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        amp=args.amp,
        loss=args.loss,
        focal_gamma=args.focal_gamma,
        num_workers=args.num_workers,
    )
    result = train_severity_fold(
        args.dataset,
        fold=args.fold,
        config=config,
        checkpoint_dir=args.checkpoint_dir,
        result_dir=args.result_dir,
    )
    print(
        f"Fold {args.fold} complete: best validation macro F1="
        f"{result['best_validation_macro_f1']:.5f} "
        f"(epoch {result['best_epoch']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

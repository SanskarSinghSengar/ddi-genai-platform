"""Command-line entry point for one selected classical baseline fold."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

from ddi_platform.logging_config import configure_logging

from .config import DEFAULT_CONFIG, BaselineConfig, load_baseline_config
from .experiment import run_one_fold


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-csv", type=Path, help="Override the configured training CSV path")
    parser.add_argument("--output-dir", type=Path, help="Override the configured artifacts directory")
    parser.add_argument("--fold", type=int, help="Run only this validation fold (default: configured fold 0)")
    parser.add_argument("--seed", type=int, help="Override the configured fold/model seed")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(args.log_level, "json")
    logger = logging.getLogger("ddi_platform.baseline")
    try:
        config: BaselineConfig = load_baseline_config(args.config)
        if args.train_csv:
            config = replace(config, train_csv=args.train_csv.resolve())
        if args.output_dir:
            config = replace(config, output_dir=args.output_dir.resolve())
        if args.fold is not None:
            config = replace(config, validation_fold=args.fold)
        if args.seed is not None:
            config = replace(config, seed=args.seed)
        if not 0 <= config.validation_fold < config.n_splits:
            raise ValueError(f"fold must be in [0, {config.n_splits})")
        logger.info("Baseline configuration: %s", config)
        result = run_one_fold(config)
        print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
        return 0
    except Exception:
        logger.exception("Classical baseline fold failed")
        return 1

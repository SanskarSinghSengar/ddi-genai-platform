from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from ddi_platform.baseline.splitting import assign_pair_folds  # noqa: E402


SOURCE_DEFAULT = ROOT / "artifacts/runs/multitask_5fold_longer_50ep_repro_20261020_01"
OUTPUT_DEFAULT = Path(__file__).resolve().parents[1] / "runs/existing_multimodal_20261020_01"
SOURCE_FILES = (
    "scripts/train_multitask_5fold_repro.py",
    "src/ddi_platform/training/multitask.py",
    "src/ddi_platform/training/multitask_data.py",
    "src/ddi_platform/training/pharmacology_data.py",
)
FOLD_ARTIFACTS = (
    "model.pt", "selection_model.pt", "configuration.json", "training_history.json",
    "validation_metrics.json", "pharmacology_adapter.pkl", "selection_pharmacology_adapter.pkl",
    "preprocessing_metadata.json", "selection_preprocessing_metadata.json",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and stage the archived multimodal OOF run.")
    parser.add_argument("--source-run", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--train-csv", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DEFAULT)
    args = parser.parse_args()
    source, csv_path, out = args.source_run.resolve(), args.train_csv.resolve(), args.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing comparison artifacts: {out}")
    manifest = json.loads((source / "run_manifest.json").read_text(encoding="utf-8"))
    archive = np.load(source / "oof_predictions.npz", allow_pickle=False)
    frame = pd.read_csv(csv_path)
    data_sha = digest(csv_path)
    if manifest.get("dataset_sha256") != data_sha:
        raise ValueError("Archived model dataset SHA-256 does not match the current training CSV")
    if not np.array_equal(frame["Pair_ID"].astype(str).to_numpy(), archive["pair_ids"]):
        raise ValueError("Archived OOF Pair_ID order does not match the current CSV row order")

    binary_columns = [c for c in frame.columns if c.startswith("Target_Binary_")]
    prr_columns = [c for c in frame.columns if c.startswith("Target_PRR_")]
    if binary_columns != archive["binary_target_columns"].tolist():
        raise ValueError("Binary target order differs from archived predictions")
    if prr_columns != archive["prr_target_columns"].tolist():
        raise ValueError("PRR target order differs from archived predictions")
    severity_names = archive["severity_class_names"].tolist()
    severity_ids = frame["Severity"].map({name: index for index, name in enumerate(severity_names)})
    if severity_ids.isna().any() or not np.array_equal(severity_ids.to_numpy(), archive["severity_target"]):
        raise ValueError("Archived severity labels or class order differ from the CSV")
    binary = frame[binary_columns].to_numpy(dtype=np.int8)
    if not np.array_equal(binary, archive["binary_targets"]):
        raise ValueError("Archived binary labels differ from the CSV")
    prr_raw = frame[prr_columns].to_numpy(dtype=np.float32)
    prr_mask = np.isfinite(prr_raw) & (prr_raw > 0)
    prr = np.nan_to_num(prr_raw, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.array_equal(prr, archive["prr_targets"]):
        raise ValueError("Archived PRR labels differ from CSV after the recorded float32 conversion")
    if not np.array_equal(prr_mask, archive["prr_mask"]):
        raise ValueError("Archived PRR observation mask differs from the CSV")

    expected_fold = assign_pair_folds(
        frame["SMILES_A"].astype(str).to_numpy(), frame["SMILES_B"].astype(str).to_numpy(),
        seed=int(manifest["validation"]["seed"]), n_splits=int(manifest["validation"]["n_splits"]),
    )
    if not np.array_equal(expected_fold, archive["fold"]):
        raise ValueError("Archived folds differ from deterministic unordered-pair fold assignment")
    fold_counts = np.bincount(expected_fold, minlength=5).tolist()
    expected_counts = manifest["validation"]["expected_outer_fold_rows"]
    if fold_counts != expected_counts:
        raise ValueError(f"Fold row counts differ: got {fold_counts}, expected {expected_counts}")
    if not all(np.isfinite(archive[k]).all() for k in ("severity_probabilities", "binary_probabilities", "prr_predictions")):
        raise ValueError("Archived OOF predictions contain non-finite values")
    if np.any(archive["severity_probabilities"] < 0) or not np.allclose(archive["severity_probabilities"].sum(1), 1, atol=1e-5):
        raise ValueError("Archived severity scores are not valid probability rows")
    if np.any((archive["binary_probabilities"] < 0) | (archive["binary_probabilities"] > 1)):
        raise ValueError("Archived binary scores are outside [0, 1]")

    code_hashes = {}
    commit = manifest.get("git_commit")
    for relative in SOURCE_FILES:
        result = subprocess.run(["git", "show", f"{commit}:{relative}"], cwd=ROOT,
                                check=False, capture_output=True)
        if result.returncode:
            raise ValueError(f"Cannot verify archived source at commit {commit}: {relative}")
        code_hashes[relative] = hashlib.sha256(result.stdout).hexdigest()

    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source / "oof_predictions.npz", out / "oof_predictions.npz")
    shutil.copy2(source / "oof_metrics.json", out / "archived_oof_metrics.json")
    for fold in range(5):
        fold_source = source / f"fold_{fold}"
        fold_dest = out / f"fold_{fold}"
        fold_dest.mkdir()
        for name in FOLD_ARTIFACTS:
            path = fold_source / name
            if path.exists():
                shutil.copy2(path, fold_dest / name)
    shutil.copy2(source / "run_manifest.json", out / "source_run_manifest.json")
    result = {
        "status": "verified_and_staged",
        "source_run": str(source),
        "source_git_commit": commit,
        "source_files_at_commit_sha256": code_hashes,
        "train_csv": str(csv_path),
        "train_csv_sha256": data_sha,
        "rows": len(frame),
        "pair_groups": int(len({tuple(sorted((a.strip(), b.strip()))) for a, b in zip(frame.SMILES_A, frame.SMILES_B, strict=True)})),
        "fold_counts": fold_counts,
        "pair_ids_row_aligned": True,
        "outer_folds_exact": True,
        "severity_targets_exact": True,
        "binary_targets_exact": True,
        "prr_targets_exact_after_float32_conversion": True,
        "prr_positive_mask_exact": True,
        "prediction_arrays_finite": True,
        "staged_dir": str(out),
    }
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

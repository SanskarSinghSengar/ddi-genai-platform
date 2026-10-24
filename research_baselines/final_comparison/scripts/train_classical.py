from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[3]
BASELINE = ROOT / "research_baselines/feature_attentive_gatv2"
SCRIPT_DIR = BASELINE / "scripts"
import sys
sys.path.insert(0, str(SCRIPT_DIR))
from common import grouped_inner_split, pair_fold, load_prepared  # noqa: E402


OUTER_FOLDS = 5
FEATURE_SETS = {
    "morgan": ("morgan",),
    "maccs": ("maccs",),
    "physchem": ("descriptors",),
    "fingerprints": ("morgan", "maccs"),
    "all": ("morgan", "maccs", "descriptors"),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _symmetric_pair_block(drug_features: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    a, b = drug_features[pairs[:, 0]], drug_features[pairs[:, 1]]
    return np.concatenate((a + b, np.abs(a - b), a * b), axis=1).astype(np.float32, copy=False)


def pair_design(arrays, rows: np.ndarray, feature_set: str, descriptor_scaler: StandardScaler | None) -> np.ndarray:
    pieces = []
    pairs = arrays["pairs"][rows]
    for name in FEATURE_SETS[feature_set]:
        values = arrays[name]
        if name == "descriptors" and descriptor_scaler is not None:
            values = descriptor_scaler.transform(values).astype(np.float32)
        pieces.append(_symmetric_pair_block(values, pairs))
    return np.concatenate(pieces, axis=1)


def _classifier(seed: int):
    return ExtraTreesClassifier(n_estimators=25, criterion="gini", max_features="sqrt",
        max_depth=14, max_leaf_nodes=256, min_samples_leaf=4, class_weight="balanced",
        random_state=seed, n_jobs=4)


def _regressor(seed: int):
    return ExtraTreesRegressor(n_estimators=10, criterion="squared_error", max_features=0.5,
        max_depth=12, max_leaf_nodes=256, min_samples_leaf=4, random_state=seed, n_jobs=4)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ExtraTrees classical DDI references on deterministic grouped folds.")
    parser.add_argument("--train-csv", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--prepared-dir", type=Path, default=BASELINE / "data/processed")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runs/classical_extratrees_20261024_01")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    csv_path, prepared_dir, out = args.train_csv.resolve(), args.prepared_dir.resolve(), args.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {out}")
    frame = pd.read_csv(csv_path)
    data_sha = _sha256(csv_path)
    meta, arrays = load_prepared(prepared_dir)
    if meta.get("source_sha256") != data_sha:
        raise ValueError("Prepared chemistry features do not match train.csv")
    if len(frame) != len(arrays["pairs"]):
        raise ValueError("Prepared pair rows do not align with train.csv")
    pair_smiles = arrays["smiles"][arrays["pairs"]]
    csv_pair_smiles = frame[["SMILES_A", "SMILES_B"]].astype(str).to_numpy()
    if not np.array_equal(pair_smiles, csv_pair_smiles):
        raise ValueError("Prepared pair row ordering differs from train.csv")
    severity_names = list(meta["severity_labels"])
    binary_columns, prr_columns = list(meta["binary_columns"]), list(meta["prr_columns"])
    y_severity = arrays["y_severity"].astype(np.int64)
    y_binary = arrays["y_binary"].astype(np.int8)
    y_prr = arrays["y_prr"].astype(np.float32)
    prr_mask = y_prr > 0
    assignment = np.asarray([pair_fold(a, b, args.seed, OUTER_FOLDS) for a, b in pair_smiles], dtype=np.int8)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "model": "classical ExtraTrees severity and independent per-label binary classifiers; positive-only masked ExtraTrees PRR regressors",
        "seed": args.seed, "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(csv_path), "dataset_sha256": data_sha, "rows": len(frame),
        "fold_protocol": "ddi-pair-fold-v1; seed 42; unordered raw-SMILES pair; outer folds 0..4",
        "inner_protocol": "same seed-42 pair hashes; stop fold=(outer fold+1)%5; fixed estimators require no hyperparameter selection; final estimators fit all outer-training rows",
        "feature_sets": FEATURE_SETS,
        "severity_configuration": {"n_estimators": 200, "max_depth": 14, "max_leaf_nodes": 256, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": "balanced"},
        "binary_configuration": {"estimator": "one ExtraTreesClassifier per target", "n_estimators": 25, "max_depth": 14, "max_leaf_nodes": 256, "min_samples_leaf": 4, "max_features": "sqrt", "class_weight": "balanced per target using outer-training labels only", "threshold": 0.5},
        "prr_configuration": {"estimator": "one ExtraTreesRegressor per target", "n_estimators": 10, "max_depth": 12, "max_leaf_nodes": 256, "min_samples_leaf": 4, "max_features": 0.5, "target": "positive-only log1p(PRR); fit-scope train mean/std; inverse with expm1 and clip at zero"},
        "runtime": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "device": "cpu"},
        "fold_results": [], "feature_ablation_scope": "severity head only; fixed ExtraTrees estimator across feature subsets",
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    n = len(frame)
    severity_prob = np.full((n, len(severity_names)), np.nan, dtype=np.float32)
    binary_prob = np.full((n, len(binary_columns)), np.nan, dtype=np.float32)
    prr_pred = np.full((n, len(prr_columns)), np.nan, dtype=np.float32)
    ablation_prob = {name: np.full((n, len(severity_names)), np.nan, dtype=np.float32)
                     for name in FEATURE_SETS if name != "all"}
    fold_results = []

    for fold in range(OUTER_FOLDS):
        start = time.perf_counter()
        fold_dir = out / f"fold_{fold}"
        fold_dir.mkdir()
        validation = np.flatnonzero(assignment == fold)
        outer_train = np.flatnonzero(assignment != fold)
        fit_inner, stop_inner = grouped_inner_split(outer_train, pair_smiles, args.seed, fold, OUTER_FOLDS)
        scaler = StandardScaler().fit(arrays["descriptors"][np.unique(arrays["pairs"][outer_train])])
        x_train = pair_design(arrays, outer_train, "all", scaler)
        x_validation = pair_design(arrays, validation, "all", scaler)

        severity_model = ExtraTreesClassifier(n_estimators=200, criterion="gini", max_features="sqrt",
            max_depth=14, max_leaf_nodes=256, min_samples_leaf=4, class_weight="balanced",
            random_state=args.seed + fold, n_jobs=4)
        severity_model.fit(x_train, y_severity[outer_train])
        sev_prob_raw = severity_model.predict_proba(x_validation)
        sev_prob = np.zeros((len(validation), len(severity_names)), dtype=np.float32)
        for col, class_id in enumerate(severity_model.classes_):
            sev_prob[:, int(class_id)] = sev_prob_raw[:, col]
        severity_prob[validation] = sev_prob

        binary_train = y_binary[outer_train]
        binary_models = []
        for label in range(binary_train.shape[1]):
            counts = np.bincount(binary_train[:, label].astype(np.int64), minlength=2)
            if np.any(counts == 0):
                raise ValueError(f"Binary target {binary_columns[label]!r} is single-class in outer training fold {fold}")
            estimator = _classifier(args.seed + fold * 100 + label)
            estimator.fit(x_train, binary_train[:, label])
            pos_col = int(np.flatnonzero(estimator.classes_ == 1)[0]) if np.any(estimator.classes_ == 1) else None
            binary_prob[validation, label] = estimator.predict_proba(x_validation)[:, pos_col] if pos_col is not None else 0.0
            binary_models.append(estimator)
            if (label + 1) % 10 == 0:
                print(json.dumps({"fold": fold, "head": "binary", "labels_fit": label + 1}), flush=True)

        prr_models = []
        for target in range(len(prr_columns)):
            observed_rows = outer_train[prr_mask[outer_train, target]]
            target_log = np.log1p(y_prr[observed_rows, target]).astype(np.float32)
            if len(observed_rows) == 0:
                raise ValueError(f"PRR target {prr_columns[target]!r} has no positive outer-training examples in fold {fold}")
            target_mean, target_scale = float(target_log.mean()), float(target_log.std())
            if target_scale <= 1e-8 or not np.isfinite(target_scale):
                target_scale = 1.0
            estimator = _regressor(args.seed + fold * 100 + target)
            estimator.fit(x_train[prr_mask[outer_train, target]], (target_log - target_mean) / target_scale)
            predicted_log = estimator.predict(x_validation) * target_scale + target_mean
            prr_pred[validation, target] = np.maximum(np.expm1(predicted_log), 0).astype(np.float32)
            prr_models.append({"estimator": estimator, "log_mean": target_mean, "log_scale": target_scale})
            if (target + 1) % 10 == 0:
                print(json.dumps({"fold": fold, "head": "prr", "targets_fit": target + 1}), flush=True)

        # Targeted severity ablations use the same outer folds and estimator.
        for feature_set in ablation_prob:
            xa = pair_design(arrays, outer_train, feature_set, scaler)
            xv = pair_design(arrays, validation, feature_set, scaler)
            model = ExtraTreesClassifier(n_estimators=100, criterion="gini", max_features="sqrt",
                max_depth=14, max_leaf_nodes=256, min_samples_leaf=4, class_weight="balanced",
                random_state=args.seed + fold, n_jobs=4)
            model.fit(xa, y_severity[outer_train])
            p_raw = model.predict_proba(xv)
            p = np.zeros((len(validation), len(severity_names)), dtype=np.float32)
            for col, class_id in enumerate(model.classes_):
                p[:, int(class_id)] = p_raw[:, col]
            ablation_prob[feature_set][validation] = p
            joblib.dump(model, fold_dir / f"severity_ablation_{feature_set}.joblib", compress=3)

        joblib.dump({"severity": severity_model, "binary": binary_models, "prr": prr_models,
                     "severity_names": severity_names, "binary_columns": binary_columns,
                     "prr_columns": prr_columns, "feature_set": "all",
                     "descriptor_scaler": scaler}, fold_dir / "classical_models.joblib", compress=3)
        (fold_dir / "configuration.json").write_text(json.dumps({
            "seed": args.seed, "fold": fold, "fit_rows": len(outer_train),
            "inner_selection_rows": len(fit_inner), "inner_stop_rows": len(stop_inner),
            "validation_rows": len(validation), "feature_dimension": int(x_train.shape[1]),
            "descriptor_scaler_fit_scope": "unique drugs in outer-training pairs",
            "threshold": 0.5, "hyperparameter_tuning": "none; fixed documented estimators",
        }, indent=2), encoding="utf-8")
        fold_result = {"fold": fold, "fit_rows": len(outer_train), "inner_fit_rows": len(fit_inner),
                       "inner_stop_rows": len(stop_inner), "validation_rows": len(validation),
                       "duration_seconds": time.perf_counter() - start}
        fold_results.append(fold_result)
        manifest["fold_results"] = fold_results
        manifest["status"] = "running"
        (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(json.dumps({"fold": fold, **fold_result}), flush=True)

    if any(not np.isfinite(x).all() for x in [severity_prob, binary_prob, prr_pred, *ablation_prob.values()]):
        raise FloatingPointError("One or more OOF prediction arrays are incomplete or non-finite")
    np.savez_compressed(out / "oof_predictions.npz", row_index=np.arange(n), fold=assignment,
        severity_prob=severity_prob, binary_prob=binary_prob, prr_pred=prr_pred)
    np.savez_compressed(out / "severity_ablation_predictions.npz", row_index=np.arange(n), fold=assignment,
        **{name: probs for name, probs in ablation_prob.items()})
    manifest["status"] = "completed"
    manifest["total_training_seconds"] = float(sum(item["duration_seconds"] for item in fold_results))
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "completed", "output_dir": str(out),
                      "folds": [item["fold"] for item in fold_results]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

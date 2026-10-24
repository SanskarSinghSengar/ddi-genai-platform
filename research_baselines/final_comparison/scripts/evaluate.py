from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score,
                             recall_score, roc_auc_score, average_precision_score)


ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = BASE / "runs"
T_CRIT_95_DF4 = 2.7764451051977987


def _load_gatv2(path: Path, folds: np.ndarray, n: int):
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("selected_folds") != list(range(5)):
        raise ValueError("GATv2 run is not a complete selected-fold run")
    out = {"severity_prob": np.full((n, 3), np.nan, dtype=np.float32),
           "binary_prob": np.full((n, 50), np.nan, dtype=np.float32),
           "prr_pred": np.full((n, 50), np.nan, dtype=np.float32)}
    for f in range(5):
        z = np.load(path / f"fold_{f}" / "validation_predictions.npz", allow_pickle=False)
        rows = z["row_index"]
        if not np.array_equal(folds[rows], np.full(len(rows), f)):
            raise ValueError(f"GATv2 fold {f} prediction rows do not match expected groups")
        for key in out:
            out[key][rows] = z[{"severity_prob":"severity_prob", "binary_prob":"binary_prob", "prr_pred":"prr_pred"}[key]]
    return out, manifest


def _load_classical(path: Path, folds: np.ndarray, n: int):
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise ValueError("Classical run is incomplete")
    z = np.load(path / "oof_predictions.npz", allow_pickle=False)
    if not np.array_equal(z["row_index"], np.arange(n)) or not np.array_equal(z["fold"], folds):
        raise ValueError("Classical OOF row or fold assignments mismatch")
    return {k: z[k] for k in ("severity_prob", "binary_prob", "prr_pred")}, manifest


def _metric_block(y_s, p_s, y_b, p_b, y_r, p_r, mask_r, class_names, binary_names, prr_names=None):
    pred_s = p_s.argmax(axis=1)
    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_s, pred_s, labels=labels, zero_division=0)
    binary_pred = p_b >= 0.5
    b_precision, b_recall, b_f1, b_support = precision_recall_fscore_support(
        y_b, binary_pred, average=None, zero_division=0)
    valid_error = p_r[mask_r].astype(np.float64) - y_r[mask_r].astype(np.float64)
    prr_names = prr_names or [f"target_{i}" for i in range(y_r.shape[1])]
    prr_by_target = {}
    for j, name in enumerate(prr_names):
        m = mask_r[:, j]
        error = p_r[m, j].astype(np.float64) - y_r[m, j].astype(np.float64)
        prr_by_target[name] = {"valid_positive_entries": int(m.sum()),
                               "masked_rmse": float(np.sqrt(np.mean(error ** 2))) if m.any() else None,
                               "masked_mae": float(np.mean(np.abs(error))) if m.any() else None}
    per_binary = {}
    auc_values, ap_values = [], []
    for i, name in enumerate(binary_names):
        valid_classes = np.unique(y_b[:, i])
        auc = float(roc_auc_score(y_b[:, i], p_b[:, i])) if len(valid_classes) == 2 else None
        ap = float(average_precision_score(y_b[:, i], p_b[:, i])) if np.any(y_b[:, i] == 1) else None
        if auc is not None: auc_values.append(auc)
        if ap is not None: ap_values.append(ap)
        per_binary[name] = {"precision": float(b_precision[i]), "recall": float(b_recall[i]),
                            "f1": float(b_f1[i]), "support": int(b_support[i]),
                            "predicted_positive": int(binary_pred[:, i].sum()),
                            "auroc": auc, "auprc_average_precision": ap,
                            "positive_support": int(y_b[:, i].sum()),
                            "negative_support": int((y_b[:, i] == 0).sum())}
    return {
        "rows": int(len(y_s)),
        "severity": {"accuracy": float(accuracy_score(y_s, pred_s)),
                     "macro_f1": float(f1_score(y_s, pred_s, labels=labels, average="macro", zero_division=0)),
                     "labels": class_names,
                     "predicted_counts": {name: int((pred_s == i).sum()) for i, name in enumerate(class_names)},
                     "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                                          "f1": float(f1[i]), "support": int(support[i])}
                                   for i, name in enumerate(class_names)},
                     "confusion_matrix_true_rows_predicted_columns": confusion_matrix(y_s, pred_s, labels=labels).tolist()},
        "binary": {"threshold": 0.5, "micro_f1": float(f1_score(y_b, binary_pred, average="micro", zero_division=0)),
                   "macro_f1": float(f1_score(y_b, binary_pred, average="macro", zero_division=0)),
                   "micro_precision": float(precision_score(y_b, binary_pred, average="micro", zero_division=0)),
                   "micro_recall": float(recall_score(y_b, binary_pred, average="micro", zero_division=0)),
                   "true_positive_count": int(y_b.sum()), "predicted_positive_count": int(binary_pred.sum()),
                   "valid_entries": int(y_b.size), "per_label": per_binary,
                   "micro_auroc": float(roc_auc_score(y_b.ravel(), p_b.ravel())) if len(np.unique(y_b)) == 2 else None,
                   "micro_auprc_average_precision": float(average_precision_score(y_b.ravel(), p_b.ravel())) if np.any(y_b == 1) else None,
                   "macro_auroc_supported_labels": float(np.mean(auc_values)) if auc_values else None,
                   "macro_auprc_supported_labels": float(np.mean(ap_values)) if ap_values else None,
                   "auroc_supported_label_count": len(auc_values), "auprc_supported_label_count": len(ap_values)},
        "prr": {"definition": "RMSE over entries with finite positive ground-truth PRR only; zeros/missing values excluded",
                "masked_rmse": float(np.sqrt(np.mean(valid_error ** 2))) if valid_error.size else None,
                "masked_mae": float(np.mean(np.abs(valid_error))) if valid_error.size else None,
                "valid_positive_entries": int(mask_r.sum()), "per_target": prr_by_target},
    }


def _fold_summary(blocks):
    result = {}
    for name in ("severity_accuracy", "severity_macro_f1", "binary_micro_f1", "binary_macro_f1",
                 "binary_micro_auroc", "binary_micro_auprc", "binary_macro_auroc", "binary_macro_auprc",
                 "prr_masked_rmse", "prr_masked_mae"):
        values = np.asarray([b[name] for b in blocks], dtype=np.float64)
        result[name] = {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
                        "min": float(values.min()), "max": float(values.max())}
    return result


def _paired_differences(model_fold_metrics):
    fields = ("severity_accuracy", "severity_macro_f1", "binary_micro_f1", "binary_macro_f1",
              "binary_micro_auroc", "binary_micro_auprc", "prr_masked_rmse")
    report = {}
    for left, right in combinations(model_fold_metrics, 2):
        report[f"{left}_minus_{right}"] = {}
        for field in fields:
            a = np.asarray([x[field] for x in model_fold_metrics[left]])
            b = np.asarray([x[field] for x in model_fold_metrics[right]])
            delta = a - b
            sd = float(delta.std(ddof=1))
            half = T_CRIT_95_DF4 * sd / np.sqrt(len(delta))
            report[f"{left}_minus_{right}"][field] = {
                "fold_differences": delta.tolist(), "mean_difference": float(delta.mean()),
                "sample_sd": sd, "descriptive_95pct_t_interval": [float(delta.mean()-half), float(delta.mean()+half)],
            }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate verified OOF predictions from the final model comparison.")
    parser.add_argument("--train-csv", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "research_baselines/feature_attentive_gatv2/data/processed")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--existing-run", type=Path, default=None)
    parser.add_argument("--gat-run", type=Path, default=None)
    parser.add_argument("--classical-run", type=Path, default=None)
    parser.add_argument("--additional-run", type=Path, default=None,
                        help="Optional run from train_additional_baselines.py")
    parser.add_argument("--output", type=Path, default=BASE / "metrics/comparison_metrics.json")
    args = parser.parse_args()
    frame = pd.read_csv(args.train_csv)
    prep = np.load(args.prepared_dir / "features.npz", allow_pickle=False)
    n = len(frame)
    if n != len(prep["pairs"]):
        raise ValueError("Prepared features are not row-aligned to the training CSV")
    class_names = sorted(frame["Severity"].dropna().unique().tolist())
    class_to_id = {name: i for i, name in enumerate(class_names)}
    y_severity = frame["Severity"].map(class_to_id).to_numpy(dtype=np.int64)
    binary_names = [c for c in frame.columns if c.startswith("Target_Binary_")]
    prr_names = [c for c in frame.columns if c.startswith("Target_PRR_")]
    y_binary = frame[binary_names].to_numpy(dtype=np.int8)
    prr_raw = frame[prr_names].to_numpy(dtype=np.float32)
    prr_mask = np.isfinite(prr_raw) & (prr_raw > 0)
    y_prr = np.nan_to_num(prr_raw, nan=0.0, posinf=0.0, neginf=0.0)
    pair_smiles = prep["smiles"][prep["pairs"]]
    from pathlib import Path as _Path
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "research_baselines/feature_attentive_gatv2/scripts"))
    from common import pair_fold
    folds = np.asarray([pair_fold(a, b, 42, 5) for a, b in pair_smiles], dtype=np.int8)

    existing_dir = args.existing_run.resolve() if args.existing_run else args.runs_dir / "existing_multimodal_20261020_01"
    archive = np.load(existing_dir / "oof_predictions.npz", allow_pickle=False)
    if not np.array_equal(archive["fold"], folds) or not np.array_equal(archive["pair_ids"], frame["Pair_ID"].astype(str).to_numpy()):
        raise ValueError("Existing multimodal predictions do not match this evaluation's rows/folds")
    class_map = {name: i for i, name in enumerate(archive["severity_class_names"].tolist())}
    existing_probs = archive["severity_probabilities"][:, [class_map[name] for name in class_names]]
    predictions = {"multimodal_gnn_text": {"severity_prob": existing_probs,
                   "binary_prob": archive["binary_probabilities"], "prr_pred": archive["prr_predictions"]}}
    manifests = {"multimodal_gnn_text": json.loads((existing_dir / "source_run_manifest.json").read_text(encoding="utf-8"))}

    gat_path = args.gat_run.resolve() if args.gat_run else args.runs_dir / "gatv2_corrected_grouped5_seed42_20261024_01"
    predictions["gatv2_corrected"] , manifests["gatv2_corrected"] = _load_gatv2(gat_path, folds, n)
    classical_path = args.classical_run.resolve() if args.classical_run else args.runs_dir / "classical_extratrees_20261024_01"
    predictions["classical_extratrees"], manifests["classical_extratrees"] = _load_classical(classical_path, folds, n)

    if args.additional_run is not None:
        add_path = args.additional_run.resolve()
        add_manifest = json.loads((add_path / "run_manifest.json").read_text(encoding="utf-8"))
        if add_manifest.get("status") != "completed":
            raise ValueError("Additional baseline run is incomplete")
        for model_name in ("fingerprint_logistic", "fingerprint_mlp"):
            z = np.load(add_path / f"{model_name}_oof.npz", allow_pickle=False)
            if not np.array_equal(z["row_index"], np.arange(n)) or not np.array_equal(z["fold"], folds):
                raise ValueError(f"{model_name} OOF row or fold assignments mismatch")
            predictions[model_name] = {k: z[k] for k in ("severity_prob", "binary_prob", "prr_pred")}
            manifests[model_name] = add_manifest

    metrics, fold_metrics, fold_detail = {}, {}, {}
    for model_name, pred in predictions.items():
        if any(not np.isfinite(pred[key]).all() for key in ("severity_prob", "binary_prob", "prr_pred")):
            raise ValueError(f"Non-finite or incomplete predictions for {model_name}")
        pooled = _metric_block(y_severity, pred["severity_prob"], y_binary, pred["binary_prob"],
                               y_prr, pred["prr_pred"], prr_mask, class_names, binary_names, prr_names)
        per_fold = []
        for fold in range(5):
            ids = np.flatnonzero(folds == fold)
            block = _metric_block(y_severity[ids], pred["severity_prob"][ids], y_binary[ids],
                                  pred["binary_prob"][ids], y_prr[ids], pred["prr_pred"][ids],
                                  prr_mask[ids], class_names, binary_names, prr_names)
            per_fold.append({"fold": fold, "severity_accuracy": block["severity"]["accuracy"],
                "severity_macro_f1": block["severity"]["macro_f1"], "severity": block["severity"],
                "binary_micro_f1": block["binary"]["micro_f1"], "binary_macro_f1": block["binary"]["macro_f1"],
                "binary_micro_auroc": block["binary"]["micro_auroc"],
                "binary_micro_auprc": block["binary"]["micro_auprc_average_precision"],
                "binary_macro_auroc": block["binary"]["macro_auroc_supported_labels"],
                "binary_macro_auprc": block["binary"]["macro_auprc_supported_labels"],
                "binary": block["binary"], "prr": block["prr"],
                "binary_predicted_positive_count": block["binary"]["predicted_positive_count"],
                "prr_masked_rmse": block["prr"]["masked_rmse"],
                "prr_valid_positive_entries": block["prr"]["valid_positive_entries"], "rows": block["rows"]})
        metrics[model_name] = {"pooled_oof": pooled, "folds": per_fold,
                               "fold_mean_sd": _fold_summary([{
                                   "severity_accuracy": x["severity_accuracy"], "severity_macro_f1": x["severity_macro_f1"],
                                   "binary_micro_f1": x["binary_micro_f1"], "binary_macro_f1": x["binary_macro_f1"],
                                   "binary_micro_auroc": x["binary_micro_auroc"],
                                   "binary_micro_auprc": x["binary_micro_auprc"],
                                   "binary_macro_auroc": x["binary_macro_auroc"],
                                   "binary_macro_auprc": x["binary_macro_auprc"],
                                   "prr_masked_rmse": x["prr_masked_rmse"],
                                   "prr_masked_mae": x["prr"]["masked_mae"]} for x in per_fold]),
                               "source_manifest": manifests[model_name]}
        fold_metrics[model_name] = per_fold

    ablation_path = classical_path / "severity_ablation_predictions.npz"
    az = np.load(ablation_path, allow_pickle=False)
    if not np.array_equal(az["fold"], folds):
        raise ValueError("Ablation OOF folds mismatch")
    ablations = {}
    for feature_set in ("morgan", "maccs", "physchem", "fingerprints"):
        p = az[feature_set]
        pooled = _metric_block(y_severity, p, y_binary, predictions["classical_extratrees"]["binary_prob"],
                               y_prr, predictions["classical_extratrees"]["prr_pred"], prr_mask,
                               class_names, binary_names)["severity"]
        per_fold = []
        for fold in range(5):
            ids = np.flatnonzero(folds == fold)
            blk = _metric_block(y_severity[ids], p[ids], y_binary[ids], predictions["classical_extratrees"]["binary_prob"][ids],
                                y_prr[ids], predictions["classical_extratrees"]["prr_pred"][ids], prr_mask[ids],
                                class_names, binary_names)["severity"]
            per_fold.append({"fold": fold, "accuracy": blk["accuracy"], "macro_f1": blk["macro_f1"], "per_class": blk["per_class"], "confusion_matrix": blk["confusion_matrix_true_rows_predicted_columns"]})
        ablations[feature_set] = {"feature_blocks": feature_set, "pooled_severity": pooled, "folds": per_fold}

    comparison_names = list(fold_metrics)
    paired = _paired_differences({name: [{
        "severity_accuracy": row["severity_accuracy"], "severity_macro_f1": row["severity_macro_f1"],
        "binary_micro_f1": row["binary_micro_f1"], "binary_macro_f1": row["binary_macro_f1"],
        "binary_micro_auroc": row["binary_micro_auroc"], "binary_micro_auprc": row["binary_micro_auprc"],
        "binary_macro_auroc": row["binary_macro_auroc"], "binary_macro_auprc": row["binary_macro_auprc"],
        "prr_masked_rmse": row["prr_masked_rmse"]} for row in fold_metrics[name]] for name in comparison_names})
    result = {"dataset": str(args.train_csv.resolve()), "rows": n, "folds": 5,
              "outer_split": "ddi-pair-fold-v1, seed 42, exact unordered raw-SMILES pair; same rows for all models",
              "severity_class_order": class_names, "binary_threshold": 0.5,
              "prr_mask": "finite and positive ground truth only; missing and zero targets excluded",
              "models": metrics, "classical_severity_feature_ablations": ablations,
              "paired_fold_differences": paired,
              "uncertainty_note": "Intervals are descriptive paired t intervals over only five fold-level differences; they are not strong evidence of statistical significance."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {"severity_accuracy": value["pooled_oof"]["severity"]["accuracy"],
                             "severity_macro_f1": value["pooled_oof"]["severity"]["macro_f1"],
                             "binary_micro_f1": value["pooled_oof"]["binary"]["micro_f1"],
                             "binary_macro_f1": value["pooled_oof"]["binary"]["macro_f1"],
                             "prr_masked_rmse": value["pooled_oof"]["prr"]["masked_rmse"]}
                      for name, value in metrics.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

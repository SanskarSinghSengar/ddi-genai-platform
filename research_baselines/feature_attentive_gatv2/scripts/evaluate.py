from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, precision_score,
                             recall_score)

from common import baseline_path, config, load_prepared


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate saved grouped-fold predictions without fitting anything.")
    ap.add_argument("--config", default=None); ap.add_argument("--prepared-dir", default=None); ap.add_argument("--run-dir", default=None); ap.add_argument("--output", default=None)
    ap.add_argument("--allow-partial", action="store_true", help="Allow smoke/subset runs that do not cover all rows and folds")
    args = ap.parse_args(); cfg = config(args.config)
    pdata = baseline_path(args.prepared_dir or cfg["data"]["prepared_dir"])
    run_dir = baseline_path(args.run_dir or cfg["data"]["output_dir"])
    meta, arr = load_prepared(pdata); ys, ps, yb, pb, yr, pr = [], [], [], [], [], []
    seen_rows = []; seen_folds = []
    for fp in sorted(run_dir.glob("fold_*/validation_predictions.npz")):
        pred = np.load(fp); ids = pred["row_index"]
        seen_rows.extend(ids.tolist()); seen_folds.append(int(fp.parent.name.split("_")[1]))
        ys.append(arr["y_severity"][ids]); ps.append(pred["severity_prob"])
        yb.append(arr["y_binary"][ids]); pb.append(pred["binary_prob"])
        yr.append(arr["y_prr"][ids]); pr.append(pred["prr_pred"])
    if not ys: raise FileNotFoundError(f"No validation predictions found under {run_dir}")
    if len(seen_rows) != len(set(seen_rows)):
        raise ValueError("A row appears in validation predictions more than once")
    if not args.allow_partial and (len(seen_rows) != len(arr["pairs"]) or sorted(seen_folds) != list(range(int(cfg["training"]["folds"])) )):
        raise ValueError("Incomplete grouped CV outputs; expected every training row and each configured fold")
    ysev, sev_prob = np.concatenate(ys), np.concatenate(ps); true_s, pred_s = ysev, sev_prob.argmax(1)
    yt, yp = np.concatenate(yb), np.concatenate(pb) >= 0.5
    yrt, yrp = np.concatenate(yr), np.concatenate(pr); mask = yrt > 0
    prec, rec, f1, support = precision_recall_fscore_support(true_s, pred_s, labels=np.arange(len(meta["severity_labels"])), zero_division=0)
    prr_rmse = float(np.sqrt(np.mean((yrt[mask] - yrp[mask]) ** 2))) if mask.any() else None
    per_binary = precision_recall_fscore_support(yt, yp, average=None, zero_division=0)
    report = {"dataset": meta["source"], "validation_rows": int(len(true_s)), "severity": {"accuracy": float(accuracy_score(true_s, pred_s)), "macro_f1": float(f1_score(true_s, pred_s, average="macro", zero_division=0)), "labels": meta["severity_labels"], "per_class": {label: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(support[i])} for i, label in enumerate(meta["severity_labels"])}, "confusion_matrix": confusion_matrix(true_s, pred_s, labels=np.arange(len(meta["severity_labels"]))).tolist()}, "binary": {"threshold": 0.5, "micro_f1": float(f1_score(yt, yp, average="micro", zero_division=0)), "micro_precision": float(precision_score(yt, yp, average="micro", zero_division=0)), "micro_recall": float(recall_score(yt, yp, average="micro", zero_division=0)), "per_label": {label: {"precision": float(per_binary[0][i]), "recall": float(per_binary[1][i]), "f1": float(per_binary[2][i]), "support": int(per_binary[3][i])} for i, label in enumerate(meta["binary_columns"])}}, "prr": {"masked_rmse_positive_truth_only": prr_rmse, "masked_mae_positive_truth_only": float(np.mean(np.abs(yrt[mask] - yrp[mask]))) if mask.any() else None, "positive_entries": int(mask.sum())}}
    report["folds"] = {}
    for fp in sorted(run_dir.glob("fold_*/validation_predictions.npz")):
        pred = np.load(fp); ids = pred["row_index"]; truth = arr["y_severity"][ids]
        labels_pred = pred["severity_prob"].argmax(axis=1)
        binary_true = arr["y_binary"][ids]; binary_pred = pred["binary_prob"] >= 0.5
        prr_true = arr["y_prr"][ids]; prr_pred = pred["prr_pred"]; prr_mask = prr_true > 0
        report["folds"][fp.parent.name] = {"validation_rows": int(len(ids)), "severity_accuracy": float(accuracy_score(truth, labels_pred)), "severity_macro_f1": float(f1_score(truth, labels_pred, average="macro", zero_division=0)), "binary_micro_f1_at_0_5": float(f1_score(binary_true, binary_pred, average="micro", zero_division=0)), "prr_positive_mask_count": int(prr_mask.sum()), "prr_masked_rmse": float(np.sqrt(np.mean((prr_true[prr_mask] - prr_pred[prr_mask]) ** 2))) if prr_mask.any() else None}
    report["evaluation_complete"] = len(seen_rows) == len(arr["pairs"]) and sorted(seen_folds) == list(range(int(cfg["training"]["folds"])))
    dest = baseline_path(args.output) if args.output else run_dir / "evaluation.json"
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"severity_accuracy": report["severity"]["accuracy"], "severity_macro_f1": report["severity"]["macro_f1"], "binary_micro_f1": report["binary"]["micro_f1"], "prr_masked_rmse": prr_rmse, "output": str(dest)}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())

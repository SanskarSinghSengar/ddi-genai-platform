from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parents[1]
GAT_BASELINE = ROOT / "research_baselines/feature_attentive_gatv2"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _execute(command: list[str], log: Path, label: str) -> None:
    print(f"[comparison] starting {label}; log={log}", flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8", newline="\n") as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{label} failed with exit code {result.returncode}; inspect {log}")
    print(f"[comparison] completed {label}", flush=True)


def _write_report(metrics_path: Path, comparison_dir: Path, report_path: Path) -> None:
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = []
    severity_best = max(report["models"], key=lambda n: report["models"][n]["pooled_oof"]["severity"]["macro_f1"])
    binary_best = max(report["models"], key=lambda n: report["models"][n]["pooled_oof"]["binary"]["micro_f1"])
    prr_best = min(report["models"], key=lambda n: report["models"][n]["pooled_oof"]["prr"]["masked_rmse"])
    names = {
        "multimodal_gnn_text": "Existing multimodal GNN + pharmacology text",
        "gatv2_corrected": "Corrected GATv2-inspired adaptation",
        "classical_extratrees": "Classical ExtraTrees",
    }
    for model, entry in report["models"].items():
        p = entry["pooled_oof"]
        fold = entry["fold_mean_sd"]
        rows.append(f"| {names[model]} | {p['severity']['accuracy']:.4f} | {p['severity']['macro_f1']:.4f} | {p['binary']['micro_f1']:.4f} | {p['binary']['macro_f1']:.4f} | {p['prr']['masked_rmse']:.4f} |")
    ablations = []
    for feature, entry in report["classical_severity_feature_ablations"].items():
        s = entry["pooled_severity"]
        ablations.append(f"| {feature} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} |")
    perclass = []
    confusion_rows = []
    binary_rows = []
    for model, entry in report["models"].items():
        for label, values in entry["pooled_oof"]["severity"]["per_class"].items():
            perclass.append(f"| {names[model]} | {label} | {values['precision']:.4f} | {values['recall']:.4f} | {values['f1']:.4f} | {values['support']} |")
        confusion = entry["pooled_oof"]["severity"]["confusion_matrix_true_rows_predicted_columns"]
        confusion_rows.append(f"| {names[model]} | `{json.dumps(confusion, separators=(',', ':'))}` |")
        binary = entry["pooled_oof"]["binary"]
        binary_rows.append(f"| {names[model]} | {binary['threshold']:.1f} | {binary['true_positive_count']} | {binary['predicted_positive_count']} | {binary['micro_f1']:.4f} | {binary['macro_f1']:.4f} |")
    fold_lines = []
    for model, entry in report["models"].items():
        for fold in entry["folds"]:
            fold_lines.append(f"| {names[model]} | {fold['fold']} | {fold['rows']} | {fold['severity_accuracy']:.4f} | {fold['severity_macro_f1']:.4f} | {fold['binary_micro_f1']:.4f} | {fold['binary_macro_f1']:.4f} | {fold['prr_masked_rmse']:.4f} |")
    paired = []
    for comparison, fields in report["paired_fold_differences"].items():
        for field in ("severity_macro_f1", "binary_micro_f1", "prr_masked_rmse"):
            x = fields[field]
            paired.append(f"| {comparison} | {field} | {x['mean_difference']:+.4f} | {x['descriptive_95pct_t_interval'][0]:+.4f} to {x['descriptive_95pct_t_interval'][1]:+.4f} |")
    runtime_rows = []
    for model, title in (("multimodal_gnn_text", "Existing multimodal GNN + text"),
                         ("gatv2_corrected", "Corrected GATv2-inspired"),
                         ("classical_extratrees", "Classical ExtraTrees")):
        source = report["models"][model]["source_manifest"]
        fold_results = source.get("fold_results", [])
        for fold_id in range(5):
            fr = next((entry for entry in fold_results if entry.get("fold") == fold_id), {})
            if model == "multimodal_gnn_text":
                config_path = comparison_dir.parent / "existing_multimodal_20261020_01" / f"fold_{fold_id}" / "configuration.json"
                if config_path.exists():
                    refit = json.loads(config_path.read_text(encoding="utf-8")).get("refit_training", {})
                    fr = {**fr, "selected_epoch": refit.get("epochs")}
            duration = fr.get("duration_seconds")
            if fr.get("training_seconds") is not None:
                duration = float(fr["training_seconds"]) + float(fr.get("refit_seconds", 0.0))
            peak = fr.get("cuda_peak_allocated_bytes")
            runtime_rows.append(f"| {title} | {fold_id} | {fr.get('selected_epoch', 'n/a')} | {f'{duration:.1f}' if duration is not None else 'not recorded'} | {f'{peak / (1024**2):.1f} MiB' if peak is not None else 'n/a'} |")
    df = pd.read_csv(ROOT / "data/raw/train.csv")
    severity_counts = df["Severity"].value_counts().to_dict()
    binary_cols = [c for c in df.columns if c.startswith("Target_Binary_")]
    binary_rate = float(df[binary_cols].to_numpy(dtype=np.float32).mean())
    prr_cols = [c for c in df.columns if c.startswith("Target_PRR_")]
    prr = df[prr_cols].to_numpy(dtype=np.float32)
    prr_count = int((np.isfinite(prr) & (prr > 0)).sum())
    text = f"""# Final DDI model comparison

## Protocol and audit

All compared scores use the same 15,284 training rows, target columns, severity label mapping, and seed-42 `ddi-pair-fold-v1` grouped five-fold outer split. Repeated and reversed unordered raw-SMILES pairs remain within one fold. The archived multimodal model was included only after its dataset SHA-256, Pair_ID row order, exact outer fold vector, severity/binary labels, PRR values after float32 conversion, and positive PRR mask were independently verified. Its saved fold checkpoints, selection artifacts, preprocessing adapters, OOF predictions, and source manifest are staged under `runs/existing_multimodal_20261020_01/`.

The multimodal reference is the existing molecular graph plus Indication/Warning/CYP450 pharmacology model. The second model is the corrected GATv2-inspired fingerprint/descriptor adaptation; it is not an exact reproduction of the paper. The classical model uses symmetric Morgan/MACCS/descriptor pair features and independent per-target ExtraTrees classifiers/regressors. Binary class weights are calculated independently from each outer training target. Classical feature ablations are severity-head-only.

The multimodal and GATv2 models select epochs on an inner pair-grouped validation split and refit on all outer-training rows. The GATv2 comparison uses the same inner hash and `(outer_fold+1) mod 5` stop fold as the existing run. The classical estimators use fixed documented settings, so no hyperparameter selection or early stopping is performed; feature scaling, class weights, and target transforms are fit only on outer-training rows. Outer-fold labels are used only for final scoring. Binary metrics use fixed threshold 0.5. PRR RMSE is computed only over finite, positive ground-truth entries; zeros and missing targets are excluded.

The archived evaluation reported 82.17% severity accuracy and 0.7094 macro-F1. Recomputing from its verified OOF probability arrays with this benchmark's metric code gives 82.1774% and 0.7098. This small discrepancy (about one row in accuracy) is retained transparently; the recomputed metrics below are used consistently for all models.

The training data are imbalanced: `{json.dumps(severity_counts, sort_keys=True)}`; mean binary positive prevalence is `{binary_rate:.4f}`. Positive PRR targets number `{prr_count}` of `{len(df)*len(prr_cols)}` possible cells. See machine-readable results at `{metrics_path.name}` for detailed per-label metrics, confusion matrices, predicted-positive counts, masks, and fold metrics.

## Pooled out-of-fold comparison

| Model | Severity accuracy | Severity macro-F1 | Binary micro-F1 @ 0.5 | Binary macro-F1 | Positive-mask PRR RMSE |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Pooled severity per-class metrics:

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
{chr(10).join(perclass)}

Severity confusion matrices use the class order `{', '.join(report['severity_class_order'])}`, with true classes in rows and predicted classes in columns:

| Model | Confusion matrix |
|---|---|
{chr(10).join(confusion_rows)}

Binary threshold and predicted-positive counts:

| Model | Threshold | True positive cells | Predicted positive cells | Micro-F1 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(binary_rows)}

## Fold-level results

| Model | Fold | Rows | Severity accuracy | Severity macro-F1 | Binary micro-F1 | Binary macro-F1 | Positive-mask PRR RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(fold_lines)}

## Classical severity feature ablations

| Features | Accuracy | Macro-F1 |
|---|---:|---:|
{chr(10).join(ablations)}

These ablations change only the classical severity estimator's feature inputs. They do not establish causal feature importance and do not ablate the multimodal or GATv2 model.

## Paired fold differences

Differences are first-named model minus second-named model. Intervals use a paired t critical value with four degrees of freedom; with only five folds they are descriptive and do not establish statistical significance.

| Contrast | Metric | Mean paired difference | Descriptive 95% interval |
|---|---|---:|---:|
{chr(10).join(paired)}

## Runtime, checkpoints, and recommendation

| Model | Fold | Selected epoch | Training seconds | Peak CUDA allocation |
|---|---:|---:|---:|---:|
{chr(10).join(runtime_rows)}

The archived multimodal manifest does not contain reliable wall-clock durations; its selected epoch counts and fold histories are preserved. The classical models train on CPU; GPU memory is not applicable. Detailed model and software settings are in each source run manifest.

- Severity (macro-F1): highest pooled result in this comparison is **{names[severity_best]}**. Review per-class recall, especially the minority `Minor` class, alongside macro-F1.
- Binary adverse-event labels (fixed 0.5 micro-F1): highest pooled result is **{names[binary_best]}**. Compare macro-F1 and per-label metrics as well; weighted outputs are not necessarily calibrated.
- PRR (positive-truth masked RMSE): lowest pooled result is **{names[prr_best]}**. This is an error metric only on positive observed values, not all cells.

These are task-specific, descriptive recommendations from this dataset and split. The five fold pairs are not independent replications, differences are not claims of statistical significance, and the benchmark is not a paper-benchmark reproduction. No model is deployed or substituted for production.

## Reproduction artifacts

Comparison run directory: `{comparison_dir}`. It contains the per-model run directories, copied and verified multimodal artifacts, fold checkpoints, predictions, logs, configurations, manifests, and this report. Re-run with the command in the comparison README and a new run ID to preserve these artifacts.
"""
    report_path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the isolated grouped-five-fold DDI model comparison.")
    parser.add_argument("--run-id", default="benchmark_20261024_01")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--existing-source", type=Path, default=ROOT / "artifacts/runs/multitask_5fold_longer_50ep_repro_20261020_01")
    parser.add_argument("--update-root-report", action="store_true",
                        help="Replace docs/model_comparison_report.md after the new run completes")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("--run-id may contain only letters, numbers, underscore, and hyphen")
    run_root = BASE / "runs"
    comparison_dir = run_root / f"comparison_{args.run_id}"
    existing_dir = run_root / "existing_multimodal_20261020_01"
    gat_dir = run_root / f"gatv2_corrected_grouped5_seed42_{args.run_id}"
    classical_dir = run_root / f"classical_extratrees_{args.run_id}"
    output_metrics = comparison_dir / "comparison_metrics.json"
    report_path = comparison_dir / "model_comparison_report.md"
    root_report = BASE / "docs/model_comparison_report.md"
    for path in (comparison_dir, gat_dir, classical_dir):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite comparison output: {path}")
    if root_report.exists() and not args.update_root_report:
        raise FileExistsError(f"Refusing to overwrite required report: {root_report}; use a new comparison checkout or review existing report first")
    comparison_dir.mkdir(parents=True, exist_ok=False)
    log_dir = BASE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    audit_file = existing_dir / "audit.json"
    if existing_dir.exists():
        if not audit_file.exists():
            raise FileExistsError(f"Existing staged directory lacks audit.json: {existing_dir}")
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        current_sha = _sha256(ROOT / "data/raw/train.csv")
        if audit.get("status") != "verified_and_staged" or audit.get("train_csv_sha256") != current_sha:
            raise ValueError("Staged reference artifacts do not match the current training CSV")
    else:
        _execute([sys.executable, str(BASE / "scripts/audit_existing.py"),
                  "--source-run", str(args.existing_source.resolve()), "--output-dir", str(existing_dir)],
                 log_dir / f"audit_existing_{args.run_id}.log", "archived model audit/staging")

    gat_config = BASE / "configs/gatv2.yaml"
    gat_command = [sys.executable, str(GAT_BASELINE / "scripts/train.py"), "--config", str(gat_config),
                   "--output-dir", str(gat_dir), "--device", args.device, "--refit-on-outer-train"]
    gat_log = log_dir / f"gatv2_{args.run_id}.log"
    _execute(gat_command, gat_log, "corrected GATv2 five-fold training")
    shutil.copy2(gat_log, gat_dir / "training.log")

    classical_command = [sys.executable, str(BASE / "scripts/train_classical.py"),
                         "--output-dir", str(classical_dir), "--seed", "42"]
    classical_log = log_dir / f"classical_{args.run_id}.log"
    _execute(classical_command, classical_log, "classical ExtraTrees five-fold training and severity ablations")
    shutil.copy2(classical_log, classical_dir / "training.log")

    eval_command = [sys.executable, str(BASE / "scripts/evaluate.py"),
                    "--runs-dir", str(run_root), "--existing-run", str(existing_dir),
                    "--gat-run", str(gat_dir), "--classical-run", str(classical_dir),
                    "--output", str(output_metrics)]
    _execute(eval_command, log_dir / f"evaluation_{args.run_id}.log", "pooled and fold-level OOF evaluation")
    _write_report(output_metrics, comparison_dir, report_path)
    (comparison_dir / "run_manifest.json").write_text(json.dumps({
        "status": "completed", "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": args.run_id, "seed": 42, "outer_folds": 5, "device_request": args.device,
        "dataset_sha256": _sha256(ROOT / "data/raw/train.csv"),
        "commands": {"gatv2": gat_command, "classical": classical_command, "evaluation": eval_command},
        "artifacts": {"existing_multimodal": str(existing_dir), "gatv2": str(gat_dir),
                      "classical": str(classical_dir), "metrics": str(output_metrics), "report": str(report_path)},
    }, indent=2) + "\n", encoding="utf-8")
    if not root_report.exists() or args.update_root_report:
        root_report.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_path, root_report)
    print(json.dumps({"status": "completed", "comparison_dir": str(comparison_dir),
                      "metrics": str(output_metrics), "report": str(root_report)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

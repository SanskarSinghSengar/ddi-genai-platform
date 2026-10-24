"""Render the final comparison report from the machine-readable evaluator output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "research_baselines/final_comparison"
TITLES = {
    "multimodal_gnn_text": "Archived multimodal molecular GNN + pharmacology text",
    "gatv2_corrected": "Corrected GATv2-inspired adaptation",
    "classical_extratrees": "Fingerprint/descriptor ExtraTrees",
    "fingerprint_logistic": "Fingerprint linear logistic heads",
    "fingerprint_mlp": "Fingerprint MLP",
}


def render(metrics_path: Path, additional_manifest_path: Path) -> str:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    add = json.loads(additional_manifest_path.read_text(encoding="utf-8"))
    ref = data["models"]["multimodal_gnn_text"]["pooled_oof"]
    mlp = data["models"]["fingerprint_mlp"]["pooled_oof"]
    linear = data["models"]["fingerprint_logistic"]["pooled_oof"]
    sev_delta = mlp["severity"]["macro_f1"] - ref["severity"]["macro_f1"]
    bin_delta = mlp["binary"]["micro_f1"] - ref["binary"]["micro_f1"]
    prr_delta = ref["prr"]["masked_rmse"] - mlp["prr"]["masked_rmse"]
    out = []
    out += ["# Final DDI baseline comparison", "",
        "## Audit and protocol", "",
        "The archived OOF source, completed GATv2-inspired run, and ExtraTrees run were preserved and reused from `comparison_benchmark_20261024_08`. The archived multimodal source was previously verified against dataset SHA-256, Pair_ID order, target values/masks, code provenance, and the same fold vector; run details are in `model_comparison_audit.md`. All scores in this report were recomputed from their saved OOF probabilities by the common evaluator. The new linear and MLP models were trained in the isolated extension run shown below.", "",
        f"Dataset: `{data['rows']:,}` rows from `{data['dataset']}`. Outer evaluation: {data['outer_split']}. Severity order: `{', '.join(data['severity_class_order'])}`. Binary threshold: 0.5. PRR scoring includes only finite, strictly positive observed ground-truth cells; zeros and missing cells are masked. All models use the same row order and targets.", "",
        "The data contain 10,568 Moderate, 4,086 Major, and 630 Minor examples (Minor is 4.1% of rows). The 50 binary targets are adverse-event targets, not interaction-existence labels. No non-interaction or contraindication examples are fabricated.", "",
        "## Pooled out-of-fold metrics", "",
        "| Model | Severity accuracy | Severity macro-F1 | Binary micro-F1 | Binary macro-F1 | Micro AUROC | Micro AUPRC (AP) | PRR masked RMSE | PRR masked MAE | Valid PRR cells |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, entry in data["models"].items():
        p = entry["pooled_oof"]; s=p["severity"]; b=p["binary"]; r=p["prr"]
        out.append(f"| {TITLES.get(key,key)} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} | {b['micro_f1']:.4f} | {b['macro_f1']:.4f} | {b['micro_auroc']:.4f} | {b['micro_auprc_average_precision']:.4f} | {r['masked_rmse']:.4f} | {r['masked_mae']:.4f} | {r['valid_positive_entries']:,} |")
    out += ["", "Ranking metrics use continuous probabilities. AUROC requires both classes; average precision requires at least one positive. Pooled metrics flatten the full row-by-label binary matrix for micro scores. Per-label AUROC/AUPRC validity is recorded in the machine-readable metrics.", "",
        "### Severity per-class scores", "",
        "| Model | Class | Precision | Recall | F1 | Support |", "|---|---|---:|---:|---:|---:|"]
    for key, entry in data["models"].items():
        for cls, values in entry["pooled_oof"]["severity"]["per_class"].items():
            out.append(f"| {TITLES.get(key,key)} | {cls} | {values['precision']:.4f} | {values['recall']:.4f} | {values['f1']:.4f} | {values['support']:,} |")
    out += ["", "### Severity confusion matrices", "",
        "Matrices use true rows and predicted columns in the order `Major, Minor, Moderate`.", "",
        "| Model | Confusion matrix |", "|---|---|"]
    for key, entry in data["models"].items():
        cm=entry["pooled_oof"]["severity"]["confusion_matrix_true_rows_predicted_columns"]
        out.append(f"| {TITLES.get(key,key)} | `{json.dumps(cm,separators=(',',':'))}` |")
    out += ["", "### Binary per-label metrics", "",
        "The table reports each target's support, predicted positives at threshold 0.5, precision, recall, F1, AUROC, and average precision for every model. `n/a` denotes insufficient class support for that ranking statistic.", "",
        "| Model | Target | Positive support | Predicted positives | Precision | Recall | F1 | AUROC | AUPRC (AP) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, entry in data["models"].items():
        for target, v in entry["pooled_oof"]["binary"]["per_label"].items():
            auc="n/a" if v["auroc"] is None else f"{v['auroc']:.4f}"
            ap="n/a" if v["auprc_average_precision"] is None else f"{v['auprc_average_precision']:.4f}"
            out.append(f"| {TITLES.get(key,key)} | {target} | {v['positive_support']:,} | {v['predicted_positive']:,} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {auc} | {ap} |")
    out += ["", "### Fold-level OOF results", "",
        "| Model | Fold | Rows | Severity accuracy | Severity macro-F1 | Binary micro-F1 | Binary macro-F1 | Micro AUROC | Micro AUPRC | PRR RMSE | Valid PRR cells |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, entry in data["models"].items():
        for f in entry["folds"]:
            b=f["binary"]; r=f["prr"]
            out.append(f"| {TITLES.get(key,key)} | {f['fold']} | {f['rows']:,} | {f['severity_accuracy']:.4f} | {f['severity_macro_f1']:.4f} | {f['binary_micro_f1']:.4f} | {f['binary_macro_f1']:.4f} | {b['micro_auroc']:.4f} | {b['micro_auprc_average_precision']:.4f} | {r['masked_rmse']:.4f} | {r['valid_positive_entries']:,} |")
    out += ["", "### PRR per-target masked errors", "",
        "Each row uses that target's finite, positive observations only. The valid count is independent of the model because all models share the target mask.", "",
        "| Model | PRR target | Valid positive cells | Masked RMSE | Masked MAE |", "|---|---|---:|---:|---:|"]
    for key, entry in data["models"].items():
        for target, values in entry["pooled_oof"]["prr"]["per_target"].items():
            out.append(f"| {TITLES.get(key,key)} | {target} | {values['valid_positive_entries']:,} | {values['masked_rmse']:.4f} | {values['masked_mae']:.4f} |")
    out += ["", "### Fold spread and paired comparisons", "",
        "Fold means, sample SDs, and descriptive paired differences are in `comparison_metrics.json`. Paired t intervals use only five fold values; folds are not independent replications, so intervals are descriptive and do not establish significance.", "",
        "| Contrast | Metric | Mean paired difference | Descriptive 95% interval |", "|---|---|---:|---:|"]
    for contrast, fields in data["paired_fold_differences"].items():
        for metric in ("severity_macro_f1","binary_micro_f1","binary_micro_auroc","binary_micro_auprc","prr_masked_rmse"):
            v=fields[metric]; ci=v["descriptive_95pct_t_interval"]
            out.append(f"| {contrast} | {metric} | {v['mean_difference']:+.4f} | {ci[0]:+.4f} to {ci[1]:+.4f} |")
    out += ["", "## Feature ablation", "",
        "The saved classical severity-only feature ablations compare Morgan, MACCS, physicochemical descriptors, and combined fingerprints. They are not modality ablations and do not establish causal feature importance.", "",
        "| ExtraTrees feature subset | Accuracy | Macro-F1 |", "|---|---:|---:|"]
    for feature, entry in data["classical_severity_feature_ablations"].items():
        s=entry["pooled_severity"]; out.append(f"| {feature} | {s['accuracy']:.4f} | {s['macro_f1']:.4f} |")
    out += ["", "## Runtime and model settings", "",
        "| Model | Fold | Training seconds | Selected epoch | Peak GPU allocation |", "|---|---:|---:|---:|---:|"]
    archived = json.loads((ROOT/"research_baselines/final_comparison/runs/existing_multimodal_20261020_01/archived_oof_metrics.json").read_text(encoding="utf-8"))
    for key in data["models"]:
        source=data["models"][key]["source_manifest"]
        for fold in range(5):
            seconds="not recorded"; epoch="n/a"; peak_text="n/a"
            if key=="multimodal_gnn_text":
                epoch=archived["folds"][fold].get("inner_selection_best_epoch","n/a")
            elif key=="gatv2_corrected":
                fr=source["fold_results"][fold]; epoch=fr.get("selected_epoch","n/a")
                seconds=f"{fr.get('training_seconds',0)+fr.get('refit_seconds',0):.2f}"
                peak=fr.get("cuda_peak_allocated_bytes")
                peak_text=f"{peak/(1024**2):.1f} MiB allocator peak" if peak else "n/a"
            elif key=="classical_extratrees":
                seconds=f"{source['fold_results'][fold]['duration_seconds']:.2f}"
            else:
                short=key
                fr=add["folds"][fold]
                epoch=fr[f"{short}_selected_epoch"]; seconds=f"{fr[f'{short}_duration_seconds']:.2f}"
                selection=json.loads((additional_manifest_path.parent/f"fold_{fold}"/f"{short}_selection.json").read_text(encoding="utf-8"))
                peak=selection.get("peak_cuda_memory_bytes")
                peak_text=f"{peak/(1024**2):.1f} MiB allocator peak" if peak else "n/a"
            out.append(f"| {TITLES.get(key,key)} | {fold} | {seconds} | {epoch} | {peak_text} |")
    out += ["", f"New linear and MLP fits together took {add.get('total_seconds',0):.2f} seconds across five folds. Device: {add['device']}; GPU: {add['runtime'].get('gpu') or 'CPU'}; Python {add['runtime']['python']}; PyTorch {add['runtime']['pytorch']}; scikit-learn {add['runtime']['sklearn']}. CUDA values are PyTorch allocator peaks, not total board memory. Existing multimodal elapsed time was not recorded.", "",
        "## Models omitted and limitations", "",
        "- XGBoost and LightGBM were unavailable in the existing environment; no dependency was installed.",
        "- Graph-only and text-only ablations were skipped. The current multimodal encoder concatenates both modality embeddings through a shared projection. Setting one input to zero would still retain its learned branch and would not be a faithful modality removal. Implementing an isolated modality-specific architecture and training pipeline is needed before making such ablation claims.",
        "- Random Forest was omitted because ExtraTrees already supplies a closely related tree-ensemble baseline.",
        "- Exploratory additional-baseline runs `additional_baselines_20261024_01`, `_02`, and `_03` exited before producing a complete fold; no diagnostic traceback was captured, so no scores are taken from them. The completed `_04` development run is preserved but excluded from primary results because its random seeds were not explicit. The final reported new results come from deterministic `_05`.",
        "- The GATv2 model is a documented adaptation, not an exact reproduction of the paper.",
        "- The Minor severity class is sparse; per-class metrics should be read with support. PRR metrics cover positive observed targets only. No valid interaction-existence task is available without labeled non-interaction pairs.",
        "- The new linear and MLP models use the existing fingerprint/descriptor feature store; they do not include pharmacology text or molecular message passing.",
        "", "## Recommendation", "",
        f"On these fixed folds, the fingerprint MLP has the highest measured pooled severity accuracy/macro-F1, binary micro/macro F1 and ranking metrics, and the lowest positive-mask PRR RMSE among the five evaluated model entries. Compared with the archived multimodal model, its pooled severity macro-F1 is higher by {sev_delta:.4f}, binary micro-F1 is higher by {bin_delta:.4f}, and masked PRR RMSE is lower by {prr_delta:.4f}. The linear fingerprint model scores below the archived model on severity macro-F1 ({linear['severity']['macro_f1']:.4f} vs {ref['severity']['macro_f1']:.4f}), binary micro-F1 ({linear['binary']['micro_f1']:.4f} vs {ref['binary']['micro_f1']:.4f}), and PRR RMSE ({linear['prr']['masked_rmse']:.4f} vs {ref['prr']['masked_rmse']:.4f}), although its masked PRR MAE is lower ({linear['prr']['masked_mae']:.4f} vs {ref['prr']['masked_mae']:.4f}). These are observed benchmark differences, not significance claims; verify with another prespecified evaluation or external dataset before treating them as generalizable. The MLP is the strongest candidate from this comparison for all three measured task families, while the multimodal model remains the reference for the platform's graph+pharmacology architecture.",
        "", "## Reproduction and artifacts", "",
        f"- Additional model run: `research_baselines/final_comparison/runs/{additional_manifest_path.parent.name}/` (fold checkpoints, inner-best checkpoints, epoch histories/selections, OOF predictions, logs, manifest, `config_snapshot.json`).",
        f"- Final evaluation: `{metrics_path.relative_to(ROOT).as_posix()}` and `{metrics_path.parent.joinpath('evaluation.log').relative_to(ROOT).as_posix()}` (pooled and fold metrics, all 50 binary per-label metrics per model, all 50 PRR target valid counts/errors, paired comparisons, and classical feature ablations).",
        "- Prior verified source runs: `runs/comparison_benchmark_20261024_08/` and its staged source model directories.",
        "- Reproduction commands and fit details: `README.md` and `docs/baseline_methodology.md`.", ""]
    return "\n".join(out)


def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--additional-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, default=BASE/"docs/model_comparison_report.md")
    p.add_argument("--run-report", type=Path, default=None)
    a=p.parse_args(); content=render(a.metrics.resolve(),a.additional_manifest.resolve())
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(content,encoding="utf-8")
    if a.run_report:
        a.run_report.parent.mkdir(parents=True,exist_ok=True); a.run_report.write_text(content,encoding="utf-8")
    print(f"Wrote {a.output.resolve()}")
    return 0

if __name__ == "__main__": raise SystemExit(main())

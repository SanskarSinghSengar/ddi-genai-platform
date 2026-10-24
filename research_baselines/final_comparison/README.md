# Final DDI model comparison

This isolated benchmark compares three models on the existing `data/raw/train.csv` rows: verified grouped out-of-fold (OOF) predictions from the archived multimodal molecular GNN plus pharmacology-text model; a newly trained corrected GATv2-inspired adaptation; and a fixed-configuration ExtraTrees reference. It also runs severity feature ablations for Morgan, MACCS, physicochemical descriptors, and combined fingerprints.

The GATv2 model is an adaptation, not a verified reproduction of the cited paper. The archived multimodal OOF results are reused only after `audit_existing.py` confirms dataset hash, row order, target values, severity mapping, fold assignment, finite predictions, and archived source-code provenance. The production checkpoint is not used for validation metrics.

## Fairness and targets

- All OOF predictions use the same deterministic seed-42 `ddi-pair-fold-v1` five-fold split, grouping by unordered raw-SMILES pair.
- The common targets are severity, the 50 binary adverse-event labels (primary threshold 0.5), and positive-truth masked PRR. PRR RMSE uses only cells with finite target `> 0`; zero/missing cells are masked.
- GAT preprocessing, class/task weights, and PRR transformations are fit on each outer training fold. Its inner grouped validation split is used for early stopping/epoch selection; then a fresh model is refit on all outer-training rows.
- The classical models use fixed documented settings and therefore perform no hyperparameter search. The severity and binary heads use ExtraTrees; each binary label has an independent classifier and balanced weights derived from its outer-training labels. The PRR head uses one ExtraTrees regressor per target, trained only on positive observed outer-training values.
- Ablations use identical outer folds and a fixed ExtraTrees classifier. They are severity-only; they do not replace or alter the main models.
- No negative/non-interaction examples are created and no binary interaction-existence metric is claimed.

## Environment

Use the existing `ddi_ai` Conda environment with the repository’s installed PyTorch, RDKit, pandas, NumPy, scikit-learn, and PyYAML packages. No dependency installation or external download is needed. GATv2 honors `--device auto|cuda|cpu`; the classical models are CPU-only and ExtraTrees uses four workers.

## Run

From the repository root in Windows PowerShell or CMD:

```powershell
conda activate ddi_ai
python research_baselines/final_comparison/scripts/run_comparison.py --run-id benchmark_YYYYMMDD_NN --device auto --update-root-report
```

Choose a new run ID for each execution. The runner refuses to overwrite any prior run directory. It audits/stages the existing multimodal OOF artifacts, trains all five GAT folds with inner selection and outer-train refit, trains ExtraTrees models and feature ablations on CPU, evaluates the common OOF predictions, and writes a report. The archived multimodal model’s runtime is unavailable and is not inferred.

Use a fresh run ID for every execution; the completed run from this task is `benchmark_20261024_08`. The `--update-root-report` flag replaces the shared report with that new run’s report after every phase succeeds. Per-fold models, predictions, configurations and logs are in the model run directories and `logs/`. Incomplete earlier attempts are preserved under their own run IDs and excluded from completed metrics.

The audit can be rerun read-only with `scripts/audit_existing.py`. Lightweight benchmark unit tests:

```powershell
python -m unittest discover -s research_baselines/final_comparison/tests -v
```

## Extended comparison

The 2026-10-24 extension adds symmetric fingerprint linear logistic and MLP models and ranking metrics (AUROC/AUPRC with per-label validity counts). XGBoost and LightGBM are omitted because neither library is installed in `ddi_ai`; do not install them as part of the existing comparison. Graph-only/text-only ablations are omitted because the repository encoder fuses both modalities in a shared fixed-width projection; zero-masking an input would not remove that learned branch faithfully. The exact scope, fit protocol, and limitations are in [baseline_methodology.md](docs/baseline_methodology.md).

Run the extension from the project root using a new run ID:

```powershell
python research_baselines/final_comparison/scripts/train_additional_baselines.py --output-dir research_baselines/final_comparison/runs/additional_baselines_<NEW_ID> --device auto
python research_baselines/final_comparison/scripts/evaluate.py --additional-run research_baselines/final_comparison/runs/additional_baselines_<NEW_ID> --existing-run research_baselines/final_comparison/runs/existing_multimodal_20261020_01 --gat-run research_baselines/final_comparison/runs/gatv2_corrected_grouped5_seed42_benchmark_20261024_08 --classical-run research_baselines/final_comparison/runs/classical_extratrees_benchmark_20261024_08 --output research_baselines/final_comparison/runs/<NEW_ID>/comparison_metrics.json
```

The evaluator checks all prediction row indices and folds against the reference split. Do not point it at an incomplete run. Prior outputs are never overwritten.

The completed extension is `runs/additional_baselines_20261024_05/`, with its resolved settings in `config_snapshot.json`; pooled/fold metrics and `evaluation.log` are `runs/comparison_extension_20261024_04/`. The checked-in report is `docs/model_comparison_report.md`. The evaluator now reports per-label AUROC/AUPRC when support allows and per-PRR-target valid counts, RMSE, and MAE. To render the report for this completed run:

```powershell
python research_baselines/final_comparison/scripts/write_final_report.py --metrics research_baselines/final_comparison/runs/comparison_extension_20261024_04/comparison_metrics.json --additional-manifest research_baselines/final_comparison/runs/additional_baselines_20261024_05/run_manifest.json --output research_baselines/final_comparison/docs/model_comparison_report.md --run-report research_baselines/final_comparison/runs/comparison_extension_20261024_04/model_comparison_report.md
```


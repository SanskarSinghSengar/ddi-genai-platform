# Numerical provenance

All in-paper pooled model values are read from `research_baselines/final_comparison/runs/comparison_extension_20261024_04/comparison_metrics.json` (also exported to `tables/04_07_pooled_model_comparison.csv` for severity and binary metrics). Run metadata and protocol: `run_manifest.json`; human-readable audit: `model_comparison_report.md`.

| Metric | Source path and JSON key | Definition |
|---|---|---|
| Severity accuracy, Macro-F1, per-class P/R/F1/support | `comparison_metrics.json`, `models.<model>.pooled_oof.severity` | Pooled over 15,284 OOF predictions; class order Major, Minor, Moderate; all model/class rows exported to `tables/severity_classwise_all_models.csv` |
| Event micro P/R/F1 and Macro-F1 | `comparison_metrics.json`, `models.<model>.pooled_oof.binary` | Binary threshold 0.5 for thresholded metrics; micro flattens row-label matrix |
| PRR RMSE/MAE and valid cells | `comparison_metrics.json`, `models.<model>.pooled_oof.prr` | Finite and positive targets only; zero/missing excluded |
| Fold means and SD | `comparison_metrics.json`, `models.<model>.folds` (fold-level entries) | Arithmetic mean and sample SD across five folds; do not interpret as confidence interval |
| Severity supports | `comparison_metrics.json`, pooled severity per-class `support`; cross-checked with `data/raw/train.csv` | Training labels only |
| OOF confusion matrix | Saved OOF labels/predictions; cross-check saved pooled matrix in `comparison_metrics.json` | True rows, predicted columns; order Major, Minor, Moderate |
| PRR plotted observations | P1 OOF archive `runs/existing_multimodal_20261020_01/oof_predictions.npz`; observed labels cross-checked against `data/raw/train.csv` | 164,684 finite positive target cells; prediction inverse transformation as recorded by evaluation pipeline |

Published-literature numerical scores are not included in model ranking tables because tasks, datasets, label spaces and splits differ and the papers' headline settings are not comparable to this study. Literature bibliographic records and methodological summaries are in `references.bib` and the Related Work section.

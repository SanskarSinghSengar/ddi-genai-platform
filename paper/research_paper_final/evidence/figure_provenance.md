# Figure provenance

All plot PDFs/PNGs are in `figures/`; data used are in `tables/`. The source run manifest and metrics are under `research_baselines/final_comparison/runs/comparison_extension_20261024_04/`. Visual plot styling does not alter underlying values.

| Figure asset | Values/source |
|---|---|
| `architecture.*` | Architecture dimensions and flow verified in `src/ddi_platform/molecular/gnn.py`, `molecular/multimodal.py`, `molecular/pair_encoder.py`, `pharmacology/text_encoder.py`, and `training/multitask.py` |
| `molecular_message_passing.*` | Bond-conditioned message and degree aggregation from `src/ddi_platform/molecular/gnn.py` |
| `pharmacology.*` | Feature dimensions/order from `artifacts/checkpoints/multitask_final_20261014/preprocessing_metadata.json`, archived P1 manifest, and `src/ddi_platform/pharmacology/text_encoder.py` |
| `multimodal_fusion.*`, `workflow.*` | Pair operation from `src/ddi_platform/molecular/pair_encoder.py`; training/split protocol from P1 source manifest and comparison run manifest |
| `01_training_severity_distribution.*` | `tables/01_severity_class_distribution.csv`; derived from training `Severity` counts and checked against pooled support in `comparison_metrics.json` |
| `02_fingerprint_mlp_confusion_raw.*`, `03_fingerprint_mlp_confusion_normalized.*` | Fingerprint MLP saved OOF predictions; exported counts in `tables/02_03_fingerprint_mlp_confusion_matrices.csv` |
| `p1_confusion_raw.*`, `p1_confusion_normalized.*` | Saved pooled OOF confusion matrix `models.multimodal_gnn_text.pooled_oof.severity.confusion_matrix_true_rows_predicted_columns` in `comparison_metrics.json`; exported `tables/p1_confusion_counts.csv` |
| `04_severity_macro_f1_comparison.*`, `05_severity_accuracy_comparison.*` | Pooled metrics CSV `tables/04_07_pooled_model_comparison.csv` |
| `06_side_effect_micro_metrics_comparison.*`, `07_side_effect_macro_f1_comparison.*` | Same pooled metrics CSV; threshold 0.5 |
| `prr_error_comparison.*` | `comparison_metrics.json`, pooled `prr.masked_rmse` and `masked_mae`; `tables/pooled_prr_metrics.csv` |
| `08_fingerprint_mlp_prr_actual_vs_predicted.*`, `09_fingerprint_mlp_prr_residual_distribution.*` | Fingerprint MLP saved OOF predictions and observed PRR target cells; `tables/08_09_fingerprint_mlp_prr_oof_points.csv`; finite positive target mask only |
| `10_five_fold_stability_comparison.*` | Fold metrics saved in `comparison_metrics.json`; `tables/10_five_fold_stability.csv` |

No official-test rows are used in any figure. R1 is not plotted separately because its OOF predictions duplicate P1.

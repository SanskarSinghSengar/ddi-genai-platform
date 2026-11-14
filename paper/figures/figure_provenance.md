# Figure provenance report

## Selected comparison

- Run manifest: `research_baselines/final_comparison/runs/comparison_extension_20261024_04/run_manifest.json`
- Comparison metrics: `research_baselines/final_comparison/runs/comparison_extension_20261024_04/comparison_metrics.json`
- Dataset: `data/raw/train.csv`; SHA-256 `b9190f70b824036586f2ba5976931ec6eebdd262d1e06c9c8d079ca8f436acf2`
- Protocol: seed 42, 5-fold grouped OOF; `ddi-pair-fold-v1, seed 42, exact unordered raw-SMILES pair; same rows for all models`
- All OOF predictions were checked for row and fold alignment. The five pooled severity confusion matrices were recomputed from actual aligned probability arrays and verified against saved metrics.
- Duplicate archived R1 was excluded; P1 is loaded once from `runs/existing_multimodal_20261020_01/oof_predictions.npz`.

## Source artifacts and plotted values

| Figure | Source artifact(s) and fields | CSV / transformation |
|---|---|---|
| 01 | `data/raw/train.csv`: `Severity`; P1 OOF archive `severity_target`, `severity_class_names` cross-check | `01_severity_class_distribution.csv`; count and fraction of all labeled training rows, classes ordered Major/Minor/Moderate |
| 02–03 | `runs/additional_baselines_20261024_05/fingerprint_mlp_oof.npz`: `severity_prob`; P1 archive: `severity_target`, `severity_class_names`; `comparison_metrics.json`: `models.fingerprint_mlp.pooled_oof.severity.confusion_matrix_true_rows_predicted_columns` | `02_03_fingerprint_mlp_confusion_matrices.csv`; argmax prediction, classes remapped by name to Major/Minor/Moderate; normalized rows divide each actual row by its support |
| 04 | `comparison_metrics.json`: each model's `pooled_oof.severity.macro_f1` | `04_07_pooled_model_comparison.csv`; values pooled over all OOF rows |
| 05 | `comparison_metrics.json`: each model's `pooled_oof.severity.accuracy` | `04_07_pooled_model_comparison.csv`; values pooled over all OOF rows |
| 06 | `comparison_metrics.json`: each model's `pooled_oof.binary.micro_precision`, `micro_recall`, `micro_f1`, `threshold` | `04_07_pooled_model_comparison.csv`; threshold is 0.5; adverse-event labels are not interaction-existence labels |
| 07 | `comparison_metrics.json`: each model's `pooled_oof.binary.macro_f1` | `04_07_pooled_model_comparison.csv`; evaluator's saved pooled macro-F1 |
| 08–09 | MLP `fingerprint_mlp_oof.npz`: `prr_pred`; P1 OOF archive `prr_targets`, `prr_mask`, `pair_ids`, `fold`, `prr_target_columns`; raw train CSV PRR columns cross-checked to archive | `08_09_fingerprint_mlp_prr_oof_points.csv`; only finite positive observed target cells, 164,684 values; residual = prediction − actual; MLP predictions are inverse-transformed to original PRR scale in `train_additional_baselines.py` (`torch.expm1(c * rs + rm)`) |
| 10 | `comparison_metrics.json`: each model's `folds[*].severity_macro_f1`, `binary_micro_f1`, `prr_masked_rmse` | `10_five_fold_stability.csv`; points are exact fold values; mean and sample SD are computed from the five saved fold values |
| 11 | `comparison_metrics.json`: `classical_severity_feature_ablations[*].pooled_severity.accuracy`, `macro_f1` | `11_extratrees_feature_ablation.csv`; genuine saved ExtraTrees severity-only feature-subset comparison |

## Alignment and metric checks

- Train CSV `Pair_ID` order exactly matches P1 OOF `pair_ids`.
- MLP, logistic, ExtraTrees row indices and fold arrays match the P1 grouped fold vector. GATv2 validation predictions cover the correct rows for each of five folds.
- P1 archived PRR targets and mask exactly match raw train CSV values and the finite-positive rule.
- The recomputed MLP PRR RMSE/MAE and valid-target count match `comparison_metrics.json` within floating-point tolerance.
- Confusion matrices in Figures 2–3 are recomputed from OOF probabilities and checked against the saved pooled matrix for each model (the MLP matrix is plotted).
- No test CSV, test labels, checkpoint-generated predictions, or reconstructed metrics are used.

# Final DDI model comparison

## Protocol and audit

All compared scores use the same 15,284 training rows, target columns, severity label mapping, and seed-42 `ddi-pair-fold-v1` grouped five-fold outer split. Repeated and reversed unordered raw-SMILES pairs remain within one fold. The archived multimodal model was included only after its dataset SHA-256, Pair_ID row order, exact outer fold vector, severity/binary labels, PRR values after float32 conversion, and positive PRR mask were independently verified. Its saved fold checkpoints, selection artifacts, preprocessing adapters, OOF predictions, and source manifest are staged under `runs/existing_multimodal_20261020_01/`.

The multimodal reference is the existing molecular graph plus Indication/Warning/CYP450 pharmacology model. The second model is the corrected GATv2-inspired fingerprint/descriptor adaptation; it is not an exact reproduction of the paper. The classical model uses symmetric Morgan/MACCS/descriptor pair features and ExtraTrees classifiers/regressors. The 50 binary labels share a multioutput forest with per-label balanced weights. Classical feature ablations are severity-head-only.

The multimodal and GATv2 models select epochs on an inner pair-grouped validation split and refit on all outer-training rows. The GATv2 comparison uses the same inner hash and `(outer_fold+1) mod 5` stop fold as the existing run. The classical estimators use fixed documented settings, so no hyperparameter selection or early stopping is performed; feature scaling, class weights, and target transforms are fit only on outer-training rows. Outer-fold labels are used only for final scoring. Binary metrics use fixed threshold 0.5. PRR RMSE is computed only over finite, positive ground-truth entries; zeros and missing targets are excluded.

The archived evaluation reported 82.17% severity accuracy and 0.7094 macro-F1. Recomputing from its verified OOF probability arrays with this benchmark's metric code gives 82.1774% and 0.7098. This small discrepancy (about one row in accuracy) is retained transparently; the recomputed metrics below are used consistently for all models.

The training data are imbalanced: `{"Major": 4086, "Minor": 630, "Moderate": 10568}`; mean binary positive prevalence is `0.2155`. Positive PRR targets number `164684` of `764200` possible cells. See machine-readable results at `comparison_metrics.json` for detailed per-label metrics, confusion matrices, predicted-positive counts, masks, and fold metrics.

## Pooled out-of-fold comparison

| Model | Severity accuracy | Severity macro-F1 | Binary micro-F1 @ 0.5 | Binary macro-F1 | Positive-mask PRR RMSE |
|---|---:|---:|---:|---:|---:|
| Existing multimodal GNN + pharmacology text | 0.8218 | 0.7098 | 0.7239 | 0.7213 | 4.4635 |
| Corrected GATv2-inspired adaptation | 0.5892 | 0.4529 | 0.3427 | 0.3146 | 4.7483 |
| Classical ExtraTrees | 0.7578 | 0.6859 | 0.3546 | 0.3539 | 4.5413 |

Pooled severity per-class metrics:

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Existing multimodal GNN + pharmacology text | Major | 0.7223 | 0.7335 | 0.7279 | 4086 |
| Existing multimodal GNN + pharmacology text | Minor | 0.5105 | 0.5397 | 0.5247 | 630 |
| Existing multimodal GNN + pharmacology text | Moderate | 0.8810 | 0.8727 | 0.8768 | 10568 |
| Corrected GATv2-inspired adaptation | Major | 0.5284 | 0.4058 | 0.4590 | 4086 |
| Corrected GATv2-inspired adaptation | Minor | 0.1126 | 0.5476 | 0.1868 | 630 |
| Corrected GATv2-inspired adaptation | Moderate | 0.7710 | 0.6627 | 0.7127 | 10568 |
| Classical ExtraTrees | Major | 0.5790 | 0.7868 | 0.6671 | 4086 |
| Classical ExtraTrees | Minor | 0.4982 | 0.6762 | 0.5737 | 630 |
| Classical ExtraTrees | Moderate | 0.8947 | 0.7514 | 0.8168 | 10568 |

## Fold-level results

| Model | Fold | Rows | Severity accuracy | Severity macro-F1 | Binary micro-F1 | Binary macro-F1 | Positive-mask PRR RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing multimodal GNN + pharmacology text | 0 | 3062 | 0.8083 | 0.6978 | 0.7188 | 0.7166 | 4.6475 |
| Existing multimodal GNN + pharmacology text | 1 | 2994 | 0.8086 | 0.6945 | 0.7073 | 0.7046 | 4.4213 |
| Existing multimodal GNN + pharmacology text | 2 | 3061 | 0.8259 | 0.7168 | 0.7400 | 0.7374 | 4.3532 |
| Existing multimodal GNN + pharmacology text | 3 | 3109 | 0.8347 | 0.7131 | 0.7033 | 0.7001 | 4.5005 |
| Existing multimodal GNN + pharmacology text | 4 | 3058 | 0.8309 | 0.7257 | 0.7480 | 0.7455 | 4.3823 |
| Corrected GATv2-inspired adaptation | 0 | 3062 | 0.7613 | 0.6582 | 0.6327 | 0.6288 | 4.8471 |
| Corrected GATv2-inspired adaptation | 1 | 2994 | 0.5888 | 0.3924 | 0.2744 | 0.1889 | 4.7179 |
| Corrected GATv2-inspired adaptation | 2 | 3061 | 0.5949 | 0.4669 | 0.2873 | 0.2113 | 4.6397 |
| Corrected GATv2-inspired adaptation | 3 | 3109 | 0.4339 | 0.2971 | 0.2895 | 0.1929 | 4.8305 |
| Corrected GATv2-inspired adaptation | 4 | 3058 | 0.5697 | 0.4321 | 0.2870 | 0.2067 | 4.6981 |
| Classical ExtraTrees | 0 | 3062 | 0.7502 | 0.6916 | 0.3610 | 0.3604 | 4.7148 |
| Classical ExtraTrees | 1 | 2994 | 0.7695 | 0.6920 | 0.3399 | 0.3392 | 4.5221 |
| Classical ExtraTrees | 2 | 3061 | 0.7628 | 0.6905 | 0.3587 | 0.3580 | 4.4190 |
| Classical ExtraTrees | 3 | 3109 | 0.7408 | 0.6579 | 0.3577 | 0.3570 | 4.6017 |
| Classical ExtraTrees | 4 | 3058 | 0.7662 | 0.6935 | 0.3551 | 0.3544 | 4.4370 |

## Classical severity feature ablations

| Features | Accuracy | Macro-F1 |
|---|---:|---:|
| morgan | 0.7489 | 0.6696 |
| maccs | 0.7126 | 0.6346 |
| physchem | 0.6156 | 0.4964 |
| fingerprints | 0.7573 | 0.6856 |

These ablations change only the classical severity estimator's feature inputs. They do not establish causal feature importance and do not ablate the multimodal or GATv2 model.

## Paired fold differences

Differences are first-named model minus second-named model. Intervals use a paired t critical value with four degrees of freedom; with only five folds they are descriptive and do not establish statistical significance.

| Contrast | Metric | Mean paired difference | Descriptive 95% interval |
|---|---|---:|---:|
| multimodal_gnn_text_minus_gatv2_corrected | severity_macro_f1 | +0.2602 | +0.0891 to +0.4313 |
| multimodal_gnn_text_minus_gatv2_corrected | binary_micro_f1 | +0.3693 | +0.1714 to +0.5672 |
| multimodal_gnn_text_minus_gatv2_corrected | prr_masked_rmse | -0.2857 | -0.3490 to -0.2224 |
| multimodal_gnn_text_minus_classical_extratrees | severity_macro_f1 | +0.0245 | -0.0020 to +0.0510 |
| multimodal_gnn_text_minus_classical_extratrees | binary_micro_f1 | +0.3690 | +0.3458 to +0.3923 |
| multimodal_gnn_text_minus_classical_extratrees | prr_masked_rmse | -0.0780 | -0.1047 to -0.0512 |
| gatv2_corrected_minus_classical_extratrees | severity_macro_f1 | -0.2358 | -0.3897 to -0.0818 |
| gatv2_corrected_minus_classical_extratrees | binary_micro_f1 | -0.0003 | -0.1891 to +0.1885 |
| gatv2_corrected_minus_classical_extratrees | prr_masked_rmse | +0.2077 | +0.1479 to +0.2676 |

## Runtime, checkpoints, and recommendation

| Model | Fold | Selected epoch | Training seconds | Peak CUDA allocation |
|---|---:|---:|---:|---:|
| Existing multimodal GNN + text | 0 | n/a | not recorded | n/a |
| Existing multimodal GNN + text | 1 | n/a | not recorded | n/a |
| Existing multimodal GNN + text | 2 | n/a | not recorded | n/a |
| Existing multimodal GNN + text | 3 | n/a | not recorded | n/a |
| Existing multimodal GNN + text | 4 | n/a | not recorded | n/a |
| Corrected GATv2-inspired | 0 | 50 | 16.2 | 209.4 MiB |
| Corrected GATv2-inspired | 1 | 8 | 3.1 | 211.5 MiB |
| Corrected GATv2-inspired | 2 | 9 | 3.6 | 210.8 MiB |
| Corrected GATv2-inspired | 3 | 6 | 2.5 | 209.5 MiB |
| Corrected GATv2-inspired | 4 | 7 | 3.0 | 213.3 MiB |
| Classical ExtraTrees | 0 | n/a | 466.0 | n/a |
| Classical ExtraTrees | 1 | n/a | 290.1 | n/a |
| Classical ExtraTrees | 2 | n/a | 277.8 | n/a |
| Classical ExtraTrees | 3 | n/a | 277.3 | n/a |
| Classical ExtraTrees | 4 | n/a | 313.3 | n/a |

The archived multimodal manifest does not contain reliable wall-clock durations; its selected epoch counts and fold histories are preserved. The classical models train on CPU; GPU memory is not applicable. Detailed model and software settings are in each source run manifest.

- Severity (macro-F1): highest pooled result in this comparison is **Existing multimodal GNN + pharmacology text**. Review per-class recall, especially the minority `Minor` class, alongside macro-F1.
- Binary adverse-event labels (fixed 0.5 micro-F1): highest pooled result is **Existing multimodal GNN + pharmacology text**. Compare macro-F1 and per-label metrics as well; weighted outputs are not necessarily calibrated.
- PRR (positive-truth masked RMSE): lowest pooled result is **Existing multimodal GNN + pharmacology text**. This is an error metric only on positive observed values, not all cells.

These are task-specific, descriptive recommendations from this dataset and split. The five fold pairs are not independent replications, differences are not claims of statistical significance, and the benchmark is not a paper-benchmark reproduction. No model is deployed or substituted for production.

## Reproduction artifacts

Comparison run directory: `research_baselines\final_comparison\runs\comparison_benchmark_20261024_07`. It contains the per-model run directories, copied and verified multimodal artifacts, fold checkpoints, predictions, logs, configurations, manifests, and this report. Re-run with the command in the comparison README and a new run ID to preserve these artifacts.

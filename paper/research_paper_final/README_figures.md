# Figure guide

All figures are vector PDF plus 400-DPI PNG. Plots state their evaluation split/protocol in titles or captions; all metrics and plots are from grouped five-fold OOF training rows. `evidence/figure_provenance.md` maps every item to its exact source artifact. The detailed point file for the 164,684 PRR observations is intentionally preserved as a CSV.

1. `architecture` — complete P1 molecular/pharmacological shared drug encoder, symmetric pair encoder, and three heads.
2. `molecular_message_passing` — bond-conditioned messages and residual node updates within a molecular graph; does not imply cross-drug mechanism detection.
3. `pharmacology` — training-fitted text reductions, CYP slots, missingness, and learned projection.
4. `multimodal_fusion` and `workflow` — symmetric fusion/task outputs and evaluation workflow.
5. `01_training_severity_distribution` — training-label counts; official test excluded.
6. `02_fingerprint_mlp_confusion_raw` and `03_fingerprint_mlp_confusion_normalized` — Fingerprint MLP OOF predictions.
7. `p1_confusion_raw` and `p1_confusion_normalized` — P1 saved OOF confusion matrix.
8. `04_severity_macro_f1_comparison`, `05_severity_accuracy_comparison` — five-model pooled OOF results.
9. `06_side_effect_micro_metrics_comparison`, `07_side_effect_macro_f1_comparison` — five-model event scores at threshold 0.5.
10. `prr_error_comparison` — five-model pooled masked PRR RMSE and MAE.
11. `08_fingerprint_mlp_prr_actual_vs_predicted`, `09_fingerprint_mlp_prr_residual_distribution` — observed OOF target cells only; the high-target tail is sparse and model predictions are compressed.
12. `10_five_fold_stability_comparison` — per-fold severity Macro-F1, event micro-F1, and PRR RMSE.

The CSV sources are in `tables/`; the PNGs are convenient for review and the PDFs should be used in the IEEE paper.

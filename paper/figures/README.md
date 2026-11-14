# DDI paper figures

## Figure 01: Training severity distribution

Counts and percentages from all 15,284 labeled training rows. The same rows each occur once in the grouped five-fold OOF evaluation.

## Figure 02: Fingerprint MLP raw confusion matrix

Raw OOF counts. Rows are Actual; columns are Predicted. Class support is shown on the axes.

## Figure 03: Fingerprint MLP normalized confusion matrix

Each actual-class row is divided by its observed support; this shows within-class recall distribution.

## Figure 04: Severity macro-F1 comparison

Pooled OOF macro-F1 across the five matched models.

## Figure 05: Severity accuracy comparison

Pooled OOF accuracy across the five matched models.

## Figure 06: Side-effect micro metrics

Pooled micro-precision, micro-recall, and micro-F1 over the 50 adverse-event labels at threshold 0.5.

## Figure 07: Side-effect macro-F1 comparison

Pooled macro-F1 across labels as recorded by the evaluator.

## Figure 08: Fingerprint MLP PRR actual versus predicted

OOF prediction against finite positive observed PRR targets only; dashed line is y=x. Values use original PRR units.

## Figure 09: Fingerprint MLP PRR residual distribution

Residual is predicted minus actual PRR over the same positive observed OOF cells.

## Figure 10: Five-fold stability

Points show each saved fold value; black diamonds and error bars show the five-fold mean and sample SD. PRR RMSE is lower-is-better.

## Figure 11: ExtraTrees feature-subset ablation

Saved severity-only feature-block results. This is not a graph/text/pharmacology modality ablation.

## Protocol and interpretation

All model comparisons use the completed seed-42, five-fold `ddi-pair-fold-v1` split, grouped by unordered raw-SMILES pair, and 15,284 training rows. OOF means each row is predicted by a model that did not train on that row. No official test results are included. The P1 archived OOF artifact is included once; duplicate R1 is not counted. These figures do not establish unseen-drug or scaffold generalization, statistical significance, clinical probability, or clinical utility.

## Data files

Each CSV records the plotted numerical values. `08_09_fingerprint_mlp_prr_oof_points.csv` is shared by Figures 8 and 9. See `figure_provenance.md` for exact source paths, array keys, saved metric fields, and transformations.

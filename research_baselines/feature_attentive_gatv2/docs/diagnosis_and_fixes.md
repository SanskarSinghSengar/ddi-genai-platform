# GATv2 baseline collapse diagnosis and controlled pilot

**Date:** 2026-10-24  
**Scope:** Baseline-only diagnosis. The previous five-fold run, source dataset, production model, and application were preserved. No new full five-fold training was launched.

## Diagnosis

The saved full-run predictions agree with `evaluation.json`. Across all 15,284 OOF rows, the severity confusion matrix is `[[0, 0, 4086], [0, 0, 630], [0, 0, 10568]]`; every prediction is `Moderate`. The reported accuracy, 0.691442, is exactly the dataset's Moderate prevalence, while macro-F1 is 0.272526.

The binary score is also consistent with the saved predictions. Only 110 of 764,200 label cells exceed the fixed 0.5 threshold, against roughly 21.5% positive prevalence overall; the resulting micro-F1 is 0.0004005. Saved probabilities have median 0.1725 and maximum 0.5315. Thus the near-zero thresholded score is not an evaluator arithmetic error. Unweighted BCE favors probabilities below 0.5 for labels whose observed prevalence is only 18.2%–27.4%; almost no cells cross the unadjusted threshold.

The most strongly supported objective flaw is the unweighted sum of three differently scaled losses. Reconstructing the component losses from the OOF predictions and labels gives severity CE 0.7404, binary BCE 0.5354, and positive-mask raw-scale PRR MSE 22.2948. The PRR term contributes about 94.6% of that sum. The positive PRR targets are long-tailed (median 2.5, maximum 240), while the model's OOF PRR predictions are tightly compressed (median 3.35, maximum 7.14). Old logged train losses fell from 39.41–41.72 to 24.66–26.80 across folds; inner-validation losses fell from 36.47–43.87 to 21.12–26.78. Training therefore updated, but the combined objective gave the large-scale regression target much greater numerical influence. Each saved checkpoint's optimizer had 30 steps per parameter.

Severity labels and indices are consistent: prepared metadata lists `[Major, Minor, Moderate]`, and the saved confusion matrix, supports, and OOF evaluator use that order. The class distribution is highly imbalanced (4,086 / 630 / 10,568), and the old CE was unweighted. This supports a secondary imbalance hypothesis, but the audit does not establish it as the sole cause of collapse.

No split or preprocessing leakage was found in the inspected path. Outer rows are held out by deterministic unordered-pair hashing; early stopping uses a second target-blind grouped split from the outer training rows; the descriptor scaler is fit on drugs appearing in inner-fit pairs; and the graph is made from inner-fit pair inputs without labels. Evaluation uses the saved probabilities and does not choose thresholds or epochs.

## Corrections

Changes are isolated to the research baseline:

- Compute inverse-frequency severity class weights from each fold's inner-fit labels only.
- Compute per-label binary positive weights from each fold's inner-fit labels only. This changes the decision balance at a fixed 0.5 threshold; weighted sigmoid outputs are not calibrated probabilities.
- Transform positive PRR targets with `log1p`, then standardize each output using its positive inner-fit values only. Train masked MSE in that space and inverse-transform saved predictions with `expm1`, clipped at zero to respect the non-negative PRR domain.
- Keep the existing grouped five-fold assignment, symmetric pair representation, fit-only descriptor scaler, and inner-only early stopping. No outer-fold score was used to select the balancing weights, threshold, epoch, or model settings.
- Log task-specific training/inner-validation losses, gradient norms, and parameter update distance. Add `--fold N` for a one-fold controlled pilot; it does not imply complete five-fold coverage.
- Resolve explicit evaluation output paths relative to the baseline directory, consistent with data and run paths. The pilot evaluation was moved into its baseline run directory after this path issue was noticed.

The first balanced pilot (run suffix `_02`) exposed negative PRR estimates from an unconstrained linear output and is preserved as an intermediate artifact. The final controlled pilot uses the non-negative `log1p`/`expm1` target transform (run suffix `_03`). Neither pilot overwrote the original full run.

## Tests and checks

- `python -m unittest discover -s research_baselines/feature_attentive_gatv2/tests -v`: **13 passed**. Includes fit-only task-statistic calculations, configured class-dimension preservation, pair symmetry, feature dimensions, grouped split behavior, and graph-edge leakage checks.
- `scripts/validate_prepared.py`: passed. Confirmed 15,284 rows, 958 drugs, feature dimensions 2,048 / 167 / 11, finite features, valid labels, and expected five-fold row counts.
- `scripts/check_environment.py`: passed under `ddi_ai` with Python 3.11.16, PyTorch 2.11.0+cu130, CUDA available, RTX 3050 Laptop GPU, and working RDKit 2026.03.6.
- `pytest` is not installed in the existing environment; no package was installed. The repository's `unittest` suite was used instead.
- Recomputed pilot severity accuracy, macro-F1, and confusion matrix independently from `validation_predictions.npz`; values exactly match `evaluation.json`. All pilot logits-derived probabilities and PRR predictions are finite, and saved PRR predictions are non-negative.

## Controlled fold-0 pilot

Seed 42, same deterministic grouped fold 0 as the original run. It used 9,742 inner-fit rows, 2,480 inner early-stop rows, and 3,062 outer validation rows. The best checkpoint was epoch 30, selected by inner grouped validation loss only. Training took 3.24 seconds, peak allocated CUDA memory was 176,983,552 bytes (~169 MiB), all 30 train and inner-validation losses were finite, the minimum pre-clipping gradient norm was 0.217, and the parameter update L2 distance from initialization was 5.167. The optimizer checkpoint records 30 steps.

| Fold-0 metric | Original run | Corrected pilot |
|---|---:|---:|
| Severity accuracy | 0.68877 | 0.66982 |
| Severity macro-F1 | 0.27190 | 0.58746 |
| Binary micro-F1 at 0.5 | 0.00000 | 0.35967 |
| Positive-mask PRR RMSE | 4.87199 | 4.91339 |
| Predicted severity class counts `[Major, Minor, Moderate]` | `[0, 0, 3062]` | `[1175, 497, 1390]` |

Corrected pilot confusion matrix (true rows, predicted columns in `[Major, Minor, Moderate]` order):

```text
[[650,  60,  101],
 [ 14, 120,    8],
 [511, 317, 1281]]
```

Pilot per-class precision / recall / F1:

| Severity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Major | 0.55319 | 0.80148 | 0.65458 | 811 |
| Minor | 0.24145 | 0.84507 | 0.37559 | 142 |
| Moderate | 0.92158 | 0.60740 | 0.73221 | 2,109 |

The corrected pilot predicted 36,971 positive binary label cells at 0.5, compared with 33,722 true positive cells in those rows. Binary micro-precision was 0.34386 and recall was 0.37699. Positive-mask PRR MAE was 2.35390 over 33,722 entries; saved PRR predictions ranged from 0.626 to 10.956. Per-label metrics are in the pilot's `evaluation.json`.

This single fold demonstrates non-constant severity predictions and a substantial change in binary predictions under the corrected objective. Accuracy is lower than the old fold-0 result, and PRR RMSE is slightly higher. These are pilot observations only, not a full grouped-five-fold result or evidence of overall improvement. The original full run's pooled 0.69144 accuracy / 0.27253 macro-F1 is not directly compared to a one-fold pilot as if they had identical evaluation coverage. No comparison to the paper's benchmark is supported.

## Artifacts and run status

- Original completed run preserved at `runs/gatv2_grouped5_seed42_20261024_01/`.
- Final corrected one-fold pilot: `runs/diagnosis_logprr_balanced_fold0_seed42_20261024_03/` (`best.pt`, `latest.pt`, descriptor and task-statistic snapshots, fold predictions, manifest, training log, and evaluation).
- Intermediate balanced/raw-PRR pilot preserved at `runs/diagnosis_balanced_fold0_seed42_20261024_02/` to retain the observed output-domain issue.
- An initial pilot setup attempt at suffix `_01` stopped before training because its redirected log made the output directory non-empty; its error log is retained. The successful pilot used a fresh output directory and a separate log path during startup.

The corrected implementation is ready for a **new** grouped five-fold evaluation, with the same inner-only early-stopping protocol. This pilot does not establish five-fold performance, calibrated binary probabilities, scaffold generalization, or exact reproduction of the 2026 paper. No new five-fold run was started.

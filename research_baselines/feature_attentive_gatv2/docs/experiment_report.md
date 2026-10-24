# Feature-Attentive GATv2-inspired baseline: grouped five-fold experiment

## Status and scope

The full grouped five-fold training run and strict evaluation completed successfully on 2026-10-24. All five folds completed; there were no failed folds, non-finite losses, or CUDA out-of-memory events. This is a **GATv2-inspired adaptation**, not a verified exact reproduction of the paper. The paper PDF/supplement, official implementation, and paper benchmark were not present or found during setup; see [paper versus implementation](paper_vs_implementation.md).

The experiment uses the repository's `data/raw/train.csv` only (15,284 rows; 958 unique SMILES; 14,784 unordered pair groups). It uses the three observed severity labels (`Major`, `Minor`, `Moderate`), 50 named adverse-event binary labels, and 50 PRR targets. No official test rows or labels were loaded. No non-interaction examples were fabricated; these binary labels are not interaction-existence labels, and severity is not interpreted as interaction type.

## Reproducibility and protocol

- Seed: 42; deterministic `ddi-pair-fold-v1` SHA-256 grouping, five folds, unordered raw-SMILES pair key.
- Outer fold row counts: 3,062 / 2,994 / 3,061 / 3,109 / 3,058. Each source row appears in exactly one outer validation fold; no unordered pair crosses folds.
- For early stopping, each outer training partition is divided again by a target-blind unordered-pair hash. The inner early-stop rows never enter the optimizer or descriptor scaler. Outer validation rows are used only to generate final predictions.
- Per-fold fit/early-stop/outer-validation rows are recorded in the run manifest. The model trains on the inner fit subset and does not refit on the early-stop rows after selecting an epoch.
- Features: Morgan radius 2 (2,048), MACCS (167), and 11 physicochemical descriptors including net formal charge. Feature views receive learned softmax attention, feed a two-layer compact GATv2-style encoder, and use symmetric pair fusion `[hA+hB, |hA-hB|, hA*hB]`.
- Effective optimizer input was the complete fit-fold pair set and training graph (full-fold forward) in FP32; mixed precision and minibatching were not used. Descriptor scaling was fitted on the inner fit rows only.
- Heads: observed-label severity classification, 50-label binary adverse-event classification, and 50-output PRR regression. PRR loss/metrics mask to positive ground-truth entries. Binary metrics use the fixed 0.5 threshold.
- Environment: Python 3.11.16; PyTorch 2.11.0+cu130; CUDA on NVIDIA RTX 3050 6GB Laptop GPU; RDKit 2026.03.6; NumPy 2.4.6; scikit-learn 1.9.1.
- GPU peak allocated memory by fold was 163-181 MB as reported by PyTorch; no OOM occurred. Epoch cap was 30 and patience was 5. Inner validation loss continued improving through epoch 30 in every fold, so each selected epoch was 30 and patience did not stop the run earlier.
- GPU scatter reductions may prevent bitwise-identical reruns. The run manifest records configuration, input SHA-256, environment, commit, and fold durations.

## Pooled outer-fold results

All metrics below are calculated from the 15,284 out-of-fold predictions.

### Severity

- Accuracy: **0.69144** (69.14%)
- Macro-F1: **0.27253**
- Confusion matrix, rows=true and columns=predicted in order Major, Minor, Moderate:

```text
[[    0,    0,  4086],
 [    0,    0,   630],
 [    0,    0, 10568]]
```

The saved class mapping is `[Major, Minor, Moderate]`; predictions were all `Moderate`. Per-class metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Major | 0.00000 | 0.00000 | 0.00000 | 4,086 |
| Minor | 0.00000 | 0.00000 | 0.00000 | 630 |
| Moderate | 0.69144 | 1.00000 | 0.81758 | 10,568 |

The accuracy equals the majority-class prevalence, so the severity head did not learn useful separation in this run.

### Binary adverse-event targets

- Micro-F1 at the fixed 0.5 threshold: **0.00040**
- Micro-precision: 0.30000; micro-recall: 0.00020
- All 50 per-label precision, recall, F1, and positive support values are in `evaluation.json`.

These metrics describe the provided adverse-event labels only. They are not binary DDI-existence metrics. The near-zero score reflects that the trained model produced almost no positive predictions at the fixed threshold.

### PRR

- Positive-truth masked RMSE: **4.72173**
- Positive-truth masked MAE: **2.39481**
- Evaluated positive entries: **164,684**

### Fold metrics and run details

| Fold | Rows | Accuracy | Macro-F1 | Binary micro-F1 @ 0.5 | Positive PRR RMSE | Selected epoch | Training seconds | Peak allocated VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3,062 | 0.68877 | 0.27190 | 0.00000 | 4.87199 | 30 | 4.47 | 164.5 MB |
| 1 | 2,994 | 0.68904 | 0.27197 | 0.00215 | 4.75148 | 30 | 2.96 | 173.3 MB |
| 2 | 3,061 | 0.69291 | 0.27287 | 0.00000 | 4.61837 | 30 | 2.78 | 169.3 MB |
| 3 | 3,109 | 0.69379 | 0.27307 | 0.00000 | 4.75113 | 30 | 3.12 | 170.1 MB |
| 4 | 3,058 | 0.69261 | 0.27280 | 0.00000 | 4.61008 | 30 | 3.09 | 169.9 MB |

The summed fold training timers are approximately 16.4 seconds; this excludes environment startup and data preparation. The smoke run was separate and is not included in these results.

## Baseline comparison

The requested reference is 82.17% accuracy / 0.7094 macro-F1. Against those figures, this run is lower by **13.03 percentage points** in accuracy and **0.4369** macro-F1. The supplied figures' exact run manifest/split provenance was not found in the repository, so treat that comparison cautiously.

The repository's saved OOF audit reports 81.5166% / 0.7078 on 15,284 rows using grouped five-fold pair validation, with the same fold row counts. Relative to that documented result, this adaptation is lower by **12.37 percentage points** in accuracy and **0.4353** macro-F1. Dataset and fold grouping are aligned; the model, training procedure, and early-stop handling differ. No improvement is supported. This run's all-majority severity predictions make it a poor predictive baseline despite successful execution.

## Artifacts

Run directory: `research_baselines/feature_attentive_gatv2/runs/gatv2_grouped5_seed42_20261024_01/`

- `fold_0/` through `fold_4/`: `best.pt`, `latest.pt`, training-only descriptor scaler, and outer-fold validation predictions.
- `run_manifest.json`: completed status, run configuration, input checksum, environment, fold sizes, selected epochs, durations, and memory.
- `evaluation.json`: pooled metrics, all 50 per-label metrics, fold-level metrics, and completeness flag.
- `training.log`: epoch progress, finite losses, and GPU memory records.
- `evaluation.log`: evaluator summary.

The smoke run and its logs are also kept in separate baseline-only paths and are not used in the final report.

## Limitations and interpretation

1. This is not a faithful paper reproduction; exact architecture, losses, dataset, and split details could not be checked against the full publication or official code.
2. The available data do not contain non-interaction examples, so interaction-existence detection is not evaluated.
3. There is no Contraindication training support; only the three observed severity classes can be predicted/evaluated.
4. Pair grouping prevents exact and reversed raw-SMILES pair leakage, but not individual-drug or scaffold overlap.
5. Outer folds were not used for early stopping or model selection. Each checkpoint was selected on its inner grouped holdout; outer predictions are an untouched estimate for this run.
6. The objective sums unweighted severity, binary, and raw-scale masked PRR losses. The run's severity collapse and low binary recall indicate that loss scaling/task balance needs a separately pre-specified follow-up experiment. Any such work must retain the inner-only selection protocol and must not use these outer predictions to select hyperparameters.
7. The feature-attention weights are model internals, not causal explanations.

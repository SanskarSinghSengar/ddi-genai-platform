# Five-Fold Molecular Severity Baseline

## Experiment configuration

- Architecture: one shared two-layer `MolecularGNNEncoder` for both drugs, `SymmetricDrugPairEncoder`, and a three-class severity head.
- Loss: class-weighted multiclass focal loss; `gamma = 2.0`; alpha weights are computed independently from each training fold only.
- Validation: deterministic five-fold grouping by `tuple(sorted((SMILES_A.strip(), SMILES_B.strip())))`, assigned by the documented SHA-256 pair-fold rule (seed 42). The same pair group is kept wholly in train or validation.
- Hyperparameters: 5 epochs, batch size 8, learning rate 0.001, weight decay 0.0001, seed 42, CUDA, AMP enabled.
- Classes: Major, Moderate, Minor. Contraindication is excluded because it has zero training examples and is not learnable in this experiment.
- Data: training CSV only; no external data or test labels were used.

## Per-fold results

Class counts are shown as Major / Moderate / Minor. Class metric cells are precision / recall / F1.

| Fold | Train rows / groups | Validation rows / groups | Train counts | Val counts | Best epoch | Macro F1 | Accuracy | Major P/R/F1 | Moderate P/R/F1 | Minor P/R/F1 | Runtime (s) | Peak CUDA (MiB) |
|---:|---:|---:|---|---|---:|---:|---:|---|---|---|---:|---:|
| 0 | 12222 / 11829 | 3062 / 2955 | Major 3275, Moderate 8459, Minor 488 | Major 811, Moderate 2109, Minor 142 | 5 | 0.42558 | 0.51796 | 0.310/0.559/0.399 | 0.721/0.523/0.607 | 0.403/0.204/0.271 | 241.64 | 24.6 |
| 1 | 12290 / 11879 | 2994 / 2905 | Major 3276, Moderate 8505, Minor 509 | Major 810, Moderate 2063, Minor 121 | 3 | 0.42982 | 0.68303 | 0.456/0.178/0.256 | 0.712/0.913/0.800 | 0.545/0.149/0.234 | 254.75 | 24.6 |
| 2 | 12223 / 11821 | 3061 / 2963 | Major 3278, Moderate 8447, Minor 498 | Major 808, Moderate 2121, Minor 132 | 5 | 0.52779 | 0.62463 | 0.414/0.713/0.524 | 0.816/0.612/0.700 | 0.481/0.288/0.360 | 242.86 | 24.4 |
| 3 | 12175 / 11781 | 3109 / 3003 | Major 3243, Moderate 8411, Minor 521 | Major 843, Moderate 2157, Minor 109 | 3 | 0.34062 | 0.69025 | 0.941/0.019/0.037 | 0.697/0.981/0.815 | 0.250/0.128/0.170 | 244.23 | 24.0 |
| 4 | 12226 / 11826 | 3058 / 2958 | Major 3272, Moderate 8450, Minor 504 | Major 814, Moderate 2118, Minor 126 | 5 | 0.45100 | 0.52453 | 0.368/0.839/0.511 | 0.843/0.416/0.557 | 0.258/0.317/0.285 | 236.18 | 24.5 |

## Aggregate results

- Macro F1: **0.43496 ± 0.05982** (population standard deviation across folds).
- Accuracy: **0.60808** mean across folds.
- Major F1: **0.34539 ± 0.18175**.
- Moderate F1: **0.69561 ± 0.10223**.
- Minor F1: **0.26388 ± 0.06251**.
- Total training wall time: 1262.99 seconds.
- Mean epoch time: 48.73 seconds.
- Mean training throughput: 276.28 rows/second.
- Maximum CUDA allocation: 24.6 MiB.

## Aggregate confusion matrix

Rows are actual labels; columns are predicted labels. Class order: Major, Moderate, Minor.

```text
[
  [
    1872,
    2194,
    20
  ],
  [
    3050,
    7282,
    236
  ],
  [
    120,
    371,
    139
  ]
]
```

## Limitations

- These are internal pair-grouped validation results on this dataset; they do not establish performance on new datasets, unseen drugs, or unseen chemical scaffolds.
- Pair grouping blocks exact unordered raw-SMILES pair leakage, but drugs and related scaffolds can occur across folds; alternate SMILES encodings of the same molecule may not share a raw-SMILES key.
- Contraindication has no training examples and was not evaluated or predicted.
- Conflicting row labels for repeated pairs are retained; grouping prevents those rows from crossing folds but does not remove label ambiguity.
- Fold metrics vary; report mean and fold standard deviation rather than treating one best fold as a generalization estimate.

Per-fold JSON and checkpoints are listed in `artifacts/training/severity_5fold_summary.json`.

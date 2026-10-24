# Model and artifact audit

## Scope

This audit covers the dataset and artifacts used by benchmark run `benchmark_20261024_07`. It does not alter the production inference pipeline, production checkpoint, raw dataset, or prior experiment directories.

## Dataset and split

- Source: `data/raw/train.csv`, 15,284 rows, SHA-256 `b9190f70b824036586f2ba5976931ec6eebdd262d1e06c9c8d079ca8f436acf2`.
- The verified run has 958 unique drugs, 50 complete binary adverse-event columns, 50 PRR columns with zero/missing entries masked, and three severity classes: Major, Moderate, Minor.
- The outer folds are seed-42 `ddi-pair-fold-v1` assignments by unordered raw-SMILES pair. Fold sizes are 3,062; 2,994; 3,061; 3,109; and 3,058 rows. All models use this same row order and fold vector.
- The dataset has 10,568 Moderate, 4,086 Major, and 630 Minor rows. Mean binary-label prevalence is about 21.55%. PRR scoring uses finite positive observed targets only; there are 164,684 valid cells.

## Existing multimodal reference (A)

The archived source is `artifacts/runs/multitask_5fold_longer_50ep_repro_20261020_01`. Its manifest dataset hash matches the current CSV. The audit independently checked the `Pair_ID` order, severity names, binary column order and values, float32 PRR values and positive mask, row count, fold vector, and finite OOF probabilities. The exact seed-42 grouped split and all five folds matched. The archived manifest’s source commit is `ca0a95d63f53e5b8758744d019619f58f558b274`; source blobs for the training runner, multitask model/data, and pharmacology adapter were verified against the current source files.

The archived model is the repository’s molecular graph encoder with pharmacology text features and multitask severity, binary-label, and PRR heads. Its grouped OOF predictions and fold checkpoints are reused; the full production checkpoint is not used as a substitute for OOF evaluation. Archived aggregate metrics are not treated as authoritative without recomputation. This benchmark recomputes them from the verified OOF arrays; the resulting severity accuracy/macro-F1 differ slightly from previously published rounded values (82.17%/0.7094 versus 82.1774%/0.7098 here).

## New models

- **Corrected GATv2-inspired adaptation (B):** trained anew for all five outer folds using the corrected baseline implementation. Each fold uses an inner grouped stop fold selected from outer-training pairs; a fresh model then refits on all outer-training rows for the selected epoch count. Feature/task preprocessing is fit on outer training. It uses Morgan, MACCS, descriptors, and the documented GATv2-inspired pair graph. This remains an adaptation; it is not a verified exact paper reproduction.
- **Classical reference (C):** trained anew on each outer training partition. Severity uses ExtraTrees with balanced class weights. Each binary target uses an independent ExtraTrees classifier with weights estimated from that fold’s training labels. Each PRR target uses a separate ExtraTrees regressor trained only on positive observed outer-training cells, with log1p mean/scale fitted within that fold. Four severity-only feature ablations use the same folds and fixed estimator settings.

Both new model families generate predictions for all outer-validation rows. `evaluate.py` checks finite complete predictions, row count and fold alignment, maps severity classes by name, and reports common target metrics. Outer labels are used only by the evaluator after training artifacts are saved.

## Comparability and limitations

All three full models support all three target families on identical rows and folds, so direct OOF comparisons are available. None of the models provides valid interaction-existence evaluation: the dataset has no documented non-interaction examples, and none were invented. The archived model runtime is unavailable. Five paired folds provide useful descriptive uncertainty summaries but are not independent replications and do not support strong significance claims. Feature ablations apply only to the classical severity model.

## Run outcomes

The successful run is under `runs/comparison_benchmark_20261024_08/`. Earlier isolated attempts are preserved under distinct run IDs and excluded from the final metrics. In particular, a multioutput binary forest was rejected after its per-target class weights interacted across outputs and yielded 764,137 predicted positives out of 764,200 cells at threshold 0.5. The final run uses independent per-label forests; it completed all five folds and evaluation. Worker processes required an approved elevated command in this Windows environment. The manifests, checkpoints, predictions, and logs are retained in the run directories.

The recomputed pooled OOF metrics are:

| Model | Severity accuracy | Severity macro-F1 | Binary micro-F1 @ 0.5 | Binary macro-F1 | Positive-mask PRR RMSE |
|---|---:|---:|---:|---:|---:|
| Existing multimodal GNN + pharmacology text | 0.8218 | 0.7098 | 0.7239 | 0.7213 | 4.4635 |
| Corrected GATv2-inspired adaptation | 0.5866 | 0.4518 | 0.3399 | 0.3101 | 4.7465 |
| Classical ExtraTrees | 0.7578 | 0.6859 | 0.5988 | 0.5968 | 4.5413 |

For this dataset and split, the existing multimodal model is the best-supported choice for all three target families. The classical model is a substantially stronger fingerprint-only reference than the corrected GATv2 adaptation on severity and binary F1, while the GATv2 run has the worst pooled PRR RMSE. Five folds are not enough to make a strong statistical-significance claim. The all-feature classical severity model reaches macro-F1 0.6859; its combined Morgan+MACCS ablation reaches 0.6856, while physicochemical-only reaches 0.4964. These descriptive ablations do not establish causal feature importance.


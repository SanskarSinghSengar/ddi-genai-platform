# Final comparison methodology

## Common evaluation set

The benchmark uses `data/raw/train.csv` (15,284 labeled rows) and prepared drug features whose recorded source SHA-256 and SMILES row order are checked before training. The outer split is the existing deterministic `ddi-pair-fold-v1` seed-42 five-fold assignment. Each group key is the unordered pair of raw SMILES; reversed and duplicate rows therefore share a fold. All compared OOF arrays must contain row indices `0..N-1` and the exact expected fold vector.

Severity uses the three observed classes `Major`, `Minor`, and `Moderate` in the feature metadata's class order. The 50 `Target_Binary_*` columns are adverse-event labels, not interaction-existence labels. No negatives or contraindication examples are synthesized. The 50 `Target_PRR_*` values are scored only where the ground-truth value is finite and strictly positive; zero and missing targets are excluded. This is positive-observation masked RMSE/MAE, not ordinary all-cell regression error.

## Models and fitting scope

The existing multimodal molecular GNN plus pharmacology text predictions and the completed GATv2-inspired and ExtraTrees predictions are reused from benchmark `comparison_benchmark_20261024_08`. Their row alignment, source hashes, folds, class mapping, targets, masks, and finite OOF predictions were audited in `model_comparison_audit.md`. Historical numbers are recomputed by the common evaluator.

The added fingerprint linear model uses symmetric Morgan, MACCS, and physicochemical pair blocks `[a+b, abs(a-b), a*b]`. It has a multinomial logistic severity head, 50 separate logistic binary output units, and 50 separate linear PRR output units. The model is a single affine map per head trained with AdamW and the relevant cross-entropy/BCE/positive-mask regression losses. It is an explicitly documented linear neural implementation of logistic regression, rather than an sklearn solver. The inner grouped validation split selects epoch; a fresh model is refit on outer training. Descriptor scaling and PRR target transforms are fit within the appropriate training subset. Binary primary threshold is fixed at 0.5.

The added fingerprint MLP uses the same symmetric features and three heads (severity, 50 adverse-event labels, and 50 PRR targets). It has 384- and 192-unit hidden layers, AdamW, weighted severity cross-entropy, per-label positive-weighted binary BCE (negative/positive ratio clipped to 1–30, fit on the training subset), and masked Smooth L1 loss on training-subset standardized `log1p(PRR)`. An inner grouped split (same pair hashes, stop fold `(outer+1) mod 5`) selects epoch by the sum of unweighted validation losses with patience 6. A fresh model is then fit on all outer-training rows for the selected number of epochs. No outer labels inform epoch selection or preprocessing.

The fixed 0.5 binary threshold is used for precision/recall/F1. AUROC is reported for labels with both classes represented in the evaluated rows; average precision is reported when at least one positive exists. Macro ranking metrics average only the per-label metrics with the required support and include the valid-label count. Micro ranking metrics flatten the full row-by-label matrix.

## Additional model availability and ablation scope

Neither XGBoost nor LightGBM is installed in the existing `ddi_ai` environment; no packages are installed for this benchmark. The multimodal model's current drug projection concatenates GNN and pharmacology embeddings into one fixed-width representation. A faithful graph-only/text-only ablation requires a modality-specific pair encoder, fresh fold training, and separately fitted preprocessing. Merely zeroing one input would retain its learned branch and would not be a valid removal ablation. Those two ablations are therefore not reported as completed. Existing ExtraTrees feature ablations remain severity-only and are not modality ablations. Random Forest is omitted because it would largely duplicate the completed ExtraTrees reference.

## Reproduction

From the project root, in the existing `ddi_ai` environment:

```powershell
python research_baselines/final_comparison/scripts/train_additional_baselines.py --output-dir research_baselines/final_comparison/runs/additional_baselines_<NEW_ID> --device auto
python research_baselines/final_comparison/scripts/evaluate.py --additional-run research_baselines/final_comparison/runs/additional_baselines_<NEW_ID> --existing-run research_baselines/final_comparison/runs/existing_multimodal_20261020_01 --gat-run research_baselines/final_comparison/runs/gatv2_corrected_grouped5_seed42_benchmark_20261024_08 --classical-run research_baselines/final_comparison/runs/classical_extratrees_benchmark_20261024_08 --output research_baselines/final_comparison/runs/<NEW_ID>/comparison_metrics.json
```

Always use a new output path. Runtime and fold epoch selections are written to the run manifest and fold selection files. The archived multimodal model has no trustworthy elapsed-time record.

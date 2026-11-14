# Experiment inventory and evidence audit

## Primary comparison

Selected aggregate package: `research_baselines/final_comparison/runs/comparison_extension_20261024_04/`. Manifest status is completed, seed 42, five outer folds, dataset SHA-256 `b9190f70b824036586f2ba5976931ec6eebdd262d1e06c9c8d079ca8f436acf2`. The evaluator documents the split as `ddi-pair-fold-v1`: exact unordered raw-SMILES pair groups, identical rows and targets across the five configurations. The 15,284 labeled rows are train-set rows. The package does not report official-test predictions.

| Configuration | Source run | Implementation/input | Tasks and artifacts |
|---|---|---|---|
| ExtraTrees | `classical_extratrees_benchmark_20261024_08` | Morgan 2048 + MACCS 167 + 11 physicochemical descriptors; pair features sum, absolute difference, product; tree ensemble | Severity, 50 binary labels, 50 PRR; OOF NPZ and feature ablation |
| Fingerprint Logistic Regression | `additional_baselines_20261024_05` | 2,215-dimensional concatenated Morgan/MACCS per-drug features, symmetric pair expansion; affine task heads | All three tasks; OOF NPZ |
| Fingerprint MLP | same | Same fingerprint representation; hidden widths 384/192, GELU, dropout 0.25/0.15 and LayerNorm | All three tasks; OOF NPZ |
| GATv2-inspired adaptation | `gatv2_corrected_grouped5_seed42_benchmark_20261024_08` | Graph attention adaptation, exact details in run manifest/configuration; pair-grouped folds | All three tasks; fold validation predictions |
| Molecular GNN + Pharmacology (P1) | `existing_multimodal_20261020_01` | Two-layer bond-aware molecular message passing + pharmacology encoder and symmetric pair fusion; architecture details verified in source | All three tasks; archived OOF predictions |

R1 is an archived reference artifact whose OOF predictions duplicate P1 and is not counted as a sixth model. Detailed identities and source paths are in `comparison_extension_20261024_04/run_manifest.json` and `comparison_metrics.json`.

## Dataset facts checked

Training rows: 15,284. Official test rows: 3,974 (not scored here). Observed training severity labels are Major 4,086, Minor 630, Moderate 10,568; no Contraindication training examples were present. There are 50 binary adverse-event outcomes and 50 PRR targets. The selected PRR evaluation mask includes finite, positive ground-truth cells and excludes zero/missing targets; 164,684 cells. The binary decision threshold in the common evaluator is 0.5.

## Configuration and missing evidence

P1 source manifest documents 50 maximum epochs, batch size 8, AdamW, learning rate 0.001, weight decay 0.0001, equal task loss weights, inverse-frequency severity class weighting, AMP, gradient clipping at 1.0, early stopping patience 5, ReduceLROnPlateau, seed 42, nested grouped five-fold selection, and RTX 3050 6 GB. Preprocessing configuration is indication TF-IDF/SVD 32, warning TF-IDF/SVD 64, CYP450 slots 16 plus three missingness indicators. P1 records environment versions and hardware.

Some fold-level classical configurations and machine-readable per-class metrics are available across component run artifacts, but the paper intentionally avoids implying that every run shared the same optimizer or neural architecture. No verified inference-time, peak memory, parameter-count or training-time comparison is present in the selected common report, so none is claimed. There is no unseen-drug evaluation. No causal interpretation, clinical probability, or direct clinical benefit is measured.

## Figure availability

Saved artifacts support severity distribution, OOF confusion matrices, pooled comparisons, PRR scatter/residuals, five-fold stability and ExtraTrees severity feature subset ablation. This paper package includes the Fingerprint MLP confusion matrix available from saved OOF predictions. The previously generated figure provenance is in `paper/figures/figure_provenance.md`. PRR comparison bars are computed directly from saved pooled metrics; the source values are documented in `numerical_provenance.md`.

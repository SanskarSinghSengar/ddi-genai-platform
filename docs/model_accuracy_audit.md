# DDI severity accuracy audit

**Scope:** read-only audit of the saved `multitask_5fold_longer_50ep_20261014` run. No training was launched and no model, configuration, checkpoint, adapter, dataset, submission, or existing run artifact was changed. This file is the only artifact created for this audit.

## Executive summary

The 81.52% pooled OOF accuracy is reproducible from the saved predictions and labels. The audit found no row/target alignment error, metric-calculation error, preprocessing fit leakage, or unordered-pair split leakage in this dataset. The largest error block is confusion between Major and Moderate (2,198 of 2,825 errors); the 630-row Minor class has only 54.76% recall. The weighted severity loss already addresses imbalance, but accuracy and macro-F1 optimize different trade-offs.

The strongest actionable architecture finding is that the manifest specifies dropout `0.1`, while both the molecular and pharmacology encoders are constructed with `dropout=0.0`; the pair projection also has no dropout. The inner selection histories show falling training severity loss and higher/rising validation severity loss, consistent with overfitting. This makes an explicit, nested-CV dropout ablation the best next experiment. It is a hypothesis, not a guarantee of 90% accuracy. Reaching 90% requires at least 1,297 additional correct predictions on these 15,284 rows.

## Verified baseline

The saved metric file reports pooled grouped OOF severity accuracy **81.5166%** and macro-F1 **0.7078**. The OOF predictions contain 15,284 rows and three class probabilities per row. Recomputed accuracy, confusion matrix, fold scores, and class metrics agree with the saved results.

| Metric | Major | Moderate | Minor | Overall |
|---|---:|---:|---:|---:|
| Support | 4,086 | 10,568 | 630 | 15,284 |
| Precision | 0.6974 | 0.8888 | 0.5022 | — |
| Recall | 0.7670 | 0.8497 | 0.5476 | — |
| F1 | 0.7305 | 0.8689 | 0.5239 | 0.7078 macro-F1 |
| Accuracy | — | — | — | 0.8152 |

Confusion matrix counts (rows are true labels; columns are predicted labels):

| True \\ Predicted | Major | Moderate | Minor |
|---|---:|---:|---:|
| Major | 3,134 | 900 | 52 |
| Moderate | 1,298 | 8,980 | 290 |
| Minor | 62 | 223 | 345 |

| Outer fold | OOF rows | Accuracy | Macro-F1 | Selected inner epoch |
|---:|---:|---:|---:|---:|
| 0 | 3,062 | 0.8063 | 0.7168 | 18 |
| 1 | 2,994 | 0.8367 | 0.7253 | 31 |
| 2 | 3,061 | 0.7968 | 0.6979 | 17 |
| 3 | 3,109 | 0.8212 | 0.6867 | 17 |
| 4 | 3,058 | 0.8152 | 0.7023 | 21 |

Accuracy is 12.38 percentage points above the majority-class-only rate (10,568 / 15,284 = 69.14%). The most frequent errors are Moderate→Major (1,298) and Major→Moderate (900), together 2,198 / 2,825 errors. The next largest are Moderate→Minor (290) and Minor→Moderate (223). Thus, resolving the Major/Moderate boundary contributes most directly to the accuracy gap; the weak Minor metrics remain important and must be guarded during tuning.

For maximum softmax confidence, correct predictions have mean 0.9256, median 0.9916, and interquartile range 0.9101–0.9999. Incorrect predictions have mean 0.7961, median 0.8238, and interquartile range 0.6460–0.9620. Wrong predictions are often confident; this motivates calibration diagnostics but does not by itself prove miscalibration.

## Evaluation and leakage audit

- `oof_predictions.npz` has 15,284 `pair_ids`, matching `train.csv` row-for-row. Its severity targets match the CSV labels exactly; class order is `Major`, `Moderate`, `Minor`. All rows have finite probability vectors whose sums are within float32 tolerance of 1.0. The stored `fold` array exactly matches a fresh run of the deterministic fold assignment.
- `assign_pair_folds` sorts the **trimmed raw SMILES strings** lexicographically and assigns `SHA256("ddi-pair-fold-v1" + JSON([seed, pair])) mod 5`; it does not use target labels. Exact repeats and reversed exact-string pairs therefore share a fold. The code name/manifest wording “canonical” is stronger than the implementation: the key itself does not RDKit-canonicalize SMILES.
- To test that limitation against this specific dataset, I independently canonicalized both structures with RDKit using isomeric SMILES. There are 14,784 raw pair groups and 14,784 canonical isomeric pair groups, with **zero canonical pair groups crossing folds**. Thus no missed SMILES-alias leakage was found in this run’s dataset, though future data should group on a stable chemical identity key.
- There are 500 rows beyond one row per unordered pair (989 rows belong to 489 repeated-pair groups). There are no exact duplicate full rows. Twenty-nine repeated pair groups (61 rows) have more than one severity label; three groups (six rows) also have identical raw model-visible text fields across the conflicting labels and identical OOF predictions. This is a real, small label-consistency issue, but it cannot account for the full error gap. Repeated-pair rows have 15.77% error versus 18.67% for singleton-pair rows; this descriptive comparison is confounded and is not evidence that repeats improve generalization.
- The nested protocol uses an outer pair fold only for final OOF scoring. Within each outer-training partition, a second hash split selects epochs and LR schedule. The winning epoch is refit on all outer-training rows before outer scoring. `prepare_multitask_data` fits TF-IDF/SVD and the CYP vocabulary on the passed training rows only; the inner and outer adapters are saved separately. The molecular graph cache parses SMILES deterministically and learns no statistics. Targets and `Pair_ID` are not model inputs.
- OOF predictions are written back by a unique `Pair_ID`→CSV-row map, with guards against assigning a row twice or leaving rows unpredicted. The evaluation computes severity prediction by softmax argmax, then sklearn accuracy and macro-F1 with all three class IDs included. Recomputed scores match the saved metrics. No metric bug was found.
- Pair grouping does not hold out individual drugs: compounds may occur in both outer training and validation pairs. The score estimates performance on unseen unordered pairs drawn from this dataset’s compound pool, not on pairs of entirely unseen drugs.

## Learning, architecture, and likely limits

**Verified from code and saved history:**

- Training uses AdamW, learning rate `1e-3`, weight decay `1e-4`, batch size 8, gradient clipping at 1.0, CUDA AMP, equal task-loss coefficients, and severity-weighted cross-entropy with inverse-frequency class-weight power 1.0. Class weights are calculated from the current training partition only. Severity loss is not focal loss in this run.
- Inner selection maximizes severity macro-F1. ReduceLROnPlateau also watches inner macro-F1 (factor 0.5, patience 2, absolute threshold 0.001, minimum LR `1e-5`); early stopping uses patience 5 and minimum significant improvement 0.001. The 50-epoch cap was not reached: selection ran 22–35 epochs and selected 17–31. All five runs stopped after exhausting patience.
- At selected epochs, inner training/validation severity CE was respectively: fold 0 `0.372/0.661`; fold 1 `0.208/0.939`; fold 2 `0.399/0.558`; fold 3 `0.406/0.610`; fold 4 `0.386/0.639`. At each run’s final selection epoch, training severity loss was lower while validation severity loss was higher than at the selected epoch. This supports overfitting in the selection runs; it does not prove that more epochs alone will help. Outer refit histories have training loss only, as intended, and cannot establish outer-fold train/validation gaps.
- The run uses the same seed 42 for each fold. This makes it reproducible but does not measure variance across random seeds. Fold accuracy spans 79.68–83.67%; fold Minor recall spans 43.12–64.79%, partly on only 109–142 Minor examples per fold.
- The model uses a two-layer bond-aware message-passing GNN with a 64-dimensional molecular embedding, a 128-dimensional pharmacology embedding, a shared 128-dimensional drug projection, and a 64-dimensional symmetric pair vector (sum, absolute difference, product). Heads predict three severity logits, 50 binary logits, and 50 PRR values.
- The pharmacology adapter builds training-only TF-IDF unigram/bigram features, reduces Indication to 32 and Warning to 64 components with TruncatedSVD, and encodes CYP450 in 16 slots (top 14 plus unknown/missing) with three missingness indicators. This is a compact text representation, not a pretrained language model. The current model does not include Morgan fingerprints or molecular descriptors; those are possible derived-from-SMILES features if allowed by the competition rules.
- The run manifest records dropout `0.1`, but `MultimodalDrugPairEncoder` passes `dropout=0.0` to both `MolecularGNNEncoder` and `PharmacologyEncoder`; the pair projection has no dropout. Thus the declared dropout is not active in the model. This is a verified configuration/implementation mismatch and a promising experiment, not proof of the cause of the score.
- All three task losses have coefficient 1.0. At selected epochs, validation PRR loss is around 1.67–1.87, versus severity loss around 0.56–0.94 and binary loss around 0.30–0.33. PRR is the largest scalar component, but scalar loss magnitude alone does not demonstrate harmful gradient interference. Only task ablations can test that hypothesis.
- The final application checkpoint is a separate full-data refit (15,284 rows, zero validation rows, 18 epochs by the median selected-epoch rule). It is not the source of the five-fold OOF predictions and cannot independently validate OOF accuracy.

**Hypotheses to test, not established causes:** dropout/regularization may reduce the observed selection overfit; less class weighting may improve accuracy while reducing Minor recall; binary/PRR objectives may help or interfere with the shared trunk; richer chemistry features may improve the Major/Moderate boundary. The saved artifacts do not identify which will produce the largest gain.

## Prioritized experiment plan

Costs are approximate multiples of one complete five-fold nested run; the actual wall time depends on the GPU and storage. Keep each run in a new, uniquely named directory and preserve this baseline.

| Rank | Hypothesis and exact change | Expected benefit and risk | Cost | Evaluation and keep/reject rule |
|---:|---|---|---:|---|
| 1 | **Baseline reproduction:** rerun the frozen manifest, data hash, split seed, target order, and checkpoint-selection procedure into a new directory. | Confirms artifact reproducibility before comparisons; may expose environment or nondeterminism differences. | ~1× | Require same fold sizes and close pooled/fold metrics; if not, stop and reconcile before changing the model. |
| 2 | **Regularization ablation (recommended next):** explicitly pass model dropout values 0.0, 0.1, and 0.2 through the molecular and pharmacology encoders; use the same nested folds, seed, optimizer, and stopping rules. Keep the pair-head dropout choice fixed or add it as a later isolated factor. | May narrow the train/validation gap; too much dropout may underfit. It directly tests the verified inactive-dropout discrepancy. | ~3× | Compare pooled accuracy, macro-F1, each class recall/F1, fold scores, and inner curves. Retain only if grouped OOF improvement is repeatable without an unacceptable Minor/majority trade-off. |
| 3 | **Severity class-weight sensitivity:** compare class-weight powers 0.0, 0.5, and current 1.0 (computed on each training partition only); do not change sampling simultaneously. | Lower weighting may favor Moderate and accuracy; risk is worse Minor recall/F1. | ~3× | Report accuracy, macro-F1, and all per-class recall together. Reject any apparent accuracy gain that violates the predeclared minority-class guardrail. |
| 4 | **Multitask ablation:** compare current 1/1/1 losses with severity-only, then severity+binary and severity+PRR, keeping data, initialization seed, and selection unchanged. | Tests whether auxiliary objectives help the shared representation or compete with severity. Severity-only can lose useful regularization/signal. | ~3–4× | Compare nested OOF severity metrics and fold consistency; retain auxiliary tasks only when they improve the agreed severity objective without hiding per-class regressions. |
| 5 | **Optimizer/schedule:** with the best prior setting fixed, compare `1e-3` against `5e-4` (then `3e-4` only if indicated); keep the 50-epoch cap and early stopping, and separately test patience 8 versus 5. | A gentler schedule or more post-drop epochs may improve validation; longer patience may simply extend overfitting. | ~2–3× | Use only inner folds for LR/epoch selection; record LR curves and train/validation severity loss. Reject if gains do not transfer to outer folds. |
| 6 | **Training-only chemistry features:** add radius-2 Morgan fingerprints and a small, prespecified RDKit descriptor set derived solely from provided SMILES, as an ablation against the graph-only molecular branch. Check challenge rules first. | Complementary structure signal may help; risks are more capacity, feature scaling, and extra tuning. | ~2–3× | Fit any learned transforms inside each training fold. Compare nested OOF metrics and report complexity/runtime. No external data. |
| 7 | **Capacity ablation:** after regularization is fixed, compare the current 128-unit pair projection hidden layer with 192 units (hold GNN and output width fixed). | More capacity may capture nonlinear pair interactions; selection histories warn it may worsen overfitting. | ~1× per setting | Use the same nested splits and stopping rule; retain only if accuracy/macro-F1 gains transfer to outer folds without class-recall collapse. |
| 8 | **Sampling comparison:** compare the current sampler with a class-balanced sampler applied only to training rows; do not combine with class weighting in the first comparison. | May expose the model to more Minor examples; risks memorizing a small class and repeated pairs. | ~1× per setting | Validate only on untouched outer pairs; report Minor recall/F1, accuracy, and fold variance. Keep only if gains are not offset by reduced accuracy or instability. |
| 9 | **Decision/calibration analysis:** evaluate per-class logit offsets or decision rules selected only within inner validation; separately assess probability calibration. | A class-specific offset may change accuracy and recall; risks overfitting a fixed validation set. A single temperature calibration does not change argmax accuracy. | <0.2× after saved logits | Never select offsets on outer folds. Report confusion matrix and all class metrics; keep only if nested outer results improve the declared objective. |

## Proposed evaluation protocol and acceptance criteria

1. Freeze the current run, dataset hash, target mapping, and code revision. Use new run directories; never overwrite the baseline or final checkpoint.
2. Preserve the target-blind unordered-pair grouping rule and five outer folds. For future datasets, use a deterministic, stereo-aware canonical structure key for each drug before forming an unordered pair. Do not stratify or assign by target after inspecting labels unless that protocol is explicitly preregistered and nested.
3. In every outer fold, fit TF-IDF/SVD, CYP vocabulary, class weights, sampling decisions, calibration, and all other learned transforms using outer-training rows only. Select epochs, LR, and experiment settings inside nested pair-grouped training splits. Outer-fold labels are scoring-only.
4. If the outer OOF scores are used to choose among multiple experiment families, those same scores are no longer an unbiased final estimate of the chosen family. Either choose experiment families inside the nested inner loop or reserve a new, locked grouped holdout for one final confirmation. Do not tune against official test labels.
5. Report pooled and per-fold accuracy, macro-F1, confusion matrix, per-class precision/recall/F1/support, and grouped-bootstrap intervals. Bootstrap unordered pair groups, not individual repeated rows. Show calibration metrics separately. Preserve the binary F1 and PRR RMSE as auxiliary-task monitoring only.
6. To claim the 90% target, require at least 90.00% pooled accuracy on the locked nested/confirmation estimate, with accuracy and macro-F1 reported together. For a candidate intended to replace the baseline, also require macro-F1 at least the current 0.7078 and Minor recall at least the current 0.5476 unless a deliberate trade-off is approved and clearly reported. Check fold stability and paired group-bootstrap uncertainty; do not treat one favorable fold as success. If 90% is not achieved, report the best verified result without implying it is attainable.

## Limitations and unresolved questions

- This audit establishes the saved OOF result, not expected performance on the official hidden test set or on entirely unseen drugs.
- One seed and one hash assignment do not quantify seed/split uncertainty. Confidence was summarized, but no ECE/Brier/reliability analysis or per-class calibration was saved in the summary artifact.
- Twenty-nine repeated unordered pairs have severity-label conflicts; six rows across three groups have identical raw model-visible text and same predictions with conflicting labels. Their source annotation history is not present, so the source of disagreement cannot be resolved here.
- The manifest stores `git_commit` as the literal `HEAD` rather than an immutable SHA. It does include the dataset SHA-256, runtime versions, configuration, and fold artifacts; record an actual commit hash in future run manifests.
- A 90% score is not established as achievable. The most informative next action is the controlled dropout ablation, followed by the class-weight and multitask ablations, using the nested grouped protocol above.

## Three key findings and recommendation

1. **Evaluation integrity checks pass:** OOF rows/labels align, the saved fold assignments reproduce, preprocessing is fit on training partitions, and no unordered-pair leakage was found (including an independent RDKit-canonical pair check).
2. **The accuracy gap is concentrated in severity boundaries:** 2,198 errors are Major↔Moderate, while Minor recall is 54.76% on only 630 examples. Reaching 90% requires 1,297 additional correct rows; class trade-offs matter.
3. **Regularization is an actionable discrepancy:** the run declares dropout 0.1 but the encoders actually receive 0.0, and inner histories show validation deterioration after selection.

**Best next experiment:** reproduce the baseline in a fresh run directory, then run the nested five-fold dropout ablation (0.0/0.1/0.2) with every other setting held constant. This directly tests the verified mismatch and the observed generalization gap at lower scientific risk than changing the architecture or adding new features.

## Audit sources inspected

- `artifacts/runs/multitask_5fold_longer_50ep_20261014/oof_metrics.json`
- `artifacts/runs/multitask_5fold_longer_50ep_20261014/oof_predictions.npz`
- `artifacts/runs/multitask_5fold_longer_50ep_20261014/run_manifest.json`
- All five `fold_i/{configuration.json,training_history.json,validation_metrics.json}` files
- `artifacts/checkpoints/multitask_final_20261014/{configuration.json,model.pt}`
- `scripts/train_multitask_5fold_longer_50ep.py`
- `src/ddi_platform/{baseline/splitting.py,training/multitask.py,training/multitask_data.py,training/pharmacology_data.py,molecular/multimodal.py,molecular/pair_encoder.py,molecular/gnn.py}`

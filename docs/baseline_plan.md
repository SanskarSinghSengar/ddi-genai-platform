# Phase 2 baseline design: classical, pandas-free

This is an implementation plan only. No packages were installed, no CSVs or processed datasets were created, and no model was trained.

## 1. Objective

Establish a small, reproducible classical baseline for the three supervised tasks in the Deep-Pharma training file:

- predict observed DDI severity;
- predict the discovered binary side-effect labels;
- predict positive PRR values using the competition's positive-value mask.

The baseline will use only information available in the supplied row inputs. It will provide a reference point before molecular fingerprints, descriptors, neural models, or external evidence are added. This design is not a clinical prediction claim.

## 2. Inputs without RDKit

Discover input and target columns from the actual CSV headers using the audit schema and the `Target_Binary_` / `Target_PRR_` prefixes. Do not maintain a manually copied list of event names. Exclude `Pair_ID`, `Severity`, all target columns, and any other identifiers from model features.

The first RDKit-free feature set can use:

1. **SMILES character n-grams:** Fit a scikit-learn `TfidfVectorizer` with a character analyzer on training-partition SMILES strings. Character n-grams provide a lightweight representation of the supplied structures without parsing or chemically canonicalizing them.
2. **Pharmacology text:** Vectorize the supplied mechanism, pharmacodynamics, metabolism, half-life, absorption, toxicity, protein-binding, elimination-route, indication, warning, and CYP450 fields. Use word n-grams (with an optional character n-gram channel for robustness). Keep field boundaries or field-specific missingness indicators so values from different fields are not silently conflated.
3. **Order-invariant pair fusion:** Build drug-side feature matrices using the same fitted transforms for A and B, then combine them symmetrically as `A + B`, `abs(A - B)`, and elementwise `A * B`. Preserve sparse matrices during fusion and modeling. This makes the feature representation invariant to swapping A and B.

Fit each vocabulary/transform using only rows in the training partition. Transform validation data with those fitted objects. A later ablation can compare SMILES-only and pharmacology-only feature channels; no RDKit-derived fingerprints or descriptors are in this first dependency-light plan.

## 3. Targets and baseline estimators

Derive the targets from the training header and verify the discovered schema against the audit:

- **Severity:** The observed labels are `Major`, `Minor`, and `Moderate`; training contains no `Contraindication` examples. Fit a multiclass `LogisticRegression` baseline, with the class mapping learned from the training partition.
- **Side effects:** The 50 discovered `Target_Binary_*` columns form a multi-label 0/1 matrix. Fit an `OneVsRestClassifier(LogisticRegression(...))`, or equivalent one-model-per-label implementation. Detect a label with only one class in a training fold and use a documented constant-probability fallback rather than failing or inventing examples.
- **PRR:** The 50 discovered `Target_PRR_*` columns are regression targets. For each label, fit a sparse-compatible `Ridge` regressor only on training rows with `y > 0`. Carry an explicit per-label mask. If a label has no positive training values in a fold, record that support is zero and use a defined zero prediction fallback; do not fit on absent values. Keep predictions non-negative by applying a documented zero floor at output.

Pair_IDs are retained for audit, split manifests, and prediction alignment only. They are never model features.

## 4. Leakage-safe validation

Follow [the approved validation strategy](validation_strategy.md):

- Use only `data/raw/train.csv` for internal model fitting and validation. The official test file remains untouched until the separately authorized final competition evaluation; do not use its labels, targets, or scores for preprocessing, thresholds, or model selection.
- Define the pair key from the exact raw `SMILES_A` and `SMILES_B` strings, sorted lexicographically. Every repeated unordered pair, including reversed orientations and all conflicting-target rows, must be assigned to exactly one fold.
- Use the deterministic five-fold hash assignment specified in the strategy document (seed 42, `ddi-pair-fold-v1` SHA-256 rule). For the first fixed development run, train on folds 1–4 and evaluate on fold 0. The strategy's dry-run row/group counts are design checks, not persisted split data.
- Fit text/SMILES vectorizers and every other learned transform on folds 1–4 only. Never fit vocabulary or scaling on fold 0.
- Check pair-key disjointness, feature/target dimensions, and Pair_ID alignment before fitting. Do not use a random row split.
- Use the prescribed deterministic cold-drug holdout only as a secondary robustness analysis, not as the primary competition-like result.

For side-effect thresholds, report the fixed 0.5 threshold as the untuned reference. If per-label thresholds are tuned on fold 0, mark those metrics as development/threshold-tuned results because the same fold selected the thresholds. For an unbiased threshold-tuned estimate, derive thresholds from training-only grouped out-of-fold predictions or rotate the five folds and report the procedure. Never select thresholds using the official test set.

## 5. Metrics

Report task metrics separately, with support and the split definition alongside each result:

- **Severity:** Macro-F1 across the observed training classes, with per-class precision/recall/F1 and support. Use an explicit `zero_division=0` convention. Contraindication has zero training support and cannot be evaluated; do not synthesize it or imply measured performance for it. If the competition scorer fixes a four-class universe, document its absent-class convention separately.
- **Side effects:** Micro-F1 across the discovered binary labels as the primary metric, plus per-label support and F1 as diagnostics. State the threshold rule (0.5 reference or a validation-tuned rule) with every score. Do not use ordinary accuracy as the headline metric.
- **PRR:** Mask entries where ground truth is not positive (`y_true > 0`) and compute RMSE only across the positive ground-truth entries. Also report masked MAE and positive-entry count. Report the inverse-RMSE score (`1 / RMSE`) when this is the competition's specified component; confirm the exact official formula before describing it as the official score. If no positive validation entries exist, report the metric as undefined rather than dividing by zero.

Keep the row-weighted metric as the competition-aligned headline. Also report a pair-balanced diagnostic, weighting each row by the inverse count of rows for its unordered pair, so repeated groups do not silently dominate the diagnostic.

## 6. Missing values

The six pharmacology fields with observed missingness are `Indication_A`, `Warning_A`, `CYP450_Enzymes_A`, `Indication_B`, `Warning_B`, and `CYP450_Enzymes_B`. The other pharmacology fields are also treated as strings and must be parsed according to the audit's missing-value rules.

The loader should convert empty/whitespace-only input cells to an explicit missing state (`None` internally), not to invented text. For vectorization, represent missing text as empty input and add a per-field missingness indicator. Fit vocabulary and any feature selection on training rows only. Do not infer missing values from validation/test rows or external data.

Missing target fields are different from missing text: validate target cells explicitly. A missing binary or severity target is a schema/data error unless an approved target-mask rule says otherwise. For PRR, use the approved positive-value mask and retain the original values; do not replace absent targets with a fabricated positive value.

## 7. Duplicate pairs and conflicts

Follow the approved Phase 1.6 policy; do not clean or rewrite the raw CSVs:

- **Exact duplicate rows:** Audit found none. If encountered in a later derived training view, deduplicate only exact feature-and-target copies with source Pair_ID lineage recorded. Never deduplicate or alter official test rows.
- **Repeated pairs with identical targets:** Retain all source rows and Pair_IDs. Keep the complete unordered pair group in one fold. Do not let repetition silently create additional weight in pair-balanced diagnostics.
- **Conflicting PRR targets:** Retain the row-level supplied values and apply the positive mask per target. Do not average, overwrite, or infer consensus.
- **Conflicting binary targets:** Retain each row's supplied 0/1 values. Do not OR, majority-vote, or relabel.
- **Conflicting severity:** Retain each supplied row label. Do not majority-vote or synthesize a label.

The split prevents a repeated pair and its conflicting rows from crossing train and validation, but it does not resolve ambiguity in the labels. Report the known conflict counts from `docs/data_quality.md` with baseline metadata.

## 8. Reproducibility requirements

Each baseline run should record:

- fixed seed `42`, Python version, NumPy, SciPy, and scikit-learn versions;
- git commit hash when available, timestamp, command/configuration, estimator parameters, and feature-pipeline version;
- exact raw input file paths and SHA-256 hashes, row counts, discovered schema, target-column order, and observed severity mapping;
- pair-fold algorithm identifier, seed, and exact Pair_ID-to-fold membership (as a manifest when implementation is authorized);
- train/validation Pair_ID counts, unordered-pair disjointness check, class/label supports, and PRR positive-mask counts;
- fitted vectorizer parameters/vocabulary or serialized fitted pipeline, estimator parameters, missingness handling, threshold rule, and metric conventions.

Keep the split assignment and model inputs deterministic and independent of CSV row order. Record results in `artifacts/experiments/` when implementation is approved; this planning phase creates no run artifacts.

## 9. Minimum implementation dependencies

The pandas-free classical baseline needs:

| Dependency | Use |
|---|---|
| Python standard library | `csv`/`pathlib` for CSV reading, `hashlib` for the approved fold assignment and file hashes, `json` for metadata, plus `platform`, `importlib.metadata`, and `datetime` for run metadata. |
| NumPy | Typed target arrays, numeric validation, and masked metric calculations where needed. |
| SciPy | Sparse matrix operations for order-invariant fusion of high-dimensional text/SMILES features. |
| scikit-learn | `TfidfVectorizer`, sparse-compatible classifiers/regressors, and F1/RMSE utilities. |

SciPy is also part of scikit-learn's numerical stack; list it directly if implementation imports `scipy.sparse`. The reported environment already has NumPy/scikit-learn/SciPy available. No installation is requested here.

Pandas is not required and must not be imported. PyTorch, RDKit, plotting packages, LightGBM/XGBoost, and experiment-tracking services are not required for this first classical baseline. `joblib` is available through scikit-learn for later pipeline persistence, but no extra dependency is needed for CSV ingestion.

### Safe standard-library CSV loading outline

Use `csv.DictReader` with the file opened as `encoding="utf-8-sig"` and `newline=""`. Validate that the header exists, contains no duplicate column names, and matches the discovered schema; validate each row has the expected number of fields. Catch and report `csv.Error` with the file and row context. Preserve identifiers and feature strings as strings. Normalize empty input cells according to the explicit missing-value policy, then convert only discovered target columns into NumPy arrays with validated binary/numeric values. Reject non-finite numeric target values and malformed target cells with Pair_ID/column context instead of silently coercing or dropping rows. Load only the feature allowlist and known targets; never accidentally treat targets or Pair_ID as features. This approach handles quoted commas and embedded newlines correctly and does not depend on pandas.

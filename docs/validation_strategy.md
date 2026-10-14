# Phase 1.6 — Validation and data-splitting strategy

This is a design proposal only. No fold assignments, processed data, or models were created. The raw CSVs remain unchanged.

## Observed facts

- `SMILES_A` and `SMILES_B` are the only drug-level identifiers. `Pair_ID` identifies a row, not a drug. Both SMILES fields are populated in every train and test row.
- Training contains 15,284 rows, 14,784 unique unordered raw-SMILES pairs, 489 repeated-pair groups, and 500 extra pair rows. There are no exact duplicate full rows.
- There are 12 exact unordered train/test pair overlaps, all occurring in reversed orientation. Full Pair_IDs and SMILES identifiers are recorded in `artifacts/data_audit/validation_strategy.json`.
- The raw training pair graph is one connected component containing 958 unique SMILES. A strict connected-component split cannot partition this graph into nonempty train and validation sets.
- Severity counts are Major 4,086, Minor 630, Moderate 10,568, and Contraindication 0.
- Repeated pairs include 29 severity-conflicting groups and 294 groups with a conflicting 100-target vector.
- Train and test have the same input column set but different column order. Features must be aligned by column name.

## Pair identity

Use `canonical_pair = tuple(sorted((SMILES_A.strip(), SMILES_B.strip())))`. `SMILES_A` and `SMILES_B` are the only available drug identifiers; no drug names or independent compound IDs are present. This key reliably groups identical raw SMILES pairs and their reversals. It is not chemical canonicalization, so alternate SMILES encodings of the same molecule may not match.

## Validation strategies compared

| Strategy | Leakage risk | Realism and difficulty | Competition suitability | What it measures |
|---|---|---|---|---|
| A. Ordinary random row split | High: repeated and reversed occurrences of one pair can cross partitions. | Optimistically easy. | Not suitable as the primary estimate. | Interpolation that may benefit from seeing the same pair during training. |
| B. Group by unordered pair key | Low for exact pair leakage; component drugs may occur in both partitions. | Moderate; pairs are unseen while drugs may be familiar. | Best match for competition-like new-pair performance. | Generalization to unseen unordered pairs. |
| C. Cold-drug identity holdout | Held-out drug identities never occur in training; unheld partners may occur in both. | High difficulty. | Secondary robustness analysis. | Generalization to pairs involving at least one unseen drug. |
| D. Scaffold-aware cold holdout | Lowest analogue leakage when entire scaffolds are held out. | Highest difficulty. | Research extension, not the primary competition estimate. | Generalization to unseen chemical scaffolds. |

Scaffold-aware evaluation is a useful future stress test. It requires a fixed RDKit version and an explicit rule for acyclic molecules. The observed single connected component makes a strict raw-drug graph component split infeasible.

## Proposed decisions

### Primary: deterministic five-fold pair-grouped validation

Use only `train.csv`. Assign every occurrence of a pair, including reversed orientations and conflicting-label rows, to the same fold. The assignment is target-blind and uses only the raw pair key:

```text
seed = 42
d1, d2 = sorted((SMILES_A.strip(), SMILES_B.strip()))
payload = UTF8(JSON([42, d1, d2], ensure_ascii=False, compact separators))
fold = int.from_bytes(SHA256(b"ddi-pair-fold-v1\0" + payload)[:8], "big") % 5
```

Use fold 0 for fixed development validation and folds 1–4 for training. Rotate each fold for later five-fold reporting. This stable standard-library hash rule needs no installed splitter package. Its dry-run counts are shown below; no fold file was written.

| Fold | Pair groups | Rows | Major | Minor | Moderate |
|---:|---:|---:|---:|---:|---:|
| 0 | 2,955 | 3,062 | 811 | 142 | 2,109 |
| 1 | 2,905 | 2,994 | 810 | 121 | 2,063 |
| 2 | 2,963 | 3,061 | 808 | 132 | 2,121 |
| 3 | 3,003 | 3,109 | 843 | 109 | 2,157 |
| 4 | 2,958 | 3,058 | 814 | 126 | 2,118 |

Fold 0 is 3,062 of 15,284 rows (20.03%). When implemented, save the exact Pair_ID-to-fold manifest, algorithm version, seed, and raw input hashes. Verify that every unordered pair occurs in exactly one fold. Keep official test data out of training, validation, model selection, calibration, and threshold selection.

### Secondary: deterministic cold-drug identity holdout

Rank the 958 distinct training SMILES by `(SHA256(UTF8("ddi-drug-holdout-v1\0" + smiles)), smiles)` and hold out the first `ceil(0.10 × N)` identities: 96 drugs. Assign a row to validation if either drug is held out; train only on rows where both drugs are unheld. In the current data this yields 12,240 training rows and 3,044 validation rows (19.92%). No held-out SMILES appears in training. This estimates performance on pairs involving a novel drug and is deliberately more stringent than the competition-like primary split.

## Duplicate and conflict policy proposal

| Case | Observed | Proposed treatment |
|---|---|---|
| Exact full-row duplicates | 0 in train. | Preserve raw data. If found later, record lineage and deduplicate only verified exact feature-and-target copies in a derived training view. Never deduplicate official test rows. |
| Repeated pair with identical severity and all 100 targets | 183 repeated groups have no label conflicts. Twelve further groups have identical 100-target vectors but conflicting severity. | Retain distinct rows and Pair_IDs. Keep each pair group in one fold. Report competition row-weighted metrics and a pair-balanced diagnostic. |
| Conflicting PRR targets | 31 groups conflict only in PRR within the 100-target vector; 263 conflict in both PRR and binary targets. | Preserve row-level values and the specified positive-target mask. Do not average, choose, or otherwise resolve target values. Keep the pair group intact and report disagreement. |
| Conflicting binary targets | No binary-only groups; binary conflicts co-occur with PRR conflicts. | Preserve each row-level 0/1 value. Do not OR labels, vote, or relabel. Keep the pair group intact. |
| Conflicting severity | 29 repeated groups. Twelve are severity-only; 17 also have target-vector conflicts. | Preserve each supplied row label. Do not majority-vote or create a synthetic label. Keep the pair group intact and report the disagreement. |

For pair-balanced diagnostic metrics, weight each row by `1 / number_of_rows_for_its_pair` when aggregating losses or confusion counts. Keep the official row-weighted score primary so it remains aligned with the competition’s row-level evaluation.

## Missing pharmacology text

Represent empty cells as an explicit missing state and retain a per-field mask. For text encoders, use empty text plus a mask or a documented learned missing embedding. Do not replace missing content with prose such as “no interaction.” Fit normalization on training rows only; do not impute from validation, test, or external data.

| Field | Train missing / rows | Train % | Test missing / rows | Test % |
|---|---:|---:|---:|---:|
| `Indication_A` | 2,922 / 15,284 | 19.118032% | 779 / 3,974 | 19.602416% |
| `Warning_A` | 4,758 / 15,284 | 31.130594% | 1,237 / 3,974 | 31.127328% |
| `CYP450_Enzymes_A` | 9,089 / 15,284 | 59.467417% | 2,500 / 3,974 | 62.908908% |
| `Indication_B` | 1,730 / 15,284 | 11.319026% | 421 / 3,974 | 10.593860% |
| `Warning_B` | 1,730 / 15,284 | 11.319026% | 421 / 3,974 | 10.593860% |
| `CYP450_Enzymes_B` | 7,193 / 15,284 | 47.062287% | 1,886 / 3,974 | 47.458480% |

## Missing Contraindication class

- There are zero Contraindication examples in training; no split can validate that class. Do not synthesize examples.
- Train the severity head from the three observed labels. Report observed-label three-class macro F1. If official scoring fixes a four-class universe, disclose zero support and the scorer’s absent-class convention separately.
- The model can emit only trained classes. Keep the required submission `Severity` field, but do not fabricate Contraindication predictions. Clarify official scoring requirements before submission if needed.

## Train/test overlap

Keep all 12 overlapping pairs in the official test file. Their presence means official evaluation is not fully pair-novel and could benefit methods that memorize known pair identities. Do not remove or relabel these rows, and do not inspect hidden targets. Pair-disjoint internal validation is intentionally stricter. Pair_IDs and drug identifiers for all 12 overlaps are in `artifacts/data_audit/validation_strategy.json`.

## Reproducibility and limits

- Exact raw SMILES keys may miss alternate encodings of the same molecule.
- Pair grouping prevents exact pair leakage but does not prevent scaffold or individual-drug overlap.
- Conflicting labels remain unresolved; grouping prevents them from crossing folds but does not remove ambiguity.
- A strict connected-component partition is infeasible because the raw pair graph is connected.
- No split assignments were created in this phase.

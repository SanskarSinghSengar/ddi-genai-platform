# DDI Project Recovery and Scientific Integrity Audit

Date: 2026-10-26  
Commit: 1088c88325b48d70ecb18bc86eb2b445453b9fc3 (Adding more baselines)  
Initial Git state: master...origin/master; no tracked/untracked changes; git diff --exit-code passed.  
Scope: read-only diagnostics and analysis. No installation, training, code changes, API execution, frontend build, or security/environment changes.

## Summary and status

The repository and historical artifacts are present. The saved fingerprint MLP predictions reproduce all requested scores, including the previously unrecomputed ranking metrics, against the exact dataset SHA. These scores establish performance on the saved seed-42 raw-pair folds only. They do not establish label correctness, text-leakage absence, unseen-drug performance, external validity, or clinical utility.

The dataset contains 306 repeated exact unordered raw-SMILES groups with target disagreements. This is a verified CSV property, but the cause is unknown. The table lacks event/source-version identifiers needed to distinguish legitimate observation variation from source/extraction problems. Pharmacology fields vary and show possible cross-field drug-name mismatches. This warrants provenance review but does not by itself prove model leakage.

| Component | Status |
|---|---|
| Git at audit start | Verified clean at commit above. |
| Backend/API source | Present; runtime unverified. Import path depends on PyTorch and RDKit. |
| Frontend source | Present; build/runtime not tested. |
| Production checkpoint/config/adapter | Present; deserialization and inference blocked/unverified. |
| Historical OOF and manifests | Present. Existing files preserved. |
| Fingerprint MLP score arithmetic | Independently verified from saved OOF and CSV. |
| MLP sample alignment | Partially verified: row_index equals CSV row order and folds/source/config agree; NPZ has no Pair_ID or target-name array. |
| Other four comparison entries | Saved reports/predictions exist; their scores were not independently recomputed in this audit. |
| Raw-SMILES pair grouping | Verified. No exact unordered pair group crosses MLP folds. |
| Chemical identity/structure validation | Blocked: no usable RDKit runtime. |
| Production behavior/unseen-drug generalization | Unknown; not executed/evaluated. |

Key files inspected: AGENTS.md; docs/CODEX_DDI_MASTER_SPEC.md; data/raw/train.csv; research_baselines/final_comparison/runs/additional_baselines_20261024_05/{run_manifest.json,config_snapshot.json,fingerprint_mlp_oof.npz}; research_baselines/final_comparison/scripts/{train_additional_baselines.py,audit_existing.py}; research_baselines/final_comparison/docs/{baseline_methodology.md,model_comparison_report.md,model_comparison_audit.md}; research_baselines/final_comparison/runs/comparison_extension_20261024_03/comparison_metrics.json; src/ddi_platform/{api.py,application/predictor.py,molecular/graph.py,training/pharmacology_data.py,pharmacology/text_encoder.py}; frontend/package.json; artifacts/checkpoints/multitask_final_20261014/; artifacts/runs/multitask_5fold_longer_50ep_repro_20261020_01/. Repository inventories and rg searches were also used; not every enumerated artifact was opened.

## Fingerprint MLP verification

Dataset SHA-256: b9190f70b824036586f2ba5976931ec6eebdd262d1e06c9c8d079ca8f436acf2, matching run provenance. OOF SHA-256: c811d39d53055bc1bc80b21de489d2b961dae966bb8ca4bf80ab67007c82ae30. OOF arrays have 15,284 rows; 3 severity, 50 binary and 50 PRR outputs; predictions are finite and probabilities valid. Index matches CSV order. Fold sizes: 3,062 / 2,994 / 3,061 / 3,109 / 3,058. Severity order: Major, Minor, Moderate; counts 4,086 / 630 / 10,568. Target order matches CSV and saved metadata. Binary threshold is 0.5. PRR uses finite positive ground-truth cells only (164,684 cells); zero/missing cells are excluded.

| Metric | Recomputed | Historical |
|---|---:|---:|
| Severity accuracy | 0.84892698 | 0.8489 |
| Severity macro-F1 | 0.75538523 | 0.7554 |
| Side-effect micro-F1 | 0.74439213 | 0.7444 |
| Side-effect macro-F1 | 0.74257285 | 0.7426 |
| Side-effect micro-AUROC | 0.94439734 | 0.9444 |
| Side-effect micro-AUPRC / average precision | 0.83557185 | 0.8356 |
| Positive-mask PRR RMSE | 4.41408022 | 4.4141 |
| Positive-mask PRR MAE | 2.07568018 | 2.0757 |

Recomputed in lamp_project with pandas/NumPy/scikit-learn using read-only CSV/NPZ loading. Metric arithmetic, row ordering, output shapes and masks were checked. The saved NPZ does not contain Pair_IDs or target names, so alignment is corroborated by source/config/hash/fold provenance rather than direct embedded IDs.

## Pair conflicts

Exact trimmed raw-SMILES unordered grouping (not chemical standardization):
- 15,284 rows; 14,784 groups.
- 489 repeated groups (500 excess rows); 32 include both A/B orientations.
- 306 groups have at least one target conflict.
- Severity: 29 groups; binary: 263; PRR: 294.
- All 263 binary-conflict groups also conflict in PRR.
- Severity overlaps binary in 16 groups, PRR in 17 groups.
- Conflicting target cells are numeric disagreements; no missing-versus-present conflict was found. Zero is retained as numeric zero.
- Every one of the 50 binary and 50 PRR targets has conflicts. Per-target counts and all group-level details are in the accompanying CSVs.

Example: Train_000508 and Train_001733 have identical raw SMILES in the same orientation and both severity Major, but Drug_interaction binary differs 0/1 and PRR differs 0/10. Mechanism text names dexlansoprazole in one row and lansoprazole in the other; Indication_A begins with atazanavir in both, and Indication_B is missing in one. Verified differences do not identify the cause.

Classification: same raw pair with different stored targets is a verified record inconsistency, not proof any label is false. Separate report observations/time windows could be legitimate; source/extraction/text mapping issues are also plausible. Pair_ID is only a row ID; event/report IDs, extraction times, source versions and adjudication metadata are absent. Cause and resolution remain unknown. No rows were changed or removed. Raw-string grouping cannot detect alternate SMILES spellings; stereochemistry, salt/tautomer normalization and similarity remain blocked.

## Pharmacology text

Inference feature construction uses Indication, Warning and CYP450_Enzymes for both drugs with missingness handling; it does not use Mechanism or Toxicity in the current adapter. The code does not establish prediction-time availability or correct source-to-drug mapping.

Blank/missing rows: Indication_A 2,922; Warning_A 4,758; CYP450_Enzymes_A 9,089; Indication_B 1,730; Warning_B 1,730; CYP450_Enzymes_B 7,193.

Assessment: uncertain provenance, plausibly drug-level content mixed with target-adjacent content. Safety warnings may be legitimate features but may mention outcomes close to targets. A correlation in a repeated pair does not establish leakage; separate reports or extraction/version differences could explain it. Proposed, not run: review source/time/drug mapping, then compare fingerprints only, fingerprints plus current text, each field removed individually, and a provenance-reviewed configuration under equal folds/budgets. Do not remove safety language by assumption; test by ablation.

## Runtime restriction and recovery

ddi_ai: Python 3.11.16 at C:\tools\miniconda3\envs\ddi_ai\python.exe. Previously recorded versions: NumPy 2.4.6, pandas 3.0.6, RDKit 2026.03.6, scikit-learn 1.9.1, SciPy 1.17.1, PyTorch 2.11.0+cu130. NumPy/SciPy core imports succeeded. pandas failed at pandas._libs.tslibs.offsets; RDKit at rdkit.rdBase; sklearn/torch import chains failed at the Windows _socket extension. Errors say an Application Control policy blocked the file. Code Integrity events 3077/3033 recorded enterprise signing-level blocks involving pandas offsets, rdBase, _socket and _lzma. No policy was changed.

lamp_project: Python 3.10.19; pandas 2.3.3, NumPy 2.2.6, scikit-learn 1.7.2 and SciPy 1.15.2 imported for read-only analysis; RDKit/PyTorch not available or verified. No packages/environment changes.

This affects the research stack and blocks source-inspected production inference imports. API startup was not tested, so app functionality is not claimed. Request authorized IT/security support for an approved compatible environment or signed/allow-listed builds of required Python/CUDA, PyTorch, RDKit, pandas, scikit-learn and native dependencies. Verify versions/imports first. Do not copy binaries, disable enforcement or move environments to evade policy.

## Decision and next steps

Safe to preserve/use: source/artifacts as files; MLP scores for this dataset/split with alignment caveat; historical five-model comparison as saved output (only MLP recomputed here); raw-pair fold isolation for exact raw pair/reversals.

Needs investigation: conflicting targets and provenance; pharmacology mapping/availability; repeated-row weighting; other model metrics before new comparative claims; unseen-drug generalization; chemical identity duplicates; production load/inference.

Blocked pending authorized runtime: production checkpoint load/API inference, RDKit parsing/canonicalization, training/GPU tests and model ablations.

Smallest next action: request an approved compatible runtime from IT/security and request the dataset owner’s event/source IDs, extraction versions/times, label rules and text-to-drug mapping for the 306 groups. Do not resolve labels yet. After both, do provenance review and plan controlled text ablation and unseen-drug evaluation.

Go/no-go: no-go for new model implementation/training or production-use claims now; go for preserving the fingerprint MLP as the strongest verified same-protocol benchmark and targeted runtime/provenance recovery. Evidence does not show the whole project is broken; it does establish material data conflicts and an unusable current inference environment.

Commands: git status --short --branch; git rev-parse HEAD; git diff --exit-code; Test-Path/Get-ChildItem; Get-FileHash -Algorithm SHA256; rg -n; conda run -n lamp_project python -c ... . No tests, frontend build, API start, checkpoint load or training was run. Destination was absent before creation. Post-write check: tracked diff empty; only the new recovery-audit files are untracked.

### Exact import errors captured

Executed in ddi_ai with PYTHONDONTWRITEBYTECODE=1 using conda run -n ddi_ai python -c "import pandas|rdkit|sklearn|torch":

- pandas: ImportError: DLL load failed while importing offsets: An Application Control policy has blocked this file. Trace enters pandas._libs.tslibs.conversion then ts libs initialization.
- rdkit: ImportError: DLL load failed while importing rdBase: An Application Control policy has blocked this file.
- sklearn: import chain reaches importlib.metadata -> email.message -> email.utils -> socket -> _socket; ImportError: DLL load failed while importing _socket: An Application Control policy has blocked this file.
- torch: import chain reaches torch._strobelight.compile_time_profiler -> socket.gethostname -> _socket; same blocked _socket ImportError.
- NumPy and SciPy core imports had succeeded in the previous diagnostic. The blocked modules are compiled extensions; the failure is not limited to pandas/RDKit.

The custom graph and predictor source can be inspected without importing dependencies. Execution cannot be verified: graph.py imports torch and RDKit Chem, and predictor.py imports torch/model/preprocessing/graph components. No graph encoder was instantiated.
Package locations in ddi_ai resolve under C:\tools\miniconda3\envs\ddi_ai\Lib\site-packages. lamp_project is C:\tools\miniconda3\envs\lamp_project\python.exe with packages under its Lib\site-packages. The graph encoder source is readable without import; execution is blocked by its torch and RDKit imports.

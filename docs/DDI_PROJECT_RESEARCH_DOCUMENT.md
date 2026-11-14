# Multimodal Drug Interaction Intelligence Platform

## Project research and technical report

**Project:** DDI GenAI Platform  
**Document version:** 1.0  
**Prepared:** October 2026  
**Scope:** System architecture, dataset and audit, baseline evaluation, and research contribution

## Abstract

This project develops a reproducible research platform for drug–drug interaction (DDI) analysis using molecular structures and pharmacology features. The supervised task jointly predicts one of three severity labels observed in the training data, 50 adverse-event labels, and 50 proportional reporting ratio (PRR) targets. The repository combines molecular graph and pharmacology encoders, symmetric drug-pair modeling, experiment artifacts, a FastAPI service, a React interface, local evidence retrieval, and an optional evidence-grounded explanation layer. The platform enforces a key design boundary: the trained model produces predictions; retrieval supplies documentary evidence; and a language model may explain the result without changing the prediction.

On the common seed-42 grouped five-fold out-of-fold (OOF) benchmark, a fingerprint multilayer perceptron (MLP) achieved the strongest reported aggregate scores: 84.89% severity accuracy, 0.7554 severity macro-F1, 0.7444 adverse-event micro-F1, and positive-mask PRR RMSE of 4.4141. The archived multimodal molecular GNN and pharmacology-text model achieved 82.18% severity accuracy and 0.7098 macro-F1. These are internal results on a single dataset, not estimates of clinical utility or performance on unseen drugs. Data audits found 306 repeated unordered drug-pair groups with at least one target disagreement. A recovery audit also found that application-control restrictions blocked imports of key compiled dependencies in the main environment; production model loading and application execution therefore remain unverified in that audit.

The research contribution is best framed as an integrated, auditable workflow for multi-task prediction and evidence-grounded presentation, together with a careful benchmark and explicit data-quality analysis. The project does not claim that its architecture is a new DDI learning paradigm. Its next scientific priorities are to establish data provenance, reproduce the leading benchmark, assess cold-drug and scaffold generalization, validate the pharmacology inputs, and test evidence grounding and runtime behavior in an approved environment.

## 1. Project architecture

### 1.1 System objective and design principle

The platform is a research prototype for organizing computational DDI predictions and relevant evidence. It is not a clinical diagnostic or prescribing tool. The architecture keeps predictive inference distinct from evidence search and generated prose, because retrieved documents and language-model outputs must not silently become model inputs or alter the trained model's result.

### 1.2 End-to-end flow

```text
Drug A + Drug B
       │
       ▼
Drug resolution and structure validation
       │
       ├───────────────┐
       ▼               ▼
Molecular features   Pharmacology features
(SMILES → graph)     (Indication, Warning, CYP450)
       └───────┬───────┘
               ▼
      Drug-level encoders
               ▼
   Symmetric pair representation
               ▼
  Multi-task prediction heads
  ├─ Severity classification
  ├─ 50 adverse-event probabilities
  └─ 50 PRR estimates
               │
               ├──► Score summary and uncalibrated confidence indicator
               │
               └──► Separate evidence retrieval (RAG)
                           │
                           ▼
                Optional grounded explanation
                           │
                           ▼
              UI with results and citations
```

The UI searches a local catalogue of structures. Display names can be attached from a cached PubChem lookup only when the PubChem structure matches the catalogue structure; IDs and valid SMILES are also accepted. This is not general-purpose RxNorm-based drug-name resolution. The backend uses the full-data checkpoint and its matching fitted pharmacology adapter. In the inspected inference code, molecular graphs are constructed from the resolved SMILES; `Indication`, `Warning`, and `CYP450_Enzymes` features are transformed with the saved adapter; and the pair model returns severity probabilities, adverse-event probabilities, and PRR estimates. The API source also contains routes for prediction, drug resolution, retrieval, and explanation. Source presence does not establish successful runtime behavior; see Section 3.4.

### 1.3 Modeling components

Each drug in the live multimodal model is represented using molecular structure and three selected pharmacology inputs. The source implements a bond-aware molecular message-passing encoder with two layers and a 64-dimensional output, a 128-dimensional pharmacology projection, and a shared 128-dimensional per-drug projection. The pair encoder combines sum, absolute difference, and elementwise product into a 64-dimensional pair vector. This makes the pair representation invariant to drug order. Separate heads predict the three task families. PRR output is constrained to nonnegative values during inference. The live model does not use the fingerprint and descriptor features that appear in the separate classical and MLP baselines, and it does not implement the gated multimodal fusion described as a target architecture in the master specification.

The model has three distinct target types:

| Output | Formulation | Interpretation in this dataset |
|---|---|---|
| Severity | Multiclass classification | One of the three observed labels: Major, Moderate, or Minor |
| Adverse events | 50-label binary classification | Event-specific labels; not an interaction-existence classifier |
| PRR | 50-output regression | Positive observed PRR values are used in the benchmark metric; zero and missing cells are masked |

The advanced architecture in the project specification also allows Morgan fingerprints, chemical descriptors, gated modality fusion, molecular explanations, and evidence from authoritative external sources. These are design goals and research extensions unless identified as implemented in a named experiment. The benchmark's leading fingerprint MLP is a separate comparison model; it is not the architecture of the live multimodal checkpoint. The repository configuration sets pharmacology dropout to 0.1, but the inspected multimodal constructor passes `dropout=0.0` to both its molecular and pharmacology encoders, so that configured dropout is not active in this model path.

### 1.4 Evidence and language-model boundary

Evidence retrieval is a separate subsystem. The implementation builds TF-IDF lexical vectors and BM25 lexical scores over pharmacology text from the supplied dataset, combines the two rankings with reciprocal-rank fusion, and restricts candidates to the selected drugs. It stores source, title, section, drug ID, pair identifier where available, and text. This is a local corpus, not an independently curated index of PubMed, DailyMed, or FDA documents, and the vector representation is not a biomedical semantic embedding. Retrieved passages may be supplied to an optional language model with the prediction, confidence, and score summary. The code requests evidence-only factual claims, checks the response schema, and rejects citations outside the retrieved evidence IDs; citation validation does not itself prove that every statement is entailed by its cited passage. When no relevant passages are returned, the API reports insufficient evidence. The prediction remains the output of the trained model.

The platform supports optional OpenAI or Ollama provider configuration as documented in the README; without a provider, model predictions and retrieved excerpts remain available while generated explanation is reported unavailable. The architecture's evidence-grounding requirement should be distinguished from demonstrated evidence quality: corpus coverage and claim-level support need dedicated evaluation before the system can claim reliable biomedical grounding.

### 1.5 Application and reproducibility layers

The repository contains a FastAPI backend, React frontend, centralized device-selection utility, configurations, experiment manifests, checkpoints, and evaluation outputs. The device helper supports `auto`, `cuda`, and `cpu`. The UI presents model scores separately from retrieved evidence and optional generated explanation, shows an uncalibrated maximum-softmax severity score, and can export a JSON report. It does not currently provide SHAP or atom/substructure attribution; the transparency panel describes the score and an uncertainty proxy of one minus the maximum severity score. Run metadata in the training system records seed, configuration, package versions, data identity, and split details. The README documents an available full-data checkpoint and fitted adapter, but the latest recovery audit could not load them in the affected environment. Thus architecture and source availability are documented; production execution was not verified by that audit.

## 2. Dataset description and audit

### 2.1 Dataset structure

The primary supervised data is the local Deep-Pharma multimodal DDI challenge dataset. The data dictionary reports 15,284 labeled training rows across 126 columns, 3,974 test rows, and 3,974 sample-submission rows. `Pair_ID` is a row identifier. `SMILES_A` and `SMILES_B` encode the two molecular structures; the table does not contain separate stable drug identifiers or drug names. The training table contains 958 distinct raw-SMILES strings and 14,784 distinct unordered raw-SMILES pairs.

Input columns include paired pharmacology fields: Mechanism, Pharmacodynamics, Metabolism, Half-Life, Absorption, Toxicity, Protein Binding, Elimination Route, Indication, Warning, and CYP450 enzymes. The current application preprocessing adapter uses Indication, Warning, and CYP450 fields; the presence of additional columns in the dataset does not mean they are model inputs. The label schema is discovered from the target columns rather than from manually maintained event-name lists.

### 2.2 Target distribution and missingness

Three severity labels appear in the training data:

| Severity label | Rows | Share |
|---|---:|---:|
| Moderate | 10,568 | 69.14% |
| Major | 4,086 | 26.73% |
| Minor | 630 | 4.12% |
| Contraindication | 0 | 0.00% |

Contraindication appears in the broader task description but has no training examples. It is not learnable from the supplied labels and must not be synthesized. The benchmark therefore reports metrics for the three observed classes. The 50 binary event labels have a mean prevalence of approximately 21.55% across cells in the benchmark audit. PRR scoring uses 164,684 finite positive observed cells; zero and missing target cells are excluded by the documented mask.

The current pharmacology inputs have substantial missingness. In training, missingness is 19.1% for `Indication_A`, 31.1% for `Warning_A`, 59.5% for `CYP450_Enzymes_A`, and 11.3%, 11.3%, and 47.1% for the corresponding B fields. Missing values are preserved through explicit empty representations and missingness indicators in the documented preprocessing; they must not be replaced with statements that imply a clinical finding.

### 2.3 Pair duplication and target conflicts

The audit groups rows by the unordered pair of trimmed raw SMILES. This groups exact duplicates and reversals, but it is not chemical canonicalization. Among 15,284 rows, 489 pair groups repeat, representing 500 excess rows. Thirty-two groups occur in both A/B orientations. There are no exact duplicate full rows in the documented data audit.

The recovery audit found target conflicts among repeated pairs:

| Conflict category | Repeated pair groups with a conflict |
|---|---:|
| Any target | 306 |
| Severity | 29 |
| Binary adverse-event targets | 263 |
| PRR targets | 294 |

All 263 binary-conflict groups also have PRR conflicts. A pair can have a disagreement in one or more task families. The source files do not provide report/event identifiers, extraction timestamps, source versions, or adjudication metadata sufficient to determine whether these differences represent independent observations or a data-processing error. The audit therefore preserves all rows and labels; it does not average, vote, or relabel them. The disagreements are a material data-quality uncertainty, not evidence that a particular label is false.

### 2.4 Evaluation split and leakage controls

The main benchmark assigns each exact unordered raw-SMILES pair to a deterministic seed-42 fold. All rows for a pair, including reversed orientations and conflicting-label records, remain in the same fold. The five fold sizes are 3,062, 2,994, 3,061, 3,109, and 3,058 rows. This pair-grouped design prevents exact unordered-pair leakage and estimates performance on new pairs drawn from the same compound pool.

It does not hold out all instances of individual drugs or chemical scaffolds. The raw training pair graph forms one connected component, so a strict connected-component split is not feasible. A secondary cold-drug holdout and scaffold-aware analysis are documented as future evaluations; they should be reported separately from the pair-grouped benchmark. The data audit identified 12 exact unordered train/test pair overlaps, each appearing in reversed orientation. They are retained in the official test data; this overlap means official test results may include familiar pairs.

Preprocessing, scaling, and model selection are fit using training partitions. The fingerprint MLP's inner grouped validation subset selects the stopping epoch; the model is then refit on the relevant outer-training rows. The official test rows are not used in the reported OOF training or selection. These controls make the pair-grouped evaluation more credible for pair novelty, while leaving individual-drug, scaffold, source, and time-based generalization open.

## 3. Baseline models and comparative evaluation

### 3.1 Baseline set and common protocol

The project compares five model families using the same training rows, target order, seed-42 five-fold pair assignments, and pooled OOF evaluation:

1. **Fingerprint MLP:** symmetric Morgan/MACCS/physicochemical pair features with a shared multi-task neural model.
2. **Fingerprint linear logistic heads:** linear severity, binary, and PRR output models using symmetric molecular features.
3. **Fingerprint/descriptor ExtraTrees:** classical tree-based references for severity, event classification, and PRR regression.
4. **Archived multimodal molecular GNN and pharmacology text:** the repository's existing multi-task graph/text reference.
5. **Corrected GATv2-inspired adaptation:** a molecular feature and pair-graph model implemented as a comparative graph baseline; it is described as an adaptation, not a verified exact reproduction of a published method.

The metric definitions are task-specific. Severity uses accuracy and macro-F1 plus per-class precision, recall, and F1. Adverse-event classification uses threshold-0.5 micro/macro F1 and continuous-score AUROC/AUPRC. PRR uses RMSE/MAE over finite positive ground-truth cells only. Because the positive-event rate and label support differ, ranking metrics are presented alongside threshold-dependent metrics.

### 3.2 Pooled out-of-fold results

| Model | Severity accuracy | Severity macro-F1 | Event micro-F1 | Event macro-F1 | Event micro-AUROC | Event micro-AUPRC | PRR RMSE | PRR MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fingerprint MLP** | **0.8489** | **0.7554** | **0.7444** | **0.7426** | **0.9444** | **0.8356** | **4.4141** | **2.0757** |
| Archived multimodal GNN + pharmacology text | 0.8218 | 0.7098 | 0.7239 | 0.7213 | 0.9343 | 0.8158 | 4.4635 | 2.1589 |
| Fingerprint linear logistic heads | 0.7826 | 0.6799 | 0.7123 | 0.7103 | 0.9336 | 0.8063 | 4.6136 | 2.1175 |
| Fingerprint/descriptor ExtraTrees | 0.7578 | 0.6859 | 0.5988 | 0.5968 | 0.8653 | 0.6291 | 4.5413 | 2.1682 |
| Corrected GATv2-inspired adaptation | 0.5866 | 0.4518 | 0.3399 | 0.3101 | 0.6076 | 0.3198 | 4.7465 | 2.3020 |

The fingerprint MLP leads the reported aggregate metrics in this benchmark. Its severity per-class F1 is 0.7934 for Major, 0.5796 for Minor, and 0.8932 for Moderate. Minor remains the weakest class and has only 630 examples overall. It is therefore not sufficient to describe the model with accuracy alone. The multimodal GNN/text model performs second among the reported full multi-task models, with severity macro-F1 of 0.7098 and event micro-F1 of 0.7239.

The result is a within-dataset comparison, not proof that a fingerprint MLP is generally superior to multimodal learning. Models differ in inductive bias and learned features; the table reports results for the documented implementations and shared folds. In particular, the fingerprint MLP is a separate benchmark model, not the current live inference checkpoint. The benchmark report recomputes the five model scores from their saved OOF outputs. The October 26 recovery audit independently recomputed the fingerprint MLP metrics from its saved outputs and CSV, confirming the dataset hash, fold vector, output dimensions, and metric arithmetic. Its OOF file does not embed Pair_ID or target-name arrays, so alignment is supported by manifest, hash, source, row-order, and fold evidence rather than self-contained IDs.

### 3.3 Uncertainty and scope of claims

Five folds are useful for describing variation but are not independent replications and do not establish statistical significance. All reported folds use seed 42. The models are evaluated on pairs whose constituent drugs may occur in training. No independent dataset, temporal split, prospective workflow, or clinician assessment is reported. The binary outputs describe event labels in this dataset; the project has no validated interaction-existence negative class. PRR metrics omit zero and missing targets by design. These scores must not be generalized beyond their evaluation protocol.

### 3.4 Reproducibility and implementation status

The repository preserves run manifests, OOF arrays, model checkpoints, preprocessing metadata, training logs, and comparison reports. The README identifies a full-data graph/text checkpoint and the matching fitted adapter for application inference. Its saved configuration describes an 18-epoch fit on all 15,284 labeled rows with no validation rows; validation metrics are null for that full-data fit. The five-fold OOF metrics are separate estimates from fold models and must not be described as test metrics or as validation metrics of the full-data checkpoint. The recovery audit dated October 26, 2026 reports that imports of pandas, RDKit, scikit-learn, and PyTorch in the primary Windows environment were blocked by an application-control policy. It did not change that policy. In that audit, checkpoint loading, API startup, frontend build, training, and inference were not run. These execution paths are therefore unverified there despite the presence of source files and artifacts.

The immediate reproducibility action is to use an approved compatible runtime, validate package imports, and then reproduce the fingerprint MLP benchmark in a new run directory before further tuning. After that, application startup and a small CPU/CUDA inference smoke test should be recorded with environment and artifact hashes. No test or deployment success is asserted by this document.

The preferred `artifacts/experiments/` location currently contains only placeholder files and zero-byte baseline stdout/stderr logs; it does not contain the reported trained experiments. The nonempty checkpoint and fit metadata are in `artifacts/checkpoints/multitask_final_20261014/`, while the corresponding OOF artifacts are under `artifacts/runs/`. The comparative baseline runs and their logs/manifests are under `research_baselines/final_comparison/runs/`. The dataset files are `data/raw/train.csv`, `data/raw/test.csv`, and `data/raw/sample_submission.csv`; the shorter `data/train.csv` and `data/test.csv` paths do not exist in this checkout.

## 4. Model uniqueness, contributions, and research positioning

### 4.1 Relationship to prior work

DDI research already includes deep models that use chemical structure to predict interaction types and produce human-readable event descriptions. DeepDDI, for example, used drug-pair structural information to predict multiple DDI types [1]. DDIMDL combined chemical substructures with targets, enzymes, and pathways for event prediction [2]. Later work has combined molecular structure graphs with knowledge graphs and multimodal fusion [3]. These studies establish that neither DDI event prediction, molecular graph modeling, nor multimodal feature fusion alone is a new contribution of this project.

Evaluation design is also central to the research position. Pair-level random splits can answer a warm-start question in which drugs are familiar, whereas cold-start protocols test new drug identities; these are different scientific tasks [4]. The project uses an unordered-pair split for its primary internal comparison and explicitly recognizes that it does not demonstrate drug-disjoint generalization. This makes the reported estimate more relevant to pair novelty than row-random evaluation, but it is still not a cold-drug or scaffold-generalization result.

### 4.2 What is distinctive in this project

The project is differentiated by the **combination and implementation boundary** of its components rather than by a claim of a new neural architecture:

| Contribution | Project-specific value | Evidence and status |
|---|---|---|
| Multi-task formulation | One system addresses severity, 50 adverse-event outputs, and 50 PRR targets rather than only a binary interaction flag. | Implemented in the saved multimodal model and benchmark pipelines; reported under explicit target masks. |
| Pair-order invariance | A symmetric pair representation encodes the fact that drug A + drug B is the same pair as drug B + drug A. | Used in the multimodal model and fingerprint feature construction; exact pair and reverse rows are grouped during evaluation. Unit tests exercise swap invariance in model and pair-feature components. |
| Leakage-aware comparison | Five model families share deterministic unordered-pair folds, target definitions, row order, and a common OOF evaluator. | Benchmark reports and audits document the common protocol; the latest recovery audit independently reproduced the MLP metrics. |
| Data-quality transparency | Repeated-pair label conflicts are surfaced and preserved instead of silently resolved. | 306 conflicting pair groups are enumerated in the recovery audit; provenance is insufficient to determine their cause. |
| Predictor/evidence/generator separation | Model outputs remain distinct from retrieved documents and optional generated prose. | Reflected in the master specification and API/application structure; evidence grounding quality and runtime behavior still require validation. |
| Usable research workflow | A backend, frontend, model artifacts, local retrieval path, configurations, and reproducibility records bring experiments into one research prototype. | Source and artifacts are present; current operational execution is not verified in the blocked runtime. |

### 4.3 Research contribution statement

**This project contributes an auditable, multi-task DDI research prototype that compares molecular fingerprint, classical, graph, and multimodal approaches under a shared pair-grouped protocol, while connecting trained predictions to a separate evidence retrieval and explanation workflow. Its empirical contribution is the documented benchmark on the supplied dataset and the explicit analysis of pair-level label conflicts, metric masks, and generalization limits.**

This statement is deliberately narrower than a claim of a novel DDI algorithm or clinically validated tool. The MLP benchmark currently outperforms the multimodal reference in the saved comparison, so the research question should remain empirical: which inputs and architectures generalize best under the target use case and more demanding evaluation settings? Modality ablations, drug-disjoint evaluation, scaffold-aware tests, calibrated uncertainty, provenance review, and external validation are necessary before claiming that a particular modality or architecture is responsible for improved performance.

### 4.4 Research positioning and next experiments

The project sits at the intersection of molecular machine learning, pharmacovigilance-style multi-label prediction, and evidence-assisted decision support. Its current results support computational prioritization and hypothesis generation on the supplied dataset only. They do not establish causal mechanisms, real-world effectiveness, or patient-level risk. The separation of prediction and generation is an engineering and governance contribution; it does not alone guarantee that the generated language is complete, correct, or adequately supported.

The next experiments should answer specific unresolved questions:

1. **Reproducibility:** rerun the MLP benchmark from a frozen manifest and verify hashes, target order, fold assignments, and scores.
2. **Data provenance:** obtain source/event IDs, extraction dates and versions, label rules, and drug-to-text mapping for the repeated-pair disagreements; preserve original data while documenting any later adjudication.
3. **Generalization:** add a deterministic cold-drug holdout and a scaffold-aware analysis when structures can be validated reliably; keep results distinct from pair-grouped scores.
4. **Modality value:** compare fingerprints, graph features, and pharmacology fields using matched folds and training budgets; confirm each text field is correctly mapped and available at prediction time.
5. **Minority-class reliability:** report per-class metrics, calibration, confidence, and uncertainty with a predeclared Minor-class guardrail.
6. **Evidence-grounding validation:** expand beyond the dataset-derived corpus, retain source metadata, and measure whether each generated claim is supported by retrieved passages, with a defined behavior for insufficient evidence.
7. **System verification:** in an approved environment, run CPU/CUDA smoke checks, load the intended checkpoint, exercise API endpoints, build the frontend, and record the results.

## Conclusion

The DDI GenAI Platform combines a multi-task molecular/pharmacology predictor with pair-symmetric modeling, a shared benchmark, a web application, local evidence retrieval, and optional generated explanation. The strongest saved benchmark result is the fingerprint MLP, while the graph/text model provides the multimodal reference used by the application. The comparison is valuable as a reproducible starting point, but label disagreements, a minority severity class, pair-only validation, absent Contraindication training examples, and blocked runtime imports limit the claims that can be made today. The defensible research position is an integrated and auditable prototype with promising within-dataset results and a clear validation agenda, not a clinically validated system or a newly invented DDI architecture.

## References

1. Ryu JY, Kim HU, Lee SY. Deep learning improves prediction of drug–drug and drug–food interactions. *Proceedings of the National Academy of Sciences*. 2018;115(18):E4304–E4311. [https://doi.org/10.1073/pnas.1803294115](https://doi.org/10.1073/pnas.1803294115)
2. Deng Y, Xu X, Qiu Y, Xia J, Zhang W, Liu S. A multimodal deep learning framework for predicting drug–drug interaction events. *Bioinformatics*. 2020;36(15):4316–4322. [https://doi.org/10.1093/bioinformatics/btaa501](https://doi.org/10.1093/bioinformatics/btaa501)
3. Chen S, Semenov I, Zhang F, et al. An effective framework for predicting drug–drug interactions based on molecular substructures and knowledge graph neural network. *Computers in Biology and Medicine*. 2024;169:107900. [https://doi.org/10.1016/j.compbiomed.2023.107900](https://doi.org/10.1016/j.compbiomed.2023.107900)
4. Dewulf P, Stock M, De Baets B. Cold-Start Problems in Data-Driven Prediction of Drug–Drug Interaction Effects. *Pharmaceuticals*. 2021;14(5):429. [https://doi.org/10.3390/ph14050429](https://doi.org/10.3390/ph14050429)

## Repository sources

- `docs/CODEX_DDI_MASTER_SPEC.md` — system requirements and architectural boundaries.
- `docs/data_dictionary.md` and `docs/data_quality.md` — dataset profile and column/quality audit.
- `docs/validation_strategy.md` — pair identity, split strategy, train/test overlap, and conflict policy.
- `src/ddi_platform/training/multitask.py` and related `training/` modules — task heads, losses, training controls, preprocessing, and fold data handling.
- `artifacts/checkpoints/multitask_final_20261014/` — full-data model, fitted pharmacology adapter, training configuration, and preprocessing metadata.
- `data/raw/train.csv`, `data/raw/test.csv`, and `data/raw/sample_submission.csv` — source dataset and submission schema.
- `artifacts/runs/` and `research_baselines/final_comparison/runs/` — saved OOF predictions, manifests, metrics, checkpoints, and experiment logs. `artifacts/experiments/` currently holds placeholders rather than completed experiment outputs.
- `research_baselines/final_comparison/docs/model_comparison_report.md` — pooled OOF comparison.
- `research_baselines/final_comparison/docs/baseline_methodology.md` and `model_comparison_audit.md` — metric, training, and artifact comparability details.
- `research_baselines/recovery_audit_20261026_01/recovery_audit_report.md` — MLP metric recovery, pair conflict findings, and environment restriction record.
- `README.md` — project layout, current checkpoint and app instructions, local evidence-index scope, and safety statement.

**Research-use statement:** The system produces computational estimates for research and decision-support demonstration. It does not provide medical advice, and its outputs must not replace current drug labeling or professional clinical review.

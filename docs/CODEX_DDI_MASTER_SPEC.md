# Codex Master Specification — Multimodal Drug–Drug Interaction (DDI) Intelligence System

## 0. Mission

Build an end-to-end research-grade DDI intelligence application around the **Deep-Pharma Multimodal Intelligence — DataHack 3.0** dataset and extend it beyond the competition by adding:

1. a multimodal multi-task prediction model,
2. explainability,
3. a biomedical RAG evidence layer,
4. a GenAI explanation layer grounded only in retrieved evidence,
5. a FastAPI backend,
6. a polished web UI,
7. reproducible experiments, tests, and documentation.

The system is a **research prototype / decision-support demonstration**, not a clinical diagnostic or prescribing tool. The UI must clearly communicate that model predictions are computational estimates and that retrieved evidence does not constitute medical advice.

---

# 1. Non-negotiable architecture

Keep prediction and generation strictly separated.

```text
                    ┌──────────────────────────┐
                    │      User / UI            │
                    │ Drug A + Drug B           │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │ Drug normalization       │
                    │ RxNorm / PubChem / cache │
                    └────────────┬─────────────┘
                                 │
                 ┌───────────────┴────────────────┐
                 ▼                                ▼
       ┌────────────────────┐          ┌─────────────────────┐
       │ Molecular pipeline │          │ Pharmacology text   │
       │ SMILES → graph     │          │ MoA / metabolism / │
       │ Morgan + desc.     │          │ transporter text   │
       └─────────┬──────────┘          └──────────┬──────────┘
                 │                                  │
                 └────────────────┬─────────────────┘
                                  ▼
                    ┌──────────────────────────┐
                    │ Multimodal drug encoder  │
                    │ GNN + Morgan + text      │
                    │ + numeric pharmacology  │
                    └────────────┬─────────────┘
                                 ▼
                    ┌──────────────────────────┐
                    │ Symmetric pair fusion    │
                    │ A + B interaction vector │
                    └────────────┬─────────────┘
                                 ▼
                  ┌────────────────────────────────┐
                  │ Shared latent representation   │
                  └──────────────┬─────────────────┘
                                 │
                ┌────────────────┼────────────────┐
                ▼                ▼                ▼
       ┌────────────────┐ ┌──────────────┐ ┌───────────────┐
       │ Severity head  │ │ Side-effect  │ │ PRR head      │
       │ multiclass     │ │ 50-label     │ │ 50 regression │
       └────────────────┘ └──────────────┘ └───────────────┘
                                 │
                                 ▼
                     ┌────────────────────────┐
                     │ SHAP / feature effects │
                     │ + confidence / scores  │
                     └────────────┬───────────┘
                                  │
                                  │ NEVER feed RAG result
                                  │ back into predictor
                                  ▼
                     ┌────────────────────────┐
                     │ RAG evidence engine    │
                     │ PubMed + DailyMed +    │
                     │ openFDA labels + cache │
                     └────────────┬───────────┘
                                  ▼
                     ┌────────────────────────┐
                     │ GenAI explanation      │
                     │ evidence constrained   │
                     │ + citations            │
                     └────────────┬───────────┘
                                  ▼
                     ┌────────────────────────┐
                     │ Results UI / report    │
                     └────────────────────────┘
```

The RAG/GenAI layer is **explanatory and evidentiary**. The ML model remains the source of the predictions.

---

# 2. Dataset requirements

Use the project dataset provided for the Deep-Pharma 2026 challenge as the primary supervised dataset.

The public competition describes the task as predicting:

- DDI severity,
- 50 binary adverse-event/side-effect targets,
- 50 PRR regression targets,
- from drug molecular structures plus pharmacological text.

The competition description currently contains an inconsistency: one section lists `Minor`, `Moderate`, `Major`, and `Contraindication`, while another scoring section describes only the first three. **Do not hard-code a three-class or four-class assumption. Infer the actual class set from the local training file and persist the discovered class mapping in configuration.**

Expected working data characteristics from the project plan are approximately 15k training pairs and 4k held-out test pairs. The local dataset is authoritative for exact row counts, column names, label names, and data types.

The model must use the supplied train/test split exactly for the final competition-style evaluation. Never train on the official test rows.

---

# 3. First Codex task: repository and dataset audit

Before implementing the model, Codex must inspect the entire repository and locate the dataset files.

Run an automated data audit that reports:

- all files and sizes,
- train/test filenames,
- number of rows and columns,
- exact column names,
- dtypes,
- missing-value percentage by column,
- unique counts for categorical columns,
- severity class distribution,
- side-effect prevalence for all binary targets,
- non-zero prevalence for all PRR targets,
- duplicate rows,
- duplicate Pair_ID values,
- duplicate unordered drug pairs,
- reversed pair duplicates (A,B vs B,A),
- invalid/missing SMILES counts,
- average/min/max SMILES length,
- text-field empty-rate,
- numeric-field ranges,
- suspicious infinity/NaN values.

Save the audit as:

```text
artifacts/data_audit/data_profile.json
artifacts/data_audit/data_profile.html
artifacts/data_audit/missingness.png
artifacts/data_audit/severity_distribution.png
artifacts/data_audit/side_effect_prevalence.png
artifacts/data_audit/prr_distribution.png
```

Do not silently drop problematic rows. Create a data-quality report first, then define deterministic cleaning rules.

---

# 4. Target discovery must be schema-driven

Detect columns using explicit patterns.

Examples:

```text
Pair_ID
Severity
Target_Binary_<event>
Target_PRR_<event>
```

But do not assume the pattern is exact. Implement a schema detector with configuration overrides.

The detector must output:

```json
{
  "id_column": "Pair_ID",
  "drug_a_name_column": null,
  "drug_b_name_column": null,
  "smiles_a_column": "...",
  "smiles_b_column": "...",
  "severity_column": "Severity",
  "binary_target_columns": [],
  "prr_target_columns": [],
  "text_columns": [],
  "numeric_columns": []
}
```

Persist the detected schema in `artifacts/schema.json` and allow a YAML override in `configs/data.yaml`.

Never hard-code the 50 side-effect names. Read them from the dataset headers.

---

# 5. Preprocessing

## 5.1 Drug name normalization

Create a canonical drug identity layer.

Normalize:

- lowercase for matching,
- whitespace,
- punctuation where safe,
- salts/forms only when confidently resolvable,
- aliases via a local mapping/cache.

Keep the original user-visible name unchanged.

Use a canonical internal representation such as:

```text
canonical_name
rxnorm_cui
pubchem_cid
canonical_smiles
inchi_key
```

When user input is a drug name, attempt the following resolution sequence:

1. local dataset/cache,
2. RxNorm,
3. PubChem,
4. otherwise return an explicit unresolved-drug error.

NLM provides an RxNorm API for accessing RxNorm concepts, and PubChem provides the PUG REST API for programmatic chemical information retrieval.

Do not silently substitute a different drug.

## 5.2 SMILES validation

For each SMILES:

1. parse with RDKit,
2. sanitize,
3. optionally canonicalize,
4. calculate InChIKey if possible,
5. generate molecular graph,
6. generate Morgan fingerprint,
7. calculate descriptors.

Invalid SMILES must be logged with `Pair_ID`, drug side, original string, and RDKit error.

If the dataset already contains correct structures, never overwrite them using an external API automatically.

---

# 6. Molecular feature pipeline

Use three complementary molecular representations.

## 6.1 Molecular graph representation

Use a custom PyTorch graph encoder so the project does not depend on fragile platform-specific graph packages.

Construct a molecular graph:

```text
nodes = atoms
edges = bonds
```

Recommended atom features:

- atomic number,
- degree,
- formal charge,
- total hydrogen count,
- aromatic flag,
- hybridization,
- chirality,
- ring membership.

Recommended bond features:

- single/double/triple/aromatic type,
- conjugation,
- ring membership,
- stereochemistry where available.

Implement a lightweight message-passing network:

```text
Input atom features
        ↓
Linear projection
        ↓
Message passing block 1
        ↓
LayerNorm + residual
        ↓
Message passing block 2
        ↓
LayerNorm + residual
        ↓
Message passing block 3
        ↓
Global mean pooling
Global max pooling
        ↓
Concatenate
        ↓
Drug graph embedding
```

Default hidden width: 128.

Default number of layers: 3.

Output graph embedding: 256 dimensions.

The model should support optional attention/message variants, but the first implementation must be stable and runnable on a 6 GB laptop GPU.

The 2026 systematic review of graph-based DDI prediction highlights GCN/GAT/GCL approaches as major technical routes and emphasizes multimodal integration and interpretability.

## 6.2 Morgan fingerprint

Generate a 2048-bit Morgan fingerprint with radius 2 using RDKit.

Project it through:

```text
2048 → 512 → 128
```

with ReLU, dropout, and LayerNorm.

Keep the original fingerprint available for classical baselines and explainability.

RDKit's current documentation supports Morgan fingerprints and bit-to-atom provenance, which can later be used to map important fingerprint bits back to molecular environments.

## 6.3 Molecular descriptors

Calculate a compact, stable descriptor set including, where valid:

- MolWt,
- ExactMolWt,
- LogP,
- TPSA,
- H-bond donors,
- H-bond acceptors,
- rotatable bonds,
- ring counts,
- aromatic proportion,
- heavy atom count,
- formal charge.

Standardize numeric descriptors using statistics fitted only on the training split.

---

# 7. Pharmacology/text representation

The dataset contains pharmacology text such as mechanism of action, metabolism, transporters, and related information.

Create separate text fields where available:

```text
moa_text
metabolism_text
transporter_text
other_pharmacology_text
```

Do not concatenate blindly before cleaning.

Clean HTML, excessive whitespace, duplicate phrases, and obvious placeholders.

## Recommended text encoder

Use a biomedical sentence-embedding model such as a PubMedBERT-derived embedding model. A current public PubMedBERT embedding model maps text to a 768-dimensional vector space and is designed for semantic search/clustering.

For the first end-to-end training run:

- freeze the text encoder,
- precompute embeddings,
- cache them to disk,
- train only the projection/fusion layers.

This reduces GPU memory use and makes training much faster.

Project text embeddings:

```text
768 → 256 → 128
```

For each drug, retain the individual text modality vectors if the dataset provides them. If only one combined field exists, create a single pharmacology representation.

---

# 8. Multimodal drug encoder

For each drug create modality embeddings:

```text
GNN embedding       = 256
Morgan embedding    = 128
Descriptor embedding= 64
Text embedding      = 128
```

Fuse them with a gated fusion block rather than a raw concatenation only.

Conceptually:

```text
z_graph
z_morgan
z_desc
z_text
     ↓
Modality gates
     ↓
Weighted modality sum
     ↓
Residual MLP
     ↓
Drug embedding = 256
```

The gates must be learned.

Store the gate values at inference time so the UI can optionally show a high-level explanation such as:

```text
Molecular structure contribution
Pharmacology text contribution
Chemical descriptor contribution
```

Do not present these gate values as causal explanations. They are model-internal weights only.

---

# 9. Pair fusion must be symmetric

DDI prediction should not depend on an arbitrary ordering of the pair.

Given embeddings `hA` and `hB`, construct:

```text
sum        = hA + hB
abs_diff   = |hA - hB|
product    = hA * hB
min_feat   = elementwise min(hA, hB)
max_feat   = elementwise max(hA, hB)
```

Concatenate these features and project them to the shared pair representation.

Do not use only `[hA, hB]` because that makes it easy for the model to learn order-specific artifacts.

Add a unit test:

```text
predict(A,B) ≈ predict(B,A)
```

The numerical difference should be below a configured tolerance.

---

# 10. Main multi-task model

Implement one shared trunk with three task heads.

```text
Symmetric pair representation
            ↓
Dense 1024
GELU
Dropout
LayerNorm
            ↓
Dense 512
GELU
Dropout
            ↓
Shared latent vector 256
       ┌────┼───────────────┐
       │    │               │
       ▼    ▼               ▼
 Severity Side-effects      PRR
 Head     Head             Head
```

## 10.1 Severity head

Input: 256

Output: `num_severity_classes`

Use raw logits.

Loss:

```text
weighted CrossEntropyLoss
```

Class weights must be derived from the training split.

Report:

- accuracy,
- balanced accuracy,
- macro F1,
- per-class precision/recall/F1,
- confusion matrix,
- one-vs-rest AUROC where meaningful.

The primary competition-style metric is macro F1.

## 10.2 Side-effect head

Output dimension: number of discovered binary target columns, expected to be 50.

Use:

```text
BCEWithLogitsLoss(pos_weight=per_label_weight)
```

Do not use ordinary accuracy as the primary metric because the targets are sparse.

Report:

- micro F1,
- macro F1,
- per-label F1,
- micro precision/recall,
- PR-AUC macro and micro,
- ROC-AUC macro and micro where mathematically meaningful,
- calibration statistics.

Tune the classification threshold on the validation set rather than blindly using 0.5 for all labels.

Save per-label thresholds.

## 10.3 PRR head

Output dimension: number of PRR target columns, expected to match the side-effect target count.

The competition uses an RMSE-like score only over positive ground-truth PRR entries.

For training:

1. create `mask = y_true > 0`,
2. do not penalize absent/zero PRR entries,
3. constrain predictions to be non-negative,
4. use masked SmoothL1/Huber loss as the primary regression loss,
5. optionally add a small masked raw-RMSE component,
6. optionally use a log1p auxiliary loss if the PRR distribution is heavily right-skewed.

Recommended output transform:

```text
raw_prr_logit → Softplus → predicted_prr
```

Do not clip PRR arbitrarily without documenting the reason.

Report:

- masked RMSE,
- masked MAE,
- inverse-RMSE competition score,
- per-label masked RMSE,
- distribution plots for true vs predicted positive PRR.

If PRR is extremely skewed, also report performance in log1p space as a diagnostic; do not substitute that metric for the official metric.

---

# 11. Composite training loss

Use a configurable multi-task objective:

```text
L_total =
    w_severity * L_severity
  + w_side     * L_side
  + w_prr      * L_prr
```

Start with:

```yaml
severity_weight: 0.4
side_effect_weight: 0.3
prr_weight: 0.3
```

These weights reflect the public challenge's composite scoring emphasis, but they must remain configurable.

Do not assume the three losses have comparable numerical scales. Log each unweighted and weighted loss separately.

Implement at least one balancing strategy such as:

- normalized task losses,
- uncertainty weighting,
- or GradNorm.

Begin with fixed weights for reliability; add adaptive balancing only after a working baseline exists.

---

# 12. Baseline models are mandatory

Before claiming the multimodal model is useful, implement baselines.

## Baseline A — Morgan + classical ML

Features:

```text
Morgan(A)
Morgan(B)
|A-B|
A*B
```

Train:

- Logistic Regression / Linear models for severity,
- LightGBM/XGBoost/CatBoost if available,
- one-vs-rest classifier for side effects,
- one model per PRR target or a multi-output regressor.

## Baseline B — Descriptor + pharmacology MLP

Use only numeric descriptors + text embeddings.

## Baseline C — GNN only

Use only molecular graph representations.

## Main model — multimodal multi-task

Compare all baselines against the full model using the same split and preprocessing.

Store results in:

```text
artifacts/experiments/model_comparison.csv
artifacts/experiments/model_comparison.json
```

---

# 13. Train/validation strategy

The official test set must remain untouched until the final evaluation.

Inside the training set create a validation split designed to reduce chemical leakage.

Preferred approach:

1. compute Bemis–Murcko scaffolds for each drug,
2. derive a pair scaffold/group identifier,
3. split groups rather than random individual rows,
4. use a deterministic seed.

Target approximately:

```text
train = 80%
validation = 20%
```

Optionally run 5-fold grouped cross-validation for final research reporting.

Never allow the same pair to appear in both train and validation.

Check both directions of a pair as a duplicate.

Report the degree of scaffold overlap between train and validation.

---

# 14. Training loop

Implement a professional training loop with:

- deterministic seeds,
- mixed precision when CUDA is available,
- gradient clipping,
- AdamW,
- learning-rate scheduler,
- early stopping,
- checkpointing,
- best-model selection,
- training/validation metric logging,
- resume-from-checkpoint support.

Recommended starting configuration for a 6 GB GPU:

```yaml
batch_size: 16
num_workers: 2
hidden_dim: 128
pair_dim: 256
epochs: 40
learning_rate: 2.0e-4
weight_decay: 1.0e-4
grad_clip: 1.0
early_stopping_patience: 7
mixed_precision: true
```

These are starting values, not immutable truths. Add a small hyperparameter sweep after the first stable run.

Save:

```text
artifacts/checkpoints/best_model.pt
artifacts/checkpoints/last_model.pt
artifacts/training/config.yaml
artifacts/training/history.csv
artifacts/training/loss_curve.png
artifacts/training/metric_curve.png
```

---

# 15. Hyperparameter tuning

Only tune after the pipeline works end-to-end.

Search a compact space:

```text
learning rate: 1e-4, 2e-4, 5e-4
hidden size: 128, 256
GNN layers: 2, 3, 4
dropout: 0.1, 0.2, 0.3
weight decay: 1e-5, 1e-4, 1e-3
loss weights around 0.4/0.3/0.3
```

Optimize the validation composite score while retaining all individual metrics.

Avoid giant hyperparameter searches on the laptop GPU.

---

# 16. Calibration and uncertainty

The UI must distinguish between prediction probability and certainty.

For severity:

- save class probabilities,
- evaluate reliability diagrams,
- optionally apply temperature scaling using validation data.

For side effects:

- store per-label probabilities,
- store thresholds,
- show only the top clinically relevant predicted labels in the default UI,
- allow a full table expansion.

For PRR:

- show point estimates,
- optionally bootstrap the validation/test predictions for uncertainty bands,
- never call a prediction an observed clinical risk.

If a formal uncertainty method is not implemented, label the score as model confidence rather than statistical certainty.

---

# 17. Explainability

Implement two levels of explanation.

## 17.1 Global explanation

Report:

- feature importance,
- ablation results,
- modality contribution,
- per-side-effect importance,
- severity class confusion patterns.

## 17.2 Local pair explanation

For each prediction show:

- top molecular fingerprint contributions,
- top descriptor contributions,
- top text features,
- modality contribution summary,
- SHAP values for the final heads where computationally feasible.

Do not generate SHAP for every neural tensor at full scale if too expensive. Use an explainable wrapper around the final prediction function and a representative subset of features.

For molecular visualization, use RDKit to highlight important fingerprint environments when bit-to-atom mappings are available.

The explanation must use wording such as:

> “The model assigned higher importance to these features.”

Never write:

> “This atom caused the interaction.”

Model explanations are not causal proof.

---

# 18. RAG architecture

RAG is a separate retrieval-and-evidence subsystem.

### Corpus sources

At minimum support:

1. **DailyMed / Structured Product Labels**
2. **openFDA drug labeling**
3. **PubMed abstracts / metadata**
4. local normalized drug metadata and pharmacology text.

DailyMed provides web services for SPL documents and drug-label resources. openFDA exposes a drug-label API and supports searches over label fields including drug-interaction information. PubChem provides a public REST API for chemical information, and RxNorm provides an API for standardized drug concepts.

### Important rule

Do not use RAG documents as features for the supervised predictor unless explicitly running a separate ablation model.

The main predictor must remain deterministic from the supervised dataset inputs.

---

# 19. RAG ingestion pipeline

Implement:

```text
source fetch
    ↓
source validation
    ↓
cleaning
    ↓
document normalization
    ↓
section-aware chunking
    ↓
metadata enrichment
    ↓
embedding generation
    ↓
vector index
    ↓
keyword/BM25 index
```

Each stored chunk must contain metadata:

```json
{
  "doc_id": "...",
  "source": "DailyMed",
  "drug_names": ["..."],
  "rxnorm_cui": "...",
  "pubchem_cid": "...",
  "section": "Drug Interactions",
  "title": "...",
  "publication_date": "...",
  "url_or_identifier": "...",
  "text": "..."
}
```

Do not store only vectors. Preserve human-readable source metadata.

---

# 20. RAG chunking strategy

Avoid naive arbitrary chunks for drug labels.

Prefer semantic/section-aware chunks:

```text
label
  ├── Boxed Warning
  ├── Indications
  ├── Contraindications
  ├── Warnings
  ├── Drug Interactions
  ├── Adverse Reactions
  └── Clinical Pharmacology
```

For PubMed:

```text
title + abstract
```

Use chunk sizes appropriate for the embedding model, for example 300–600 tokens with modest overlap for long sections.

Never split a sentence in the middle unless necessary.

---

# 21. Retrieval strategy

Do not rely on a single vector search.

Implement hybrid retrieval:

```text
Query
 ├── BM25 / lexical search
 └── dense biomedical embedding search
             ↓
       Reciprocal Rank Fusion
             ↓
       optional reranking
             ↓
       top 5–8 evidence chunks
```

Recommended embedding option: a PubMedBERT-derived sentence embedding model suitable for semantic search.

Use FAISS for the dense index in the initial local implementation.

Store:

```text
artifacts/rag/faiss.index
artifacts/rag/chunks.jsonl
artifacts/rag/metadata.json
```

If the corpus becomes large, allow an optional vector database adapter later.

---

# 22. RAG query design

For a pair A+B create multiple retrieval queries rather than one:

```text
1. "Drug A Drug B interaction"
2. "Drug A Drug B adverse reaction"
3. "Drug A Drug B metabolism CYP transporter"
4. "Drug A Drug B contraindication warning"
5. "Drug A mechanism + Drug B mechanism"
```

Also query each drug individually when pair-level evidence is sparse.

Then merge results and deduplicate by `doc_id + chunk_id`.

Apply a diversity rule so the final context is not five copies of the same source.

---

# 23. RAG evidence scoring

Every retrieved chunk should receive:

- retrieval score,
- source type,
- source date if available,
- drug match score,
- pair match score,
- section relevance.

Create a final evidence score but do not call it “truth score”.

The UI should show:

```text
Evidence relevance: High / Medium / Low
Source: DailyMed
Section: Drug Interactions
Date: YYYY-MM-DD
```

---

# 24. GenAI layer

The GenAI layer receives:

1. the user's pair,
2. ML predictions,
3. top side effects,
4. PRR predictions,
5. explainability summary,
6. retrieved evidence chunks.

It must NOT receive hidden test labels or ground truth.

The LLM should never be allowed to overwrite the model prediction.

Implement a provider abstraction:

```text
LLM_PROVIDER=openai
LLM_PROVIDER=ollama
```

The rest of the application should not depend on one vendor.

---

# 25. Mandatory GenAI system prompt behavior

Use a strict evidence-grounded prompt concept:

```text
You are an evidence-grounded biomedical explanation assistant.

Rules:
1. The predictive model owns the prediction.
2. You may explain a prediction but may not change it.
3. Use only the supplied evidence blocks for factual claims about the drugs.
4. Cite evidence blocks using [S1], [S2], etc.
5. If the evidence does not support a claim, say that evidence is insufficient.
6. Do not invent mechanisms, dosages, contraindications, patient-specific advice, or treatment plans.
7. Clearly distinguish:
   - model prediction,
   - retrieved evidence,
   - interpretation.
8. Never claim that model feature importance proves causality.
9. Never turn a predicted PRR into a statement about an individual patient's probability.
10. State that this is a research prediction and not clinical advice.
```

The output schema should be structured JSON:

```json
{
  "summary": "...",
  "severity_explanation": "...",
  "top_side_effects": [
    {
      "event": "...",
      "predicted_probability": 0.82,
      "predicted_prr": 3.4,
      "explanation": "...",
      "citations": ["S1", "S3"]
    }
  ],
  "evidence_quality": "moderate",
  "limitations": ["..."],
  "safety_note": "..."
}
```

Validate the LLM output with Pydantic before returning it to the frontend.

If structured output validation fails, retry once with a correction prompt; if it still fails, return the raw ML result without fabricated explanation.

---

# 26. Hallucination protection

Implement explicit guards:

- citation IDs must correspond to retrieved chunks,
- no uncited biomedical claim in the generated explanation,
- minimum retrieval score threshold,
- “insufficient evidence” fallback,
- no fabricated sources,
- no fabricated DOI/PMID numbers,
- no treatment recommendations,
- no dosage calculations,
- no patient-specific interpretation.

Add a post-generation validator that checks whether every `[Sx]` citation exists.

---

# 27. API backend

Use FastAPI.

Recommended endpoints:

```text
GET  /health
GET  /model/info
GET  /drugs/search?q=...
POST /drugs/resolve
POST /predict
POST /predict/explain
POST /rag/search
GET  /evidence/{doc_id}
GET  /metrics
```

`POST /predict` should return only structured ML results.

Example:

```json
{
  "drug_a": {...},
  "drug_b": {...},
  "severity": {
    "label": "Moderate",
    "probabilities": {
      "Minor": 0.10,
      "Moderate": 0.76,
      "Major": 0.14
    }
  },
  "side_effects": [
    {
      "name": "...",
      "probability": 0.81,
      "present": true
    }
  ],
  "prr": [
    {
      "name": "...",
      "value": 4.12
    }
  ],
  "explainability": {...},
  "model_version": "..."
}
```

`POST /predict/explain` can add:

```json
{
  "prediction": {...},
  "evidence": [...],
  "genai_explanation": {...}
}
```

---

# 28. Frontend UI

Use React + Vite + Tailwind CSS or another lightweight modern React stack.

## Page 1 — Landing

Show:

- project title,
- one-line purpose,
- architecture graphic,
- warning that it is a research prototype,
- “Analyze Drug Pair” button.

## Page 2 — DDI Analyzer

Inputs:

```text
Drug A [autocomplete]
Drug B [autocomplete]
```

Advanced section:

```text
SMILES A
SMILES B
```

Only expose advanced SMILES when needed.

Show resolved identities before analysis:

```text
Drug A
RxNorm
PubChem
Canonical SMILES

Drug B
RxNorm
PubChem
Canonical SMILES
```

Then button:

```text
Analyze Interaction
```

## Page 3 — Results dashboard

Top card:

```text
Predicted Severity
MODERATE
76% model probability
```

Then:

- severity probability chart,
- top predicted side effects,
- PRR table,
- model explanation,
- evidence panel,
- GenAI explanation.

### Side-effect card

Each row:

```text
Adverse Event | Probability | Predicted PRR | Confidence
```

Use a filter:

```text
All | Predicted only | High probability
```

### PRR visualization

Plot top positive predicted PRRs.

Do not visually imply that a PRR value is a patient-level probability.

### Evidence panel

Each source card:

```text
DailyMed
Drug Interactions
Published: YYYY-MM-DD
Relevance: 0.87
[Read evidence]
```

### GenAI explanation

Use a visually distinct card:

```text
AI-generated evidence-grounded explanation
```

Every paragraph should expose source citation badges.

## Page 4 — Model transparency

Show:

- training data summary,
- modality architecture,
- validation metrics,
- test metrics when appropriate,
- limitations,
- model version,
- last training timestamp.

## Page 5 — Evidence explorer

Allow users to search the RAG corpus and inspect:

- source,
- title,
- date,
- section,
- text chunk,
- identifier.

---

# 29. UI/UX rules

The product should look like a serious biomedical analytics application, not a generic chatbot.

Use:

- clean layout,
- high-information cards,
- restrained colors,
- responsive desktop-first design,
- clear hierarchy,
- tables for technical outputs,
- charts for probabilities and PRR,
- no unnecessary animations.

The model output must remain readable even when the GenAI service is unavailable.

If the LLM API fails, the prediction page still works.

If RAG fails, the prediction page still works.

If external drug resolution fails, users may provide SMILES directly.

---

# 30. Recommended project directory

```text
 ddi-intelligence/
 ├── README.md
 ├── LICENSE
 ├── .gitignore
 ├── .env.example
 ├── requirements.txt
 ├── pyproject.toml
 ├── configs/
 │   ├── data.yaml
 │   ├── model.yaml
 │   ├── training.yaml
 │   ├── rag.yaml
 │   └── app.yaml
 ├── data/
 │   ├── raw/
 │   ├── interim/
 │   ├── processed/
 │   └── cache/
 ├── artifacts/
 │   ├── data_audit/
 │   ├── checkpoints/
 │   ├── embeddings/
 │   ├── explainability/
 │   ├── experiments/
 │   ├── rag/
 │   └── reports/
 ├── src/
 │   ├── config/
 │   ├── data/
 │   │   ├── schema.py
 │   │   ├── loader.py
 │   │   ├── validator.py
 │   │   └── splitter.py
 │   ├── chemistry/
 │   │   ├── smiles.py
 │   │   ├── graph.py
 │   │   ├── fingerprints.py
 │   │   └── descriptors.py
 │   ├── text/
 │   │   ├── cleaner.py
 │   │   └── embeddings.py
 │   ├── features/
 │   │   ├── drug_encoder.py
 │   │   └── pair_encoder.py
 │   ├── models/
 │   │   ├── gnn.py
 │   │   ├── multimodal.py
 │   │   ├── heads.py
 │   │   └── losses.py
 │   ├── training/
 │   │   ├── train.py
 │   │   ├── evaluate.py
 │   │   ├── metrics.py
 │   │   └── calibration.py
 │   ├── explainability/
 │   │   ├── shap_runner.py
 │   │   ├── molecular_attribution.py
 │   │   └── summaries.py
 │   ├── rag/
 │   │   ├── ingestion.py
 │   │   ├── chunking.py
 │   │   ├── embeddings.py
 │   │   ├── index.py
 │   │   ├── retriever.py
 │   │   ├── reranker.py
 │   │   └── prompts.py
 │   ├── llm/
 │   │   ├── provider.py
 │   │   ├── schemas.py
 │   │   ├── generator.py
 │   │   └── validators.py
 │   ├── external/
 │   │   ├── rxnorm.py
 │   │   ├── pubchem.py
 │   │   ├── dailymed.py
 │   │   └── openfda.py
 │   └── api/
 │       ├── main.py
 │       ├── routes_prediction.py
 │       ├── routes_drugs.py
 │       ├── routes_rag.py
 │       └── dependencies.py
 ├── frontend/
 │   ├── package.json
 │   ├── src/
 │   └── public/
 ├── scripts/
 │   ├── audit_data.py
 │   ├── preprocess.py
 │   ├── build_embeddings.py
 │   ├── build_rag_index.py
 │   ├── train.py
 │   ├── evaluate.py
 │   └── demo_inference.py
 ├── notebooks/
 └── tests/
     ├── test_schema.py
     ├── test_smiles.py
     ├── test_pair_symmetry.py
     ├── test_model_smoke.py
     ├── test_metrics.py
     ├── test_rag.py
     ├── test_llm_validation.py
     └── test_api.py
```

---

# 31. Configuration

Never hard-code paths, model names, API keys, thresholds, or training weights.

Use YAML and environment variables.

Example:

```yaml
project_name: ddi_intelligence
seed: 42

model:
  hidden_dim: 128
  pair_dim: 256
  gnn_layers: 3
  dropout: 0.2

training:
  batch_size: 16
  epochs: 40
  learning_rate: 0.0002
  weight_decay: 0.0001
  severity_weight: 0.4
  side_effect_weight: 0.3
  prr_weight: 0.3

rag:
  top_k_dense: 12
  top_k_bm25: 12
  final_k: 6

llm:
  provider: ${LLM_PROVIDER}
```

Secrets belong in `.env`, never in Git.

---

# 32. Dependencies

Keep the dependency set practical.

Core:

```text
python-dotenv
pydantic
pydantic-settings
numpy
pandas
scikit-learn
scipy
matplotlib
seaborn
joblib
pyyaml
rdkit
fastapi
uvicorn
httpx
requests
```

ML:

```text
torch
transformers
sentence-transformers
```

RAG/local retrieval:

```text
faiss-cpu
rank-bm25
```

Optional:

```text
shap
lightgbm
xgboost
mlflow
```

Frontend:

```text
react
vite
tailwindcss
recharts
```

Choose versions compatible with the current Python environment rather than blindly pinning obsolete versions.

---

# 33. Caching strategy

Everything expensive must be cacheable.

Cache:

- SMILES parsing,
- canonical SMILES,
- molecular graphs,
- fingerprints,
- descriptors,
- text embeddings,
- RAG document embeddings,
- drug API lookups.

Use content hashes as cache keys.

Example:

```text
cache_key = sha256(normalized_input + model_version)
```

Do not invalidate all caches after an unrelated code change.

---

# 34. Reproducibility

Every experiment must record:

```text
git commit hash
config hash
random seed
Python version
PyTorch version
CUDA version
RDKit version
text model name
training rows
validation rows
feature version
model version
```

Create:

```text
artifacts/reports/run_metadata.json
```

---

# 35. Evaluation report

Create a final HTML/Markdown report containing:

## Dataset

- train/validation/test sizes,
- class distribution,
- side-effect prevalence,
- PRR sparsity,
- missingness.

## Baselines

Table comparing:

```text
Model | Severity Macro F1 | Side-effect Micro F1 | Masked PRR RMSE | Composite
```

## Main model

Include:

- overall metrics,
- per-class results,
- per-label results,
- PRR error distribution,
- calibration,
- ablations.

## Ablation experiments

At minimum:

```text
GNN only
Morgan only
Text only
GNN + Morgan
GNN + Text
All modalities
All modalities + multi-task
```

This demonstrates whether the proposed architecture actually benefits from multimodality and multi-task learning.

---

# 36. Required plots

Generate at least:

1. severity class distribution,
2. side-effect prevalence,
3. PRR distribution,
4. training loss curves,
5. severity confusion matrix,
6. severity per-class F1,
7. side-effect micro/macro F1 comparison,
8. per-label side-effect F1,
9. true vs predicted PRR,
10. PRR residual distribution,
11. calibration curve,
12. modality ablation chart,
13. scaffold overlap statistics,
14. top molecular attribution examples.

Use plots suitable for a research report.

---

# 37. Research novelty layer

Do not present the project as merely “an ML model for DDIs.”

Position the system as:

> A multimodal, multi-task, explainable DDI intelligence system that combines molecular structure, pharmacological text, adverse-event prediction, PRR estimation, and evidence-grounded GenAI explanations through a separated predictive and retrieval architecture.

The research contribution to demonstrate experimentally is not simply the existence of RAG. It is the **system-level separation**:

```text
predictive model → interpretable numerical outputs
                         ↓
                  evidence retrieval
                         ↓
                grounded explanation
```

The GenAI component should enhance interpretability and evidence accessibility rather than replace the supervised model.

---

# 38. Safety and responsible-AI requirements

The UI must say:

> Research prototype. Predictions are generated by a machine-learning model and may contain errors. Evidence summaries are generated from retrieved sources. This system is not a substitute for a licensed clinician, pharmacist, drug label, or official clinical guidance.

Do not provide:

- personalized prescriptions,
- dosage adjustments,
- stop/start medication instructions,
- patient-specific medical decisions.

For research/demo questions, give model outputs plus evidence and limitations.

---

# 39. Failure handling

The application must degrade gracefully.

### Model unavailable

Show:

```text
Prediction service unavailable.
```

### RAG unavailable

Still return ML outputs and explain:

```text
Evidence retrieval is temporarily unavailable.
```

### LLM unavailable

Show the retrieved evidence directly and the ML predictions.

### Drug not resolved

Ask for SMILES in the UI rather than guessing.

### Invalid SMILES

Return a validation error with the exact problematic input.

### Empty evidence

Return:

```text
No sufficiently relevant evidence was retrieved. The model prediction is shown separately and should not be treated as evidence-supported clinical guidance.
```

---

# 40. API performance

Use model singletons / application startup loading.

Do not reload the checkpoint on every request.

Load:

- trained model,
- text encoder if needed,
- RAG index,
- BM25 index,
- metadata cache

once during startup.

Use async HTTP calls for external APIs where useful.

Add request time logging.

---

# 41. Testing requirements

Codex must not declare the project complete without tests.

## Unit tests

Test:

- schema detection,
- target detection,
- SMILES parsing,
- canonicalization,
- graph construction,
- fingerprint creation,
- descriptor extraction,
- pair symmetry,
- masked PRR loss,
- metric calculations,
- threshold optimization,
- citation validation.

## Integration tests

Test:

```text
Drug names → resolver → features → model → result JSON
```

and:

```text
Drug pair → retrieval → evidence → LLM schema validation
```

## Smoke test

A tiny subset must run end-to-end on CPU:

```text
load 16 rows
preprocess
train 1 epoch
save checkpoint
run one inference
run RAG search
validate one explanation
```

This must be runnable in CI.

---

# 42. CLI commands

Implement user-friendly commands.

```bash
python scripts/audit_data.py
python scripts/preprocess.py
python scripts/build_embeddings.py
python scripts/train.py --config configs/training.yaml
python scripts/evaluate.py --checkpoint artifacts/checkpoints/best_model.pt
python scripts/build_rag_index.py
python scripts/demo_inference.py --drug-a aspirin --drug-b warfarin
uvicorn src.api.main:app --reload
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

---

# 43. Demo mode

Add a deterministic demo mode for presentations.

The demo should contain 2–3 known sample pairs from the local dataset or a clearly labeled synthetic/example mode.

Never present fabricated performance as a real model output.

---

# 44. Final inference flow

At runtime implement exactly:

```text
User enters Drug A + Drug B
        ↓
Normalize/resolve
        ↓
Get canonical SMILES
        ↓
Feature extraction / cache
        ↓
Multimodal model
        ↓
Severity probability
Side-effect probabilities
PRR predictions
        ↓
Explainability calculation
        ↓
Generate multiple RAG queries
        ↓
Hybrid retrieval
        ↓
Evidence ranking
        ↓
GenAI structured explanation
        ↓
Validate citations/schema
        ↓
Return combined response
        ↓
Render dashboard
```

The UI must not block on the LLM if the predictive result is already available. Design the backend so prediction and explanation can be requested separately.

---

# 45. What Codex should implement first

Implement in this order and keep each stage runnable:

### Phase 1 — Foundation

1. repository audit,
2. dataset schema detection,
3. preprocessing,
4. data-quality report,
5. split logic.

### Phase 2 — ML baseline

6. Morgan features,
7. classical baseline,
8. baseline evaluation.

### Phase 3 — Main model

9. molecular graph encoder,
10. text embedding cache,
11. multimodal fusion,
12. symmetric pair representation,
13. multi-task heads,
14. training loop,
15. validation and checkpoints.

### Phase 4 — Research evaluation

16. baselines vs main model,
17. ablations,
18. calibration,
19. explainability,
20. final test evaluation.

### Phase 5 — Knowledge/RAG

21. drug resolver,
22. source ingestion,
23. chunking,
24. embedding index,
25. BM25 index,
26. hybrid retrieval,
27. evidence metadata.

### Phase 6 — GenAI

28. provider abstraction,
29. structured prompt,
30. citation validator,
31. evidence-grounded explanation,
32. graceful failure mode.

### Phase 7 — Product

33. FastAPI,
34. React UI,
35. charts/tables,
36. evidence explorer,
37. model transparency page.

### Phase 8 — Delivery

38. tests,
39. README,
40. setup instructions,
41. architecture diagram,
42. final report,
43. demo script.

Do not jump to UI before the model has a reproducible local inference API.

---

# 46. Definition of done

The project is complete only when ALL of the following are true:

- [ ] Dataset audit is generated.
- [ ] Schema is automatically discovered and saved.
- [ ] No official test leakage occurs.
- [ ] Group/scaffold-aware validation is implemented.
- [ ] Morgan baseline runs.
- [ ] GNN model runs.
- [ ] Text embedding pipeline runs.
- [ ] Multimodal model trains end-to-end.
- [ ] Three task outputs are produced.
- [ ] Competition metrics are implemented correctly.
- [ ] Side-effect thresholds are validation-tuned.
- [ ] PRR is evaluated with the correct positive mask.
- [ ] Checkpoints are saved.
- [ ] Final evaluation report is produced.
- [ ] Explainability works for at least one sample pair.
- [ ] RAG index can be built from approved sources.
- [ ] Hybrid retrieval works.
- [ ] Evidence metadata is preserved.
- [ ] GenAI produces structured output.
- [ ] GenAI citations are validated.
- [ ] RAG/GenAI cannot alter the ML prediction.
- [ ] Drug resolution works or fails explicitly.
- [ ] FastAPI serves prediction.
- [ ] React UI consumes the API.
- [ ] UI works if LLM is unavailable.
- [ ] Unit tests pass.
- [ ] Integration tests pass.
- [ ] CPU smoke test passes.
- [ ] README contains setup and usage instructions.
- [ ] `.env.example` is present.
- [ ] No secrets or datasets are committed unintentionally.

---

# 47. Important implementation principles for Codex

1. **Do not guess the dataset schema. Inspect it.**
2. **Do not hard-code 3 vs 4 severity classes. Derive them.**
3. **Do not leak the official test set.**
4. **Do not let RAG/LLM outputs become hidden model features.**
5. **Do not let the LLM overwrite numerical predictions.**
6. **Do not fabricate citations.**
7. **Do not claim feature attribution is causal.**
8. **Do not use ordinary accuracy as the main side-effect metric.**
9. **Do not calculate PRR loss on absent/zero targets when the evaluation mask excludes them.**
10. **Do not rebuild expensive embeddings on every run.**
11. **Do not use external APIs to silently replace valid local data.**
12. **Do not make the UI dependent on GenAI availability.**
13. **Do not create a notebook-only project.** The core pipeline must be executable from scripts/API.
14. **Prefer a smaller robust architecture over a larger architecture that cannot run on the available hardware.**
15. **Keep every important component configurable.**

---

# 48. Deliverables Codex must produce

```text
1. Working training pipeline
2. Trained checkpoint
3. Evaluation report
4. Baseline comparison
5. Explainability artifacts
6. RAG index builder
7. RAG retrieval service
8. GenAI explanation service
9. FastAPI backend
10. React frontend
11. Test suite
12. README
13. Architecture diagram
14. Experiment configuration files
15. Demo script
```

Final repository should allow this sequence on a clean machine:

```bash
# 1. setup
pip install -r requirements.txt

# 2. inspect data
python scripts/audit_data.py

# 3. preprocess
python scripts/preprocess.py

# 4. train
python scripts/train.py --config configs/training.yaml

# 5. evaluate
python scripts/evaluate.py --checkpoint artifacts/checkpoints/best_model.pt

# 6. build RAG
python scripts/build_rag_index.py

# 7. start API
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 8. start frontend
cd frontend
npm install
npm run dev
```

The final product should demonstrate the complete research idea:

> **Multimodal DDI prediction + multi-task safety profiling + explainability + evidence retrieval + grounded GenAI explanation in one reproducible system.**

# DDI GenAI Platform — Codex Instructions

## PRIMARY SPECIFICATION

The authoritative technical specification for this project is:

`docs/CODEX_DDI_MASTER_SPEC.md`

Read this document before implementing substantial functionality.

Do not replace the architecture with a simpler unrelated implementation.

---

# PROJECT GOAL

Build a research-grade Drug–Drug Interaction intelligence platform.

The system must contain:

1. Multimodal DDI prediction
2. Drug severity prediction
3. Multi-label side-effect prediction
4. PRR regression
5. Molecular and feature explainability
6. Retrieval-Augmented Generation (RAG)
7. Evidence-grounded GenAI explanations
8. FastAPI backend
9. React frontend
10. Reproducible training and evaluation
11. CPU/GPU switching
12. Experiment tracking and reproducibility

---

# CRITICAL MODEL / GENAI SEPARATION

The ML model is responsible for prediction.

The RAG system is responsible for retrieving evidence.

The GenAI model is responsible for explaining predictions using retrieved evidence.

Do NOT allow the LLM to replace the trained DDI prediction model.

The architecture must remain:

ML Prediction
    ↓
Explainability
    ↓
RAG Evidence Retrieval
    ↓
Evidence Context
    ↓
GenAI Explanation
    ↓
User Interface

---

# CURRENT HARDWARE

Development hardware:

- Windows 11
- NVIDIA RTX 3050 Laptop GPU
- approximately 6 GB VRAM
- 16 GB system RAM

Current environment:

- Conda environment: `ddi_ai`
- Python: 3.11.16
- PyTorch: 2.11.0+cu130
- CUDA available: True

Do not assume unlimited GPU memory.

---

# GPU / CPU REQUIREMENTS

The entire project must support:

`--device auto`

`--device cuda`

`--device cpu`

Default:

`auto`

If CUDA is available:

`auto` → CUDA

If CUDA is unavailable:

`auto` → CPU

If the user explicitly requests CUDA and CUDA is unavailable:

raise a clear error.

Do NOT scatter `.cuda()` calls throughout the codebase.

Create a centralized device utility.

All tensors and models must use the selected device.

---

# GPU MEMORY REQUIREMENTS

The RTX 3050 has approximately 6 GB VRAM.

Training must support:

- mixed precision
- configurable batch size
- gradient accumulation
- gradient clipping
- optional gradient checkpointing
- configurable sequence length
- configurable model size
- memory monitoring

The code must not assume that a large batch size fits.

---

# REPRODUCIBILITY

Every training run must record:

- random seed
- Python version
- PyTorch version
- CUDA availability
- GPU name
- dataset version/path
- model configuration
- hyperparameters
- git commit hash when available
- timestamp

---

# DATASET RULES

Do not assume dataset column names.

Inspect the actual dataset programmatically.

Determine:

- files
- row counts
- columns
- missing values
- duplicate rows
- duplicate drug pairs
- drug identifiers
- SMILES
- pharmacology information
- ADME
- CYP450 information
- severity targets
- side-effect targets
- PRR targets

Do not hard-code the number of severity classes.

Derive the actual label set from the dataset.

---

# DATA LEAKAGE

Prevent:

- duplicate-pair leakage
- drug-pair reversal leakage
- target leakage
- preprocessing leakage
- train/test contamination

Document the splitting strategy.

Where appropriate, use scaffold-aware evaluation.

---

# MODEL ARCHITECTURE

The final system should support:

Drug A
    ↓
Molecular representation
    +
Text representation
    +
Chemical descriptors

Drug B
    ↓
Molecular representation
    +
Text representation
    +
Chemical descriptors

Then:

Multimodal Drug Representation
    ↓
Symmetric Drug-Pair Fusion
    ↓
Shared Representation
    ↓
Multi-task Prediction

Prediction heads:

1. Severity classification
2. Multi-label side-effect prediction
3. PRR regression

---

# DRUG-PAIR SYMMETRY

Drug A + Drug B and Drug B + Drug A represent the same interaction.

The model must therefore use a symmetric pair representation or otherwise guarantee consistent predictions.

Add tests for this property.

---

# BASELINES

Before training the advanced multimodal model, implement baselines.

At minimum:

- molecular fingerprints
- molecular descriptors
- simple pair features
- classical ML / MLP baseline

Record baseline metrics.

---

# ADVANCED MODEL

The advanced model may include:

- molecular graph encoder / GNN
- molecular fingerprints
- molecular descriptors
- biomedical text encoder
- multimodal fusion
- multi-task learning

Use configurable model sizes.

Do not select unnecessarily large models for the RTX 3050.

---

# EXPLAINABILITY

The system must provide interpretable information about predictions.

Where appropriate use:

- SHAP
- feature importance
- molecular fingerprints
- molecular substructure interpretation
- attention or embedding analysis where scientifically justified

Do not claim that an explanation method proves causal mechanisms.

---

# RAG

RAG must be a separate subsystem.

Potential evidence sources include:

- PubMed
- DailyMed
- FDA/openFDA
- authoritative drug information

The RAG pipeline must:

1. ingest documents
2. clean documents
3. chunk documents
4. generate embeddings
5. store vectors
6. retrieve relevant evidence
7. optionally rerank results
8. preserve source metadata

Every evidence result should retain:

- source
- title
- URL or identifier
- text chunk
- retrieval score
- drug relevance

---

# GENAI

The GenAI layer must receive:

- ML prediction
- prediction confidence
- model explanations
- retrieved evidence

The GenAI model must NOT invent supporting evidence.

Generated claims should be grounded in retrieved evidence.

Citations should be preserved in the final response.

If sufficient evidence is unavailable, the system should explicitly say so.

---

# BACKEND

Use FastAPI.

Expected API categories include:

- health
- GPU/system information
- drug search
- DDI prediction
- explanation
- RAG search
- GenAI explanation

Keep model inference separate from API routing.

---

# FRONTEND

Use React.

The UI should include:

1. Drug A input
2. Drug B input
3. Analyze button
4. Severity result
5. Confidence
6. Side-effect predictions
7. PRR result
8. Model explanation
9. RAG evidence
10. GenAI explanation
11. Source citations
12. System/model information

Do not make the UI only a chatbot.

The prediction should remain visually separate from the GenAI explanation.

---

# PROJECT QUALITY

Use:

- typed Python where practical
- modular code
- configuration files
- structured logging
- tests
- clear error messages
- deterministic preprocessing
- reusable utilities

Avoid:

- giant scripts
- hard-coded paths
- hard-coded API keys
- hard-coded CUDA assumptions
- duplicated preprocessing
- unnecessary dependencies

---

# SECRETS

Never commit:

- `.env`
- API keys
- tokens
- passwords
- private credentials

Provide:

`.env.example`

---

# DATA

Do not commit large datasets.

Use `.gitignore`.

Expected data structure:

data/
    raw/
    interim/
    processed/
    external/

---

# ARTIFACTS

Model checkpoints, generated predictions, metrics and reports should go into:

artifacts/

Do not commit large model files unless explicitly required.

---

# TESTING

Every major feature must have tests.

At minimum:

- unit tests
- data tests
- model tests
- GPU smoke test
- CPU smoke test
- API tests
- RAG tests
- integration tests

Before declaring a phase complete:

1. run tests
2. run CPU smoke test
3. run CUDA smoke test when CUDA exists
4. verify outputs
5. report failures honestly

---

# IMPLEMENTATION STRATEGY

Build incrementally.

Do NOT implement the entire project in one operation.

Use phases:

Phase 0:
Repository and environment

Phase 1:
Dataset audit

Phase 2:
Preprocessing

Phase 3:
Baselines

Phase 4:
Molecular model

Phase 5:
Text model

Phase 6:
Multimodal fusion

Phase 7:
Multi-task learning

Phase 8:
Evaluation

Phase 9:
Explainability

Phase 10:
RAG

Phase 11:
GenAI

Phase 12:
FastAPI

Phase 13:
React UI

Phase 14:
End-to-end integration

Phase 15:
Final experiments and documentation

Each phase must leave the repository in a runnable state.

---

# IMPORTANT CODEX BEHAVIOR

Before making substantial changes:

1. Read the relevant specification.
2. Inspect existing files.
3. Make a plan.
4. Implement the smallest coherent change.
5. Run tests.
6. Fix failures.
7. Report what changed.

Do not pretend something works if it was not tested.

Do not silently skip errors.

Do not make major architectural changes without documenting them.

---

# CURRENT STATUS

Environment setup is complete.

Verified:

Python 3.11.16
PyTorch 2.11.0+cu130
CUDA available
RTX 3050 6GB Laptop GPU

Next implementation phase:

Phase 0 — Repository structure and development tooling.
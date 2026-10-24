# DDI GenAI Platform

A research prototype for multimodal drug–drug interaction prediction, safety profiling, and evidence-grounded explanations. Prediction, evidence retrieval, and generation are separate system responsibilities; a GenAI component must not replace or modify model predictions.

The repository includes a multimodal molecular/pharmacology multi-task pipeline, grouped pair validation, final full-data inference, a FastAPI service, a React interface, local evidence retrieval, and an optional citation-validated LLM explanation. Prediction remains separate from retrieval and generation.

## Environment

Development uses the `ddi_ai` Conda environment with Python 3.11 and the existing CUDA-enabled PyTorch installation. The current project foundation uses the Python standard library for configuration and logging; PyTorch is provisioned by the development environment and is not part of an automatic dependency installation step.

Activate the environment before running commands:

```powershell
conda activate ddi_ai
```

## Device diagnostics

The centralized device helper supports `auto`, `cuda`, and `cpu`. `auto` chooses CUDA when PyTorch reports it available and CPU otherwise. Explicitly requesting unavailable CUDA raises a clear error.

```powershell
python scripts/check_device.py
python scripts/check_device.py --device cpu
python scripts/check_device.py --device cuda
```

The diagnostic reports the PyTorch/CUDA build, visible GPU, memory, selected device, and result of a small tensor operation.

## Configuration and logging

Defaults live in [configs/app.toml](configs/app.toml). Environment overrides are supported through `DDI_DEVICE`, `DDI_LOG_LEVEL`, `DDI_LOG_FORMAT`, and `DDI_CONFIG_FILE`. `.env.example` documents the supported variables; Phase 0 reads values from the process environment and does not automatically load a `.env` file. Secrets and local environment files are ignored by Git. Logging supports JSON and readable text output.

## Project layout

```text
configs/                 Runtime configuration
data/                    Raw, interim, processed, and external data (ignored)
artifacts/                Reports, checkpoints, and experiment outputs (ignored)
src/ddi_platform/         Reusable Python package
scripts/                  Developer and project commands
tests/                    Lightweight standard-library test suite
docs/                     Project specification and documentation
```

The dataset must be audited before preprocessing or model work. Follow `AGENTS.md` and `docs/CODEX_DDI_MASTER_SPEC.md` for the staged implementation and architecture requirements.

## Phase 0 smoke tests

Run the standard-library test suite from the repository root:

```powershell
python -m unittest discover -s tests -v
```

Tests cover configuration overrides, logging setup, device selection, and small CPU/CUDA tensor computations (the CUDA test is skipped when no CUDA device is available).

## Multi-task training and submission

The final model is already trained at `artifacts/checkpoints/multitask_final_20261014/`. The web application loads that full-data checkpoint and its matching fitted TruncatedSVD adapter. Do not use fold checkpoints for live prediction.

```powershell
python scripts/predict_multitask_submission.py --checkpoint artifacts/checkpoints/multitask_final_20261014/model.pt --pharmacology-adapter artifacts/checkpoints/multitask_final_20261014/pharmacology_adapter.pkl --output artifacts/submissions/submission_final_20261014.csv --device auto
```

The prediction script checks row count, Pair_ID order, and column order against `sample_submission.csv`; the saved adapter preserves the exact full-data SVD preprocessing.

## End-to-end application

Install the app extra in the existing Python environment and the frontend dependencies once:

```powershell
python -m pip install -e ".[app]"
cd frontend
npm install
cd ..
```

Optional: build the local target-free pharmacology evidence index with `python scripts/ingest_rag.py`. Without it, the API builds an in-memory index at startup. This corpus is dataset-derived TF-IDF/BM25 evidence, not external or independently verified clinical sources.

Start the backend from the repository root with `python -m uvicorn ddi_platform.api:app --app-dir src --host 127.0.0.1 --port 8000`. Start the UI in another terminal with `cd frontend` then `npm run dev -- --host 127.0.0.1`. Set `VITE_API_BASE_URL` only if the backend is not at `http://localhost:8000`.

The dataset has no drug-name fields. The selector prefers verified INN/generic synonyms, then readable PubChem compound titles; it does not use systematic IUPAC names as selection labels. Each name is associated with a PubChem CID whose stereochemistry-aware SMILES matches one of the 983 train/test catalogue structures. Successful name mappings are cached in `artifacts/cache/pubchem_names.json`; unresolved entries remain searchable by molecule ID. To fill or refresh catalogue mappings, run `python scripts/resolve_catalog_names.py` (requires PubChem access). A valid supplied SMILES outside the catalogue is accepted with missing pharmacology features and no local evidence or name lookup. Set `DDI_LLM_PROVIDER=openai`, `DDI_LLM_MODEL`, and `DDI_LLM_API_KEY` for OpenAI, or use `DDI_LLM_PROVIDER=ollama`, `DDI_LLM_MODEL`, and an optional `DDI_LLM_BASE_URL`. If no provider is configured, predictions and retrieved excerpts still work and the UI labels generated explanation as unavailable.

## Safety and scope

This system is a research prototype, not clinical guidance. Model predictions are computational estimates, evidence summaries are tied to retrieved sources, and neither should be used as a substitute for a licensed clinician, pharmacist, drug label, or official clinical guidance.

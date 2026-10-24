"""FastAPI application for local DDI prediction, evidence retrieval, and explanations."""

from __future__ import annotations

import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ddi_platform.application.catalog import DrugCatalog, DrugProfile
from ddi_platform.application.explanation import generate_explanation, local_summary
from ddi_platform.application.predictor import DDIModelService
from ddi_platform.application.rag import EvidenceIndex, build_evidence_index
from ddi_platform.application.name_resolver import PubChemNameResolver

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path(os.getenv("DDI_CHECKPOINT", ROOT / "artifacts/checkpoints/multitask_final_20261014/model.pt"))
ADAPTER = Path(os.getenv("DDI_PHARMACOLOGY_ADAPTER", ROOT / "artifacts/checkpoints/multitask_final_20261014/pharmacology_adapter.pkl"))
CONFIGURATION = Path(os.getenv("DDI_MODEL_CONFIGURATION", ROOT / "artifacts/checkpoints/multitask_final_20261014/configuration.json"))
PREPROCESSING = Path(os.getenv("DDI_PREPROCESSING_METADATA", ROOT / "artifacts/checkpoints/multitask_final_20261014/preprocessing_metadata.json"))
TRAIN_CSV = Path(os.getenv("DDI_TRAIN_CSV", ROOT / "data/raw/train.csv"))
TEST_CSV = Path(os.getenv("DDI_TEST_CSV", ROOT / "data/raw/test.csv"))
OOF_METRICS = Path(os.getenv("DDI_OOF_METRICS", ROOT / "artifacts/runs/multitask_5fold_longer_50ep_20261014/oof_metrics.json"))
RAG_INDEX_DIR = Path(os.getenv("DDI_RAG_INDEX_DIR", ROOT / "artifacts/rag/local_dataset_index"))


class PairRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    drug_a: str = Field(min_length=1, max_length=10000)
    drug_b: str = Field(min_length=1, max_length=10000)


class ResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    identifier: str = Field(min_length=1, max_length=10000)


class ExplanationRequest(PairRequest):
    question: str = Field(default="Summarize the model prediction and relevant evidence.", max_length=500)


class RagSearchRequest(PairRequest):
    query: str = Field(default="interaction warning adverse reaction", max_length=500)


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    analysis_id: str = Field(min_length=16, max_length=64)
    question: str = Field(default="Summarize the model prediction and relevant evidence.", max_length=500)


class GeneratedEffect(BaseModel):
    event: str
    explanation: str
    citations: list[str]


class GeneratedExplanation(BaseModel):
    summary: str
    severity_explanation: str
    top_side_effects: list[GeneratedEffect]
    evidence_quality: str
    limitations: list[str]
    safety_note: str
    citations: list[str]


def _resolve(catalog: DrugCatalog, identifier: str) -> DrugProfile:
    try:
        return catalog.resolve(identifier.strip())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid SMILES: {exc}") from exc


def _predict(app: FastAPI, pair: PairRequest) -> tuple[DrugProfile, DrugProfile, dict[str, Any]]:
    drug_a, drug_b = _resolve(app.state.catalog, pair.drug_a), _resolve(app.state.catalog, pair.drug_b)
    try:
        prediction = app.state.predictor.predict(drug_a, drug_b)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=f"Inference input error: {exc}") from exc
    except Exception as exc:
        logger.exception("DDI model inference failed")
        raise HTTPException(status_code=503, detail="Model inference failed; inspect backend logs.") from exc
    return drug_a, drug_b, prediction


@asynccontextmanager
async def lifespan(app: FastAPI):
    missing = [str(path) for path in (CHECKPOINT, ADAPTER, CONFIGURATION, PREPROCESSING, TRAIN_CSV, OOF_METRICS) if not path.is_file()]
    if missing:
        raise RuntimeError(f"Required DDI artifacts are missing: {missing}")
    app.state.predictor = DDIModelService(
        CHECKPOINT, ADAPTER, TRAIN_CSV, os.getenv("DDI_DEVICE", "auto"),
        CONFIGURATION, PREPROCESSING, OOF_METRICS,
    )
    app.state.catalog = DrugCatalog((TRAIN_CSV, TEST_CSV))
    app.state.name_resolver = PubChemNameResolver(
        Path(os.getenv("DDI_PUBCHEM_CACHE", ROOT / "artifacts/cache/pubchem_names.json"))
    )
    app.state.name_resolver.apply_cached_names(app.state.catalog)
    app.state.analyses = {}
    if all((RAG_INDEX_DIR / name).is_file() for name in ("chunks.jsonl", "tfidf_vectors.npz", "vectorizer.pkl")):
        app.state.evidence = EvidenceIndex.load(RAG_INDEX_DIR)
    else:
        app.state.evidence = build_evidence_index(TRAIN_CSV)
    yield


app = FastAPI(title="DDI Intelligence Platform", version="0.1.0", lifespan=lifespan)
origins = [item.strip() for item in os.getenv("DDI_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if item.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health() -> dict[str, Any]:
    ready = hasattr(app.state, "predictor")
    provider = os.getenv("DDI_LLM_PROVIDER", "none").strip().lower()
    llm_ready = bool(os.getenv("DDI_LLM_MODEL")) and (
        provider == "ollama" or (provider == "openai" and bool(os.getenv("DDI_LLM_API_KEY")))
    )
    return {"status": "ready" if ready else "starting", "model_loaded": ready,
            "llm_provider": provider, "llm_configured": llm_ready,
            "evidence_mode": "local dataset text; external sources not configured"}


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    return app.state.predictor.model_info


@app.get("/drugs/search")
def search_drugs(
    q: str = Query(default="", max_length=300),
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    catalog = app.state.catalog
    result = catalog.search(q, limit, offset)
    lookup_status = "not_needed"
    if q.strip() and not result["items"]:
        named_matches = app.state.name_resolver.search_by_name(catalog, q.strip())
        if named_matches is None:
            lookup_status = "unavailable"
        elif named_matches:
            named_matches.sort(key=lambda p: ((p.display_name or "").casefold(), p.drug_id))
            page = named_matches[offset:offset + limit]
            result = {"items": [catalog.serialize(p) for p in page], "total": len(named_matches),
                      "offset": offset, "limit": limit, "has_more": offset + len(page) < len(named_matches)}
            lookup_status = "available"
        else:
            lookup_status = "no_exact_catalog_match"
    profiles = []
    for item in result["items"]:
        profile = catalog.get(item["drug_id"])
        if not profile.display_name:
            profiles.append(profile)
    if profiles:
        app.state.name_resolver.resolve_page(catalog, profiles)
        result["items"] = [catalog.serialize(catalog.get(item["drug_id"])) for item in result["items"]]
    result.update({
        "name_resolution": "PubChem exact structure matching; unresolved entries are labeled Unknown compound.",
        "lookup_status": lookup_status,
        "catalog_total": catalog.total,
        "resolved_names_cached": app.state.name_resolver.resolved_count,
    })
    return result


@app.post("/drugs/resolve")
def resolve_drug(request: ResolveRequest) -> dict[str, Any]:
    profile = _resolve(app.state.catalog, request.identifier)
    # Name lookups are deliberately limited to the fixed train/test catalogue;
    # arbitrary SMILES remain valid model inputs but never grow that catalogue
    # or its name cache.
    is_catalog_structure = profile.drug_id in app.state.catalog.by_id
    if is_catalog_structure and not profile.display_name:
        app.state.name_resolver.resolve_page(app.state.catalog, [profile])
        profile = app.state.catalog.get(profile.drug_id)
    return {**app.state.catalog.serialize(profile),
            "source": "PubChem exact isomeric SMILES match" if profile.pubchem_cid else "supplied dataset structure; name unresolved"}


@app.post("/predict")
def predict(request: PairRequest) -> dict[str, Any]:
    drug_a, drug_b, prediction = _predict(app, request)
    analysis_id = uuid.uuid4().hex
    app.state.analyses[analysis_id] = (drug_a, drug_b, prediction)
    while len(app.state.analyses) > 100:
        app.state.analyses.pop(next(iter(app.state.analyses)))
    return {"analysis_id": analysis_id, **prediction}


def _evidence(app: FastAPI, drug_a: DrugProfile, drug_b: DrugProfile,
              prediction: dict[str, Any], question: str) -> list[dict[str, Any]]:
    safety_terms = " ".join(item["name"].replace("_", " ") for item in prediction["side_effects"][:8])
    profile_terms = " ".join((drug_a.fields.get("Warning") or "")[:300] + " " + (drug_b.fields.get("Warning") or "")[:300])
    query = f"{question} drug interaction safety adverse reaction warning {safety_terms} {profile_terms}"
    return app.state.evidence.search([drug_a.drug_id, drug_b.drug_id], query, limit=6)


@app.post("/predict/explain")
def predict_explain(request: ExplanationRequest) -> dict[str, Any]:
    drug_a, drug_b, prediction = _predict(app, request)
    try:
        evidence = _evidence(app, drug_a, drug_b, prediction, request.question)
        for index, item in enumerate(evidence, start=1):
            item["citation_id"] = f"S{index}"
        evidence_error = None
    except Exception as exc:
        evidence = []
        evidence_error = str(exc)
    explanation = generate_explanation(prediction, evidence)
    if explanation.get("status") == "available":
        try:
            explanation = {**GeneratedExplanation.model_validate(explanation).model_dump(), "status": "available", "provider": explanation["provider"]}
        except ValidationError:
            explanation = {"status": "invalid_response", "message": "Generated explanation failed structured validation; raw output was withheld."}
    return {"prediction": prediction, "evidence": evidence,
            "genai_explanation": explanation,
            "interpretation": local_summary(prediction, evidence),
            "evidence_status": "available" if evidence else ("unavailable" if evidence_error else "insufficient"),
            "separation_note": "Evidence and generated explanation are not model inputs and cannot change predictions."}


@app.post("/explain")
def explain(request: ExplainRequest) -> dict[str, Any]:
    cached = app.state.analyses.get(request.analysis_id)
    if cached is None:
        raise HTTPException(status_code=404, detail="Analysis expired or not found; submit a new prediction.")
    drug_a, drug_b, prediction = cached
    try:
        evidence = _evidence(app, drug_a, drug_b, prediction, request.question)
        for index, item in enumerate(evidence, start=1):
            item["citation_id"] = f"S{index}"
        evidence_error = None
    except Exception as exc:
        evidence, evidence_error = [], str(exc)
    explanation = generate_explanation(prediction, evidence)
    if explanation.get("status") == "available":
        try:
            provider = explanation["provider"]
            explanation = {**GeneratedExplanation.model_validate(explanation).model_dump(), "status": "available", "provider": provider}
        except ValidationError:
            explanation = {"status": "invalid_response", "message": "Generated explanation failed structured validation; raw output was withheld."}
    return {"evidence": evidence, "genai_explanation": explanation,
            "interpretation": local_summary(prediction, evidence),
            "evidence_status": "available" if evidence else ("unavailable" if evidence_error else "insufficient"),
            "separation_note": "Explanation and evidence cannot modify the cached model prediction."}


@app.post("/rag/search")
def rag_search(request: RagSearchRequest) -> dict[str, Any]:
    drug_a, drug_b = _resolve(app.state.catalog, request.drug_a), _resolve(app.state.catalog, request.drug_b)
    try:
        warning_text = " ".join(((drug_a.fields.get("Warning") or "")[:300], (drug_b.fields.get("Warning") or "")[:300]))
        query = f"{request.query} {warning_text}"
        evidence = app.state.evidence.search([drug_a.drug_id, drug_b.drug_id], query, limit=6)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Evidence retrieval failed: {exc}") from exc
    return {"evidence": evidence, "count": len(evidence), "evidence_scope": "training CSV pharmacology text only; no external sources indexed"}


@app.get("/evidence/{doc_id}")
def get_evidence(doc_id: str) -> dict[str, Any]:
    item = app.state.evidence.get(doc_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Evidence item not found")
    return item


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    data = json.loads(OOF_METRICS.read_text(encoding="utf-8"))
    return {"evaluation": "grouped five-fold OOF; not test metrics", **data}

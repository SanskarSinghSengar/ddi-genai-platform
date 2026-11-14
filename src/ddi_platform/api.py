"""FastAPI application for local DDI prediction, evidence retrieval, and explanations."""

from __future__ import annotations

import json
import logging
import os
import re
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
from ddi_platform.application.medicine_store import MedicineStore
from ddi_platform.application.medicine_importer import MedicineImporter
from ddi_platform.application.identity_catalog import IdentityCatalog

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


class MedicineImportRequest(BaseModel):
    names: list[str] = Field(min_length=1, max_length=100)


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
    for side, profile in (("Drug A", drug_a), ("Drug B", drug_b)):
        if profile.drug_id not in app.state.catalog.by_id:
            raise HTTPException(status_code=422, detail=f"{side} does not resolve to an exact model profile in the supplied dataset.")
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
    database_path = Path(os.getenv("DDI_MEDICINE_DB", ROOT / "artifacts/medicine_catalog/medicines.sqlite3"))
    app.state.medicine_store = MedicineStore(database_path)
    app.state.medicine_importer = MedicineImporter(app.state.medicine_store, model_catalog=app.state.catalog)
    app.state.identity_catalog = IdentityCatalog(
        ROOT / "reports/ingredient_brand_mapping_20261112", app.state.catalog, app.state.medicine_store
    )
    app.state.analyses = {}
    if all((RAG_INDEX_DIR / name).is_file() for name in ("chunks.jsonl", "tfidf_vectors.npz", "vectorizer.pkl")):
        app.state.evidence = EvidenceIndex.load(RAG_INDEX_DIR)
    else:
        app.state.evidence = build_evidence_index(TRAIN_CSV)
    yield


app = FastAPI(title="DDI Intelligence Platform", version="0.1.0", lifespan=lifespan)
origins = [item.strip() for item in os.getenv("DDI_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if item.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/identities/search")
def search_identities(mode: str = Query(pattern="^(medicine|salt)$"), q: str = Query(default="", max_length=300),
                      limit: int = Query(default=25, ge=1, le=100), offset: int = Query(default=0, ge=0)) -> dict[str, Any]:
    """Search local verified medicine/product names or the complete dataset structure set."""
    return app.state.identity_catalog.search(mode, q, limit, offset)


@app.get("/identities/compatibility/check")
def check_identity_compatibility(drug_a: str = Query(min_length=1, max_length=200),
                                 drug_b: str = Query(min_length=1, max_length=200)) -> dict[str, Any]:
    return app.state.identity_catalog.compatibility(drug_a, drug_b)


@app.get("/identities/{identity_id:path}")
def identity_details(identity_id: str) -> dict[str, Any]:
    item = app.state.identity_catalog.detail(identity_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Identity not found in the local catalogue.")
    return item


@app.get("/knowledge/medicines")
def knowledge_medicines(q: str = Query(default="", max_length=200), limit: int = Query(default=25, ge=1, le=100),
                        offset: int = Query(default=0, ge=0), model_supported: bool | None = None) -> dict[str, Any]:
    """Search only the local API-backed knowledge store; never calls remote APIs."""
    return app.state.medicine_store.search(q, limit, offset, model_supported=model_supported)


@app.post("/knowledge/medicines/import")
def import_knowledge_medicines(request: MedicineImportRequest) -> dict[str, Any]:
    """Explicitly import names from external sources (separate from dropdown search)."""
    results = app.state.medicine_importer.import_batch(request.names, max_items=100)
    return {"results": [result.__dict__ for result in results], "counts": app.state.medicine_store.counts()}


@app.get("/health")
def health() -> dict[str, Any]:
    ready = hasattr(app.state, "predictor")
    provider = os.getenv("DDI_LLM_PROVIDER", "none").strip().lower()
    model_configured = bool(os.getenv("DDI_LLM_MODEL", "").strip())
    llm_ready = model_configured and (
        provider == "ollama"
        or (provider == "openai" and bool(os.getenv("DDI_LLM_API_KEY", "").strip()))
        or (provider == "gemini" and bool(
            os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("DDI_LLM_API_KEY", "").strip()
        ))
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


@app.get("/medicines/search")
def search_medicines(q: str = Query(default="", max_length=200), limit: int = Query(default=20, ge=1, le=100),
                     offset: int = Query(default=0, ge=0)) -> dict[str, Any]:
    """Search the unique, exact-profile, single-ingredient generic medicine catalogue."""
    identities = app.state.identity_catalog
    term = " ".join(q.casefold().split())
    grouped: dict[str, dict[str, Any]] = {}

    def normalize(value: Any) -> str:
        return " ".join(str(value or "").casefold().split())

    def looks_like_combination(value: Any) -> bool:
        normalized = normalize(value)
        return bool(re.search(r"\s(?:/|\+|;)\s|\b(?:and|plus)\b", normalized))

    # Each verified, single-ingredient RxNorm product is reduced to its exact
    # dataset structure/profile. Strengths and dosage forms therefore collapse.
    for product in identities.products.values():
        item = identities._product_item(product)
        structure_ids = sorted(set(item.get("structure_ids", [])))
        ingredients = sorted({normalize(value) for value in item.get("ingredients", []) if normalize(value)})
        if item.get("combination_product") or len(structure_ids) != 1 or len(ingredients) != 1:
            continue
        structure_id = structure_ids[0]
        structure = identities.structures.get(structure_id)
        profile_id = structure.get("model_profile_id") if structure else None
        profile = identities.catalog.by_id.get(profile_id) if profile_id else None
        if (not profile or not structure.get("model_profile_exact_match")
                or not item.get("model_profile_exact_match") or not item.get("model_compatible")):
            continue
        candidate = grouped.setdefault(profile_id, {
            "profile_id": profile_id, "structure": structure, "name_counts": {},
            "aliases": set(), "brand_aliases": set(), "product_rxcuis": set(),
        })
        generic_name = next(value for value in item.get("ingredients", []) if normalize(value))
        name_key = normalize(generic_name)
        candidate["name_counts"][name_key] = candidate["name_counts"].get(name_key, 0) + 1
        candidate["aliases"].add(generic_name)
        candidate["aliases"].update(structure.get("synonyms", []))
        candidate["brand_aliases"].update(item.get("brand_names", []))
        candidate["product_rxcuis"].add(str(item.get("product_rxcui")))

    # Verified local catalogue aliases and product relationships are also
    # reusable, but are admitted only after IdentityCatalog resolves their exact
    # structure to one of the existing model profiles.
    store = getattr(app.state, "medicine_store", None)
    if store is not None:
        first_page = store.search("", limit=100, offset=0)
        records = list(first_page["items"])
        while len(records) < first_page["total"]:
            page = store.search("", limit=100, offset=len(records))
            if not page["items"]:
                break
            records.extend(page["items"])
        for record in records:
            if (record.get("verification_status") != "verified"
                    or not record.get("rxnorm_rxcui")
                    or looks_like_combination(record.get("generic_name"))):
                continue
            item = identities.detail(f"medicine:{record['medicine_id']}")
            if not item or item.get("kind") != "product" or not item.get("model_profile_exact_match"):
                continue
            profile_id = item.get("model_profile_id")
            candidate = grouped.get(profile_id)
            if not candidate:
                structure = next((entry for entry in identities.structures.values()
                                  if entry.get("model_profile_id") == profile_id
                                  and entry.get("model_profile_exact_match")), None)
                if not structure:
                    continue
                candidate = grouped.setdefault(profile_id, {
                    "profile_id": profile_id, "structure": structure, "name_counts": {},
                    "aliases": set(), "brand_aliases": set(), "product_rxcuis": set(),
                })
            generic_name = str(record.get("generic_name") or "").strip()
            if not generic_name:
                continue
            candidate["name_counts"][normalize(generic_name)] = candidate["name_counts"].get(normalize(generic_name), 0) + 1
            candidate["aliases"].add(generic_name)
            candidate["aliases"].update(alias.get("alias", "") for alias in record.get("aliases", [])
                                         if alias.get("alias") and not looks_like_combination(alias.get("alias")))
            if record.get("brand_name"):
                candidate["brand_aliases"].add(record["brand_name"])
            candidate["product_rxcuis"].add(str(record["rxnorm_rxcui"]))

    # Resolve the display name from the most frequently repeated verified
    # RxNorm generic ingredient label for each exact structure.
    catalogue = []
    for candidate in grouped.values():
        name_key = sorted(candidate["name_counts"].items(), key=lambda pair: (-pair[1], pair[0]))[0][0]
        original_name = next((alias for alias in candidate["aliases"] if normalize(alias) == name_key), name_key)
        display_name = original_name.strip().title()
        structure = candidate["structure"]
        aliases = {value.strip() for value in candidate["aliases"] | candidate["brand_aliases"] if value and value.strip()}
        catalogue.append({
            "identity_id": structure["identity_id"], "kind": "product", "display_name": display_name,
            "generic_name": display_name, "canonical_name": display_name, "aliases": sorted(aliases, key=str.casefold),
            "synonyms": sorted(aliases, key=str.casefold), "brand_names": [], "ingredients": [],
            "combination_product": False, "structure_id": structure["structure_id"],
            "structure_ids": [structure["structure_id"]], "smiles": structure["smiles"],
            "model_profile_id": candidate["profile_id"], "model_profile_exact_match": True,
            "model_compatible": True, "compatibility_reason": None,
            "pubchem_resolved": structure.get("pubchem_resolved", False),
            "verification_status": "verified_single_ingredient_medicine",
            "medicine_label": "Verified generic medicine", "product_count": len(candidate["product_rxcuis"]),
            "source": ["ingredient_brand_mapping.csv", "RxNorm", "dataset_structure_inventory.csv"],
        })

    if term:
        catalogue = [item for item in catalogue if any(
            term in normalize(value)
            for value in [item["display_name"], *item["aliases"], item["structure_id"]]
            if value
        )]
    items = sorted(catalogue, key=lambda item: (normalize(item["display_name"]), item["identity_id"]))
    total = len(items)
    page = items[offset:offset + limit]
    return {"items": page, "total": total, "offset": offset, "limit": limit,
            "has_more": offset + len(page) < total, "catalog_total": len(grouped),
            "lookup_status": "local" if page else "no_matches",
            "source": "local verified RxNorm single-ingredient catalogue with exact model profiles"}


def _medicine_search_item(profile: DrugProfile, item: dict[str, Any] | None = None) -> dict[str, Any]:
    """Serialize a named, supported local structure without inventing formulation data."""
    from ddi_platform.molecular.graph import smiles_to_graph

    smiles_to_graph(profile.smiles)
    result = {**(item or app.state.catalog.serialize(profile))}
    result.update({
        "product_name": profile.display_name,
        "active_ingredient": profile.display_name if profile.display_name_kind == "common_generic" else None,
        "dose_form": None,
        "predictable": True,
        "resolution_note": "Verified structure matched to a local model profile.",
    })
    return result


@app.get("/medicines/catalog")
def supported_medicines(limit: int = Query(default=100, ge=1, le=100), offset: int = Query(default=0, ge=0)) -> dict[str, Any]:
    """Return the locally supported, named and RDKit-valid model catalogue only."""
    catalog = app.state.catalog
    profiles = [profile for profile in catalog.by_canonical.values() if profile.display_name and profile.pubchem_cid]
    profiles.sort(key=lambda profile: (profile.display_name.casefold(), profile.drug_id))
    total = len(profiles)
    selected = profiles[offset:offset + limit]
    items = []
    for profile in selected:
        try:
            items.append(_medicine_search_item(profile))
        except (TypeError, ValueError):
            continue
    return {"items": items, "total": total, "offset": offset, "limit": limit,
            "has_more": offset + limit < total, "source": "verified local model catalogue"}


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

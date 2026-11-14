"""Explicit, bounded imports from RxNorm, PubChem, and DailyMed."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable
from urllib.parse import quote

from ddi_platform.application.catalog import DrugCatalog, canonicalize_smiles
from ddi_platform.application.medicine_sources import DailyMedClient, PubChemClient, RxNormClient, SourceUnavailable
from ddi_platform.application.medicine_store import MedicineRecord, MedicineStore


@dataclass
class ImportResult:
    query: str
    status: str
    imported: int = 0
    medicine_ids: list[int] | None = None
    error: str | None = None


class MedicineImporter:
    """Import products without guessing between ambiguous chemical identities."""

    def __init__(self, store: MedicineStore, *, rxnorm: RxNormClient | None = None,
                 pubchem: PubChemClient | None = None, dailymed: DailyMedClient | None = None,
                 model_catalog: DrugCatalog | None = None) -> None:
        self.store = store
        self.rxnorm = rxnorm or RxNormClient()
        self.pubchem = pubchem or PubChemClient()
        self.dailymed = dailymed or DailyMedClient()
        self.model_catalog = model_catalog

    def import_name(self, name: str) -> ImportResult:
        query = " ".join(name.split())
        if not query:
            return self._failure(query, "empty medicine name")
        try:
            concepts = self.rxnorm.search(query)
        except SourceUnavailable as exc:
            return self._failure(query, f"RxNorm unavailable: {exc}")
        if not concepts:
            return self._failure(query, "No RxNorm medicine concept found")

        ids: list[int] = []
        errors: list[str] = []
        for concept in concepts:
            product_name = concept.name or query
            # Keep a combination product's full RxNorm product name rather than
            # presenting only its first ingredient as the generic identity.
            generic = product_name if len(concept.ingredients) > 1 else (concept.generic_name or product_name)
            # RxNorm explicitly links single-ingredient products to their IN/PIN
            # concept. Use that linked identity, retaining salt names verbatim.
            # For combinations, require PubChem to identify the full product name;
            # never look up only the first ingredient.
            structure_name = concept.ingredients[0]["name"] if len(concept.ingredients) == 1 else product_name
            try:
                compounds = self.pubchem.search(structure_name, limit=10)
                # A single exact-name PubChem result is the only automatic choice.
                # Multiple CIDs remain unresolved; no first-result substitution.
                compound = compounds[0] if len(compounds) == 1 else None
                status, reason = "unverified_structure", "No unique PubChem structure for exact RxNorm product name"
                if len(concept.ingredients) == 1:
                    reason = "No unique PubChem structure for the RxNorm-linked active ingredient"
                elif len(concept.ingredients) > 1:
                    exact_name = " ".join(product_name.casefold().split())
                    if compound is not None and not any(" ".join(value.casefold().split()) == exact_name for value in compound.synonyms):
                        compound = None
                        reason = "Combination product lacks a full-product PubChem synonym match"
                if compound is not None:
                    smiles = compound.isomeric_smiles or compound.canonical_smiles
                    try:
                        if not smiles:
                            raise ValueError("PubChem record has no SMILES")
                        canonicalize_smiles(smiles)
                    except (ImportError, ValueError) as exc:
                        compound = None
                        reason = f"PubChem structure failed RDKit validation: {exc}"
                    else:
                        status, reason = "verified", "Unique PubChem CID; returned structure passed RDKit validation"
                labels = []
                try:
                    labels = [asdict(label) for label in self.dailymed.labels_for_rxcui(concept.rxcui, limit=3)]
                except SourceUnavailable:
                    # Label data is supplemental; preserve the medicine record and source failure in details.
                    reason += "; DailyMed unavailable"
                supported, profile_id, match_reason = self._model_match(compound, reason)
                record = MedicineRecord(
                    generic_name=generic, brand_name=(concept.brand_names[0] if concept.brand_names else None),
                    strength=concept.strength, dosage_form=concept.dosage_form,
                    pubchem_cid=compound.cid if compound else None,
                    molecular_formula=compound.molecular_formula if compound else None,
                    canonical_smiles=compound.canonical_smiles if compound else None,
                    isomeric_smiles=compound.isomeric_smiles if compound else None,
                    inchi=compound.inchi if compound else None, inchikey=compound.inchikey if compound else None,
                    rxnorm_rxcui=concept.rxcui, rxnorm_tty=concept.tty,
                    dailymed_spl_id=labels[0]["spl_id"] if labels else None,
                    verification_status=status, verification_details=reason,
                    model_supported=supported, model_profile_id=profile_id, model_match_reason=match_reason,
                    aliases=([{"alias": alias, "type": "RxNorm", "source": "RxNorm"}
                              for alias in dict.fromkeys([query, product_name, generic, *concept.aliases]) if alias]
                             + [{"alias": alias, "type": "brand", "source": "RxNorm"} for alias in concept.brand_names if alias]
                             + [{"alias": alias, "type": "chemical_synonym", "source": "PubChem"}
                                for alias in (compound.synonyms if compound else []) if alias]),
                    ingredients=concept.ingredients or ([{"name": generic, "rxcui": None}] if generic else []),
                    source_urls=[{"source": "RxNorm", "url": concept.source_url}]
                        + ([{"source": "PubChem", "url": compound.source_url},
                            {"source": "PubChem synonyms", "url": f"{PubChemClient.BASE}/compound/cid/{compound.cid}/synonyms/JSON"}] if compound else [])
                        + [{"source": "DailyMed", "url": f"{DailyMedClient.BASE}/spls.json?rxcui={quote(concept.rxcui, safe='')}"}]
                        + [{"source": "DailyMed", "url": label["source_url"]} for label in labels],
                    labels=labels,
                )
                mid, _ = self.store.upsert(record)
                ids.append(mid)
            except SourceUnavailable as exc:
                errors.append(str(exc))
        status = "imported" if ids else "unresolved"
        if ids and errors:
            status = "partial"
        self.store.record_attempt(query, status, "; ".join(errors) or None)
        return ImportResult(query, status, len(ids), ids, "; ".join(errors) or None)

    def import_batch(self, names: Iterable[str], *, max_items: int = 100) -> list[ImportResult]:
        if not 1 <= max_items <= 100:
            raise ValueError("max_items must be between 1 and 100")
        unique: list[str] = []
        seen: set[str] = set()
        for name in names:
            normalized = " ".join(str(name).split())
            key = normalized.casefold()
            if normalized and key not in seen:
                unique.append(normalized)
                seen.add(key)
            if len(unique) >= max_items:
                break
        return [self.import_name(name) for name in unique]

    def _model_match(self, compound: Any | None, fallback_reason: str) -> tuple[bool, str | None, str]:
        if compound is None:
            return False, None, fallback_reason
        smiles = compound.isomeric_smiles or compound.canonical_smiles
        if self.model_catalog is None:
            return False, None, "Model catalog was not provided for exact compatibility check"
        try:
            profile = self.model_catalog.by_canonical.get(canonicalize_smiles(smiles or ""))
        except (ImportError, ValueError) as exc:
            return False, None, f"Structure could not be canonicalized: {exc}"
        if profile is None:
            return False, None, "No exact stereochemistry-preserving structure match in model catalog"
        required = ("Indication", "Warning", "CYP450_Enzymes")
        missing = [field for field in required if not (profile.fields.get(field) or "").strip()]
        if missing:
            return False, profile.drug_id, "Exact structure match lacks required model fields: " + ", ".join(missing)
        return True, profile.drug_id, "Exact structure and required training-time pharmacology fields verified"

    def _failure(self, query: str, message: str) -> ImportResult:
        self.store.record_attempt(query, "failed", message)
        return ImportResult(query, "failed", error=message)

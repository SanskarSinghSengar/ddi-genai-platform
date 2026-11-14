"""Local identity search over the dataset audit and existing medicine store.

The audit is provenance, not a second catalogue: every chemical entry is keyed
back to its dataset structure ID and exact model profile.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from ddi_platform.application.catalog import DrugCatalog, canonicalize_smiles
from ddi_platform.application.name_selection import choose_display_name

logger = logging.getLogger(__name__)


def _truth(value: str | None) -> bool:
    return (value or "").strip().casefold() == "true"


def _parts(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(" | ") if part.strip()]


def _norm(query: str) -> str:
    return " ".join(query.casefold().split())


def _cache_structure_matches(entry: dict[str, Any], cache_key: str | None) -> bool:
    verified_smiles = entry.get("verified_smiles")
    if not verified_smiles:
        return True  # Legacy cache entries were stored after exact-match checks.
    try:
        return canonicalize_smiles(str(verified_smiles)) == cache_key
    except ValueError:
        return False


class IdentityCatalog:
    def __init__(self, audit_dir: str | Path, catalog: DrugCatalog, medicine_store: Any = None) -> None:
        self.catalog = catalog
        self.medicine_store = medicine_store
        self.structures: dict[str, dict[str, Any]] = {}
        self.products: dict[str, dict[str, Any]] = {}
        root = Path(audit_dir)
        master: dict[str, dict[str, str]] = {}
        with (root / "master_ingredient_list.csv").open(encoding="utf-8-sig", newline="") as handle:
            master = {row["ingredient_id"]: row for row in csv.DictReader(handle)}
        cache_path = root.parents[1] / "artifacts" / "cache" / "pubchem_names.json"
        try:
            cache: dict[str, dict[str, Any]] = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            logger.exception("Could not load saved PubChem name selections from %s", cache_path)
            cache = {}
        with (root / "dataset_structure_inventory.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                structure_id = row["ingredient_id"]
                identity = master.get(structure_id, {})
                profile = catalog.by_id.get(row.get("model_profile_id") or "")
                # The model profile ID is stable in this repository; additionally
                # ensure both audit SMILES and the selected profile have the same
                # stereochemistry-preserving structure as the master identity row.
                exact = bool(profile)
                if exact:
                    try:
                        master_smiles = identity.get("dataset_smiles") or row["canonical_isomeric_smiles"]
                        exact = (canonicalize_smiles(profile.smiles) == canonicalize_smiles(row["canonical_isomeric_smiles"])
                                 == canonicalize_smiles(master_smiles))
                    except ValueError:
                        exact = False
                verified_name = (identity.get("verified_canonical_name") or "").strip()
                chemical_verified = (identity.get("pubchem_structure_status") == "verified_exact_structure"
                                     and bool(verified_name) and exact)
                pubchem_synonyms = _parts(identity.get("chemical_synonyms")) if chemical_verified else []
                cache_entry = {}
                cache_key = None
                if profile and exact:
                    try:
                        cache_key = canonicalize_smiles(profile.smiles)
                        cache_entry = cache.get(cache_key, {})
                    except ValueError:
                        pass
                cache_match = bool(
                    chemical_verified
                    and cache_entry.get("status") == "resolved"
                    and str(cache_entry.get("cid")) == str(identity.get("pubchem_cid"))
                    and cache_entry.get("name")
                    and _cache_structure_matches(cache_entry, cache_key)
                )
                selected_name = None
                selected_source = None
                selected_kind = None
                if cache_match and cache_entry.get("name_selection_status") in {"common_generic", "pubchem_title"}:
                    selected_name = (cache_entry.get("selection_name") or "").strip() or None
                    selected_source = cache_entry.get("selection_name_source")
                    selected_kind = cache_entry.get("name_selection_status")
                if chemical_verified and not selected_name:
                    # The November audit has four exact identities absent from
                    # the older cache. Reapply the original selector only to
                    # PubChem's stored, structure-linked synonym list.
                    choice = choose_display_name(None, pubchem_synonyms)
                    selected_name, selected_source, selected_kind = choice.name, choice.source, choice.kind
                display_name = (selected_name or verified_name) if chemical_verified else None
                display_name_source = (selected_source or "PubChem IUPACName") if chemical_verified else "unresolved identity"
                name_type = selected_kind or ("iupac_name" if chemical_verified else "unresolved")
                self.structures[structure_id] = {
                    "identity_id": f"structure:{structure_id}", "kind": "chemical_structure",
                    "structure_id": structure_id,
                    "canonical_name": verified_name if chemical_verified else None,
                    "iupac_name": verified_name if chemical_verified else None,
                    "display_name": display_name,
                    "display_name_source": display_name_source,
                    "name_type": name_type,
                    "pubchem_cache_matched": cache_match,
                    "synonyms": pubchem_synonyms,
                    "original_structure_id": structure_id,
                    "smiles": profile.smiles if profile and exact else identity.get("dataset_smiles") or row.get("canonical_isomeric_smiles"),
                    "pubchem_resolved": chemical_verified,
                    "pubchem_cid": int(identity["pubchem_cid"]) if chemical_verified and (identity.get("pubchem_cid") or "").isdigit() else None,
                    "model_profile_id": profile.drug_id if profile and exact else None,
                    "model_profile_exact_match": exact,
                    "model_required_fields_complete": _truth(identity.get("model_required_fields_complete")),
                    "model_compatible": exact,
                    "compatibility_reason": None if exact else "No exact stereochemistry-preserving model profile exists for this structure.",
                    "verification_status": "chemical_identity_verified" if chemical_verified else "unresolved",
                    "source": (["dataset_structure_inventory.csv", "master_ingredient_list.csv", "PubChem"]
                               if chemical_verified else ["dataset_structure_inventory.csv", "master_ingredient_list.csv"]),
                    "pubchem_source": identity.get("pubchem_source_url") if chemical_verified else None,
                }
        if len(self.structures) != 983:
            logger.warning("Dataset identity inventory contains %d structures; expected 983", len(self.structures))
        missing_master = set(self.structures) - set(master)
        if missing_master:
            logger.warning("%d inventory identities have no master ingredient row", len(missing_master))
        with (root / "ingredient_brand_mapping.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                structure_id = row.get("ingredient_id")
                structure = self.structures.get(structure_id)
                if not structure:
                    continue
                if row.get("product_rxnorm_rxcui") and (row.get("mapping_status") or "").startswith("verified_RxNorm"):
                    product_id = f"product:{row['product_rxnorm_rxcui']}"
                    product = self.products.setdefault(product_id, {
                        "identity_id": product_id, "kind": "product", "product_rxcui": row["product_rxnorm_rxcui"],
                        "canonical_name": row.get("generic_or_product_name") or "", "brand_names": [],
                        "strength": row.get("strength") or None, "dosage_form": row.get("dosage_form") or None,
                        "product_tty": row.get("product_tty"), "ingredients": [], "structure_ids": [],
                        "combination_product": False, "source": ["ingredient_brand_mapping.csv", "RxNorm"],
                        "source_urls": _parts(row.get("source_urls")),
                    })
                    product["structure_ids"].append(structure_id)
                    for ingredient in _parts(row.get("active_ingredients")):
                        if ingredient not in product["ingredients"]:
                            product["ingredients"].append(ingredient)
                    if _truth(row.get("combination_product_verified")) or len(product["ingredients"]) > 1:
                        product["combination_product"] = True
                    if _truth(row.get("brand_mapping_verified")) and row.get("brand_name"):
                        if row["brand_name"] not in product["brand_names"]:
                            product["brand_names"].append(row["brand_name"])
        for sequence, structure in enumerate(sorted(self.structures.values(), key=lambda item: item["structure_id"]), start=1):
            if not structure.get("display_name"):
                structure["display_name"] = f"Chemical identity unavailable \u2014 Dataset Structure {sequence:03d}"
            profile = self.catalog.by_id.get(structure.get("model_profile_id") or "")
            structure["model_compatible"] = bool(profile and structure["model_profile_exact_match"])
            if not structure["model_compatible"]:
                structure["compatibility_reason"] = "No exact stereochemistry-preserving model profile exists for this structure."

    def _product_item(self, product: dict[str, Any]) -> dict[str, Any]:
        structure_ids = sorted(set(product["structure_ids"]))
        unique_profiles = {self.structures[sid].get("model_profile_id") for sid in structure_ids}
        unique_profiles.discard(None)
        profile_id = next(iter(unique_profiles)) if len(unique_profiles) == 1 else None
        structure = self.structures[structure_ids[0]] if len(structure_ids) == 1 else None
        compatible = bool(structure and structure.get("model_profile_exact_match") and not product["combination_product"] and profile_id)
        reason = None
        if product["combination_product"]:
            reason = "Combination product has multiple ingredients; the model accepts one exact dataset structure per drug."
        elif not profile_id:
            reason = "Product does not resolve to one exact dataset model profile."
        elif not compatible:
            reason = "Exact profile is unavailable or the product does not resolve to one structure."
        return {**product, "model_profile_id": profile_id, "model_compatible": compatible,
                "model_profile_exact_match": bool(profile_id), "compatibility_reason": reason,
                "smiles": structure.get("smiles") if structure else None,
                "verification_status": "verified_product"}

    def detail(self, identity_id: str) -> dict[str, Any] | None:
        if identity_id.startswith("structure:"):
            return self.structures.get(identity_id.removeprefix("structure:"))
        if identity_id.startswith("product:"):
            product = self.products.get(identity_id)
            return self._product_item(product) if product else None
        if identity_id.startswith("medicine:") and self.medicine_store:
            try:
                record = self.medicine_store.export_record(int(identity_id.split(":", 1)[1]))
            except ValueError:
                return None
            if not record:
                return None
            smiles = record.get("isomeric_smiles") or record.get("canonical_smiles")
            profile = None
            exact = False
            if smiles:
                try:
                    key = canonicalize_smiles(smiles)
                    profile = self.catalog.by_canonical.get(key)
                    exact = bool(profile and canonicalize_smiles(profile.smiles) == key)
                except ValueError:
                    pass
            ingredients = [entry.get("name") for entry in record.get("ingredients", []) if entry.get("name")]
            combination = len(set(ingredients)) > 1
            verified_product = (record.get("verification_status") == "verified"
                                and record.get("rxnorm_tty") in {"SCD", "SBD", "SCDF", "SBDF"})
            return {**record, "identity_id": identity_id, "kind": "product", "canonical_name": record["generic_name"],
                    "brand_names": [record["brand_name"]] if record.get("brand_name") else [],
                    "model_profile_id": profile.drug_id if exact and profile else None,
                    "model_profile_exact_match": exact, "model_compatible": bool(exact and not combination and verified_product),
                    "combination_product": combination,
                    "compatibility_reason": ("Combination product cannot be resolved as one model structure." if combination else
                                              "Medicine record is not a verified RxNorm product concept." if not verified_product else
                                              "No exact model profile exists for this product structure." if not exact else None),
                    "product_relationship": {"rxcui": record.get("rxnorm_rxcui"), "tty": record.get("rxnorm_tty"), "ingredients": ingredients},
                    "verification_status": "verified_product" if record.get("verification_status") == "verified" else record.get("verification_status"),
                    "medicine_label": "Verified medicine/product"}
        return None

    def search(self, mode: str, query: str = "", limit: int = 25, offset: int = 0) -> dict[str, Any]:
        term = _norm(query)
        if mode == "salt":
            items = []
            for structure in self.structures.values():
                fields = [structure.get("display_name"), structure.get("canonical_name"), structure.get("iupac_name"),
                          *structure["synonyms"], structure["structure_id"], structure.get("smiles")]
                if not term or any(term in _norm(str(field)) for field in fields if field):
                    items.append(structure)
            # Sort the complete filtered set before slicing pages: human-readable
            # PubChem names, then full systematic names, then unresolved labels.
            def salt_sort_key(item: dict[str, Any]) -> tuple[int, str, str]:
                if not item.get("pubchem_resolved"):
                    group = 2
                elif item.get("name_type") in {"common_generic", "pubchem_title"}:
                    group = 0
                else:
                    group = 1
                return group, (item.get("display_name") or "").casefold(), item["structure_id"]

            items.sort(key=salt_sort_key)
        elif mode == "medicine":
            items = []
            for structure in self.structures.values():
                if not structure.get("canonical_name"):
                    continue
                if not term or term in _norm(structure["canonical_name"]) or any(term in _norm(x) for x in structure["synonyms"]):
                    items.append({**structure, "display_name": structure["canonical_name"],
                                  "display_name_source": "PubChem IUPACName", "name_type": "iupac_name",
                                  "medicine_label": "Chemical identity verified — product mapping unavailable",
                                  "product_relationship": None, "brand_names": [], "strength": None, "dosage_form": None})
            for product in self.products.values():
                item = self._product_item(product)
                fields = [item.get("canonical_name"), *item.get("brand_names", []), *item.get("ingredients", [])]
                if not term or any(term in _norm(str(field)) for field in fields if field):
                    item["medicine_label"] = "Verified medicine/product"
                    item["product_relationship"] = {"rxcui": item["product_rxcui"], "tty": item.get("product_tty"), "ingredients": item["ingredients"]}
                    items.append(item)
            if self.medicine_store:
                local = self.medicine_store.search(query, limit=100, offset=0)["items"]
                existing = {item["identity_id"] for item in items}
                existing_rxcuis = {str(item.get("product_rxcui")) for item in items}
                for record in local:
                    iid = f"medicine:{record['medicine_id']}"
                    if (iid in existing or record.get("verification_status") != "verified"
                            or record.get("rxnorm_tty") not in {"SCD", "SBD", "SCDF", "SBDF"}
                            or str(record.get("rxnorm_rxcui")) in existing_rxcuis):
                        continue
                    canonical_smiles = record.get("isomeric_smiles") or record.get("canonical_smiles")
                    profile = None
                    if canonical_smiles:
                        try:
                            profile = self.catalog.by_canonical.get(canonicalize_smiles(canonical_smiles))
                        except ValueError:
                            pass
                    ingredients = [entry.get("name") for entry in record.get("ingredients", []) if entry.get("name")]
                    combination = len(set(ingredients)) > 1
                    items.append({**record, "identity_id": iid, "kind": "product", "canonical_name": record["generic_name"],
                                  "brand_names": [record["brand_name"]] if record.get("brand_name") else [],
                                  "model_profile_id": profile.drug_id if profile else None,
                                  "model_profile_exact_match": bool(profile), "model_compatible": bool(profile and not combination),
                                  "combination_product": combination,
                                  "compatibility_reason": ("Combination product cannot be resolved as one model structure." if combination else
                                                            "No exact model profile exists for this product structure." if not profile else None),
                                  "verification_status": "verified_product", "medicine_label": "Verified medicine/product"})
            items.sort(key=lambda item: ((item.get("canonical_name") or "").casefold(), item["identity_id"]))
        else:
            raise ValueError("mode must be 'medicine' or 'salt'")
        return {"items": items[offset:offset + limit], "total": len(items), "limit": limit, "offset": offset,
                "has_more": offset + limit < len(items), "mode": mode, "source": "local dataset audit and medicine SQLite catalogue"}

    def compatibility(self, identity_a: str, identity_b: str) -> dict[str, Any]:
        a, b = self.detail(identity_a), self.detail(identity_b)
        if not a or not b:
            return {"compatible": False, "reason": "Selected identity was not found in the local catalogue."}
        if not a.get("model_compatible") or not b.get("model_compatible"):
            return {"compatible": False, "reason": "One or both identities are unsupported by the exact model profiles.",
                    "drug_a": a, "drug_b": b}
        if a.get("model_profile_id") == b.get("model_profile_id"):
            return {"compatible": False, "reason": "Choose two different chemical structures."}
        return {"compatible": True, "reason": "Both identities resolve to distinct exact model profiles; missing pharmacology values are handled by the fitted adapter.",
                "drug_a": a, "drug_b": b}

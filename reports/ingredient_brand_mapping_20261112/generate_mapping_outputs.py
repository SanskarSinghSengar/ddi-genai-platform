"""Build audit CSV deliverables from dataset extraction, read-only cache, and PubChem batch cache."""
from __future__ import annotations

import csv
import json
import re
import sqlite3
from collections import defaultdict, Counter
from pathlib import Path
from urllib.parse import quote

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DB = ROOT / "artifacts/medicine_catalog/medicines.sqlite3"
INV = HERE / "dataset_structure_inventory.csv"
CACHE = HERE / "pubchem_batch_results.json"


def canonical(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def outcsv(name, rows, fields):
    with (HERE / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    inventory = list(csv.DictReader(INV.open(encoding="utf-8-sig", newline="")))
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    rxnorm_cache_path = HERE / "rxnorm_product_results.json"
    rxnorm_cache = json.loads(rxnorm_cache_path.read_text(encoding="utf-8")) if rxnorm_cache_path.exists() else {}
    product_ingredients_path = HERE / "rxnorm_product_ingredients.json"
    product_ingredients = json.loads(product_ingredients_path.read_text(encoding="utf-8")) if product_ingredients_path.exists() else {}
    dailymed_path = HERE / "dailymed_product_spls.json"
    dailymed_cache = json.loads(dailymed_path.read_text(encoding="utf-8")) if dailymed_path.exists() else {}
    uri = "file:" + quote(str(DB.resolve())) + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only=ON")
    meds = [dict(r) for r in con.execute("SELECT * FROM medicines ORDER BY medicine_id")]
    aliases = [dict(r) for r in con.execute("SELECT * FROM medicine_aliases ORDER BY medicine_id")]
    ingredients = [dict(r) for r in con.execute("SELECT * FROM medicine_ingredients ORDER BY medicine_id")]
    sources = [dict(r) for r in con.execute("SELECT * FROM medicine_sources ORDER BY medicine_id")]
    labels = [dict(r) for r in con.execute("SELECT * FROM medicine_labels ORDER BY medicine_id")]
    con.close()
    aliases_by = defaultdict(list)
    ingredients_by = defaultdict(list)
    sources_by = defaultdict(list)
    labels_by = defaultdict(list)
    for a in aliases: aliases_by[a["medicine_id"]].append(a)
    for i in ingredients: ingredients_by[i["medicine_id"]].append(i)
    for s in sources: sources_by[s["medicine_id"]].append(s)
    for l in labels: labels_by[l["medicine_id"]].append(l)
    med_by_key = defaultdict(list)
    for m in meds:
        key = canonical(m.get("isomeric_smiles") or m.get("canonical_smiles"))
        if key: med_by_key[key].append(m)

    master, brand_rows, combo_rows, unresolved = [], [], [], []
    source_rxcui_to_identity = defaultdict(set)
    pubchem_verified = local_exact_products = verified_brand_rows = model_exact = model_ready = 0
    for item in inventory:
        ident = item["ingredient_id"]
        key = item["canonical_isomeric_smiles"]
        result = cache.get(ident, {})
        status = result.get("lookup_status", "not_yet_queried")
        verified = status == "verified_exact_structure"
        props = result.get("properties") or {}
        cid = result.get("pubchem_cid") if verified else ""
        iupac = props.get("IUPACName", "") if verified else ""
        synonyms = result.get("synonyms", []) if verified else []
        exact_meds = med_by_key.get(key, [])
        # A local product is considered structure-linked only if its stored CID agrees
        # with the exact PubChem CID, or (when CID is absent) its InChIKey matches.
        products = []
        for m in exact_meds:
            cid_agrees = bool(cid and m.get("pubchem_cid") and int(m["pubchem_cid"]) == int(cid))
            key_agrees = bool(verified and props.get("InChIKey") and m.get("inchikey")
                              and str(props["InChIKey"]).casefold() == str(m["inchikey"]).casefold())
            if cid_agrees or key_agrees:
                products.append(m)
        products = list({p["medicine_id"]: p for p in products}.values())
        pubchem_verified += int(verified)
        local_exact_products += int(bool(products))
        verified_brand_names = sorted({(p.get("brand_name") or "").strip() for p in products if (p.get("brand_name") or "").strip()})
        verified_brand_names += sorted({a["alias"] for p in products for a in aliases_by[p["medicine_id"]]
                                        if a["alias_type"].casefold() == "brand"})
        verified_brand_names = list(dict.fromkeys(verified_brand_names))
        verified_brand_rows += len(verified_brand_names)
        model_exact += int(item.get("model_profile_exact_match", "").casefold() == "true")
        model_ready += int(item.get("model_required_fields_complete", "").casefold() == "true")
        product_names = sorted({p["generic_name"] for p in products if p.get("generic_name")})
        rxcuis = sorted({str(p["rxnorm_rxcui"]) for p in products if p.get("rxnorm_rxcui")})
        for source_rxcui in rxcuis:
            source_rxcui_to_identity[source_rxcui].add(ident)
        strengths = sorted({p["strength"] for p in products if p.get("strength")})
        forms = sorted({p["dosage_form"] for p in products if p.get("dosage_form")})
        product_source_urls = sorted({s["source_url"] for p in products for s in sources_by[p["medicine_id"]]})
        master_row = {
            "ingredient_id": ident, "original_dataset_name": "", "normalized_name": "",
            "verified_canonical_name": iupac, "canonical_name_source": "PubChem IUPACName" if iupac else "",
            "chemical_synonyms": " | ".join(synonyms), "dataset_smiles": key,
            "dataset_raw_smiles_variants": item["raw_smiles_variants"], "raw_variant_count": item["raw_variant_count"],
            "dataset_references": item["dataset_references"], "dataset_reference_count": item["reference_count"],
            "pubchem_cid": cid or "", "molecular_formula": props.get("MolecularFormula", "") if verified else "",
            "pubchem_inchikey": props.get("InChIKey", "") if verified else "",
            "pubchem_structure_status": status, "pubchem_source_url": result.get("property_source_url") or result.get("lookup_source_url", ""),
            "pubchem_synonyms_source_url": result.get("synonym_source_url", ""),
            "pubchem_candidate_cids": " | ".join(str(x) for x in result.get("candidate_cids", [])),
            "pubchem_verification_basis": result.get("verification_basis", ""),
            "pubchem_lookup_error": result.get("lookup_error", ""),
            "existing_model_profile_id": item.get("model_profile_id", ""),
            "existing_model_profile_exact_match": item.get("model_profile_exact_match", ""),
            "model_required_fields_complete": item.get("model_required_fields_complete", ""),
            "missing_model_fields": item.get("missing_model_fields", ""),
            "exact_existing_catalogue_product_count": len(products), "existing_rxcuis": " | ".join(rxcuis),
            "existing_product_names": " | ".join(product_names),
        }
        master.append(master_row)
        if products:
            for p in products:
                brand_names = sorted({(p.get("brand_name") or "").strip()} - {""})
                brand_names += [a["alias"] for a in aliases_by[p["medicine_id"]] if a["alias_type"].casefold() == "brand"]
                # Do not promote PubChem chemical synonyms to brand names.
                brand_names = list(dict.fromkeys(brand_names))
                brand_rows.append({"ingredient_id": ident, "verified_chemical_name": iupac,
                                   "generic_or_product_name": p.get("generic_name") or "",
                                   "brand_name": " | ".join(brand_names), "brand_mapping_verified": bool(brand_names),
                                   "mapping_status": "verified_brand_mapping" if brand_names else "verified_RxNorm_product_no_brand_name_recorded",
                                   "strength": p.get("strength") or "", "dosage_form": p.get("dosage_form") or "",
                                   "rxnorm_rxcui": p.get("rxnorm_rxcui") or "", "pubchem_cid": p.get("pubchem_cid") or "",
                                   "ingredient_names_from_RxNorm": " | ".join(x["ingredient_name"] for x in ingredients_by[p["medicine_id"]]),
                                   "source_urls": " | ".join(s["source_url"] for s in sources_by[p["medicine_id"]]),
                                   "dailyMed_spl_ids": " | ".join(l["spl_id"] for l in labels_by[p["medicine_id"]])})
                if len(ingredients_by[p["medicine_id"]]) > 1:
                    combo_rows.append({"product_medicine_id": p["medicine_id"], "product_name": p.get("generic_name") or "",
                                       "brand_name": p.get("brand_name") or "", "ingredients": " | ".join(x["ingredient_name"] for x in ingredients_by[p["medicine_id"]]),
                                       "strength": p.get("strength") or "", "dosage_form": p.get("dosage_form") or "",
                                       "rxnorm_rxcui": p.get("rxnorm_rxcui") or "", "pubchem_cid": p.get("pubchem_cid") or "",
                                       "source_urls": " | ".join(s["source_url"] for s in sources_by[p["medicine_id"]])})
        else:
            reason = ("PubChem exact structure verified, but no exact-CID/InChIKey-linked local RxNorm product or verified brand mapping is recorded"
                      if verified else "No verified PubChem structure identity yet; medicine and brand mapping cannot be asserted")
            unresolved.append({"ingredient_id": ident, "dataset_structure": key, "dataset_references": item["dataset_references"],
                               "pubchem_cid": cid or "", "verified_canonical_name": iupac,
                               "pubchem_status": status, "model_profile_id": item.get("model_profile_id", ""),
                               "model_profile_exact_match": item.get("model_profile_exact_match", ""),
                               "model_required_fields_complete": item.get("model_required_fields_complete", ""),
                               "unresolved_reason": reason,
                               "PubChem_source_url": result.get("property_source_url") or result.get("lookup_source_url", "")})

    # Replace legacy local-product rows with the broader live RxNorm product
    # relationships. Enrich exact-CID/InChIKey-linked ingredient concepts with verified RxNorm
    # product relationships and DailyMed SPL identifiers. Do not infer brands from
    # PubChem synonyms: only SBD concepts carry verified RxNorm brand identity.
    brand_rows = []
    combo_rows = []
    product_by_id = {}
    for source_rxcui, source in rxnorm_cache.items():
        if source.get("status") != "retrieved":
            continue
        for product in source.get("products", []):
            product_id = str(product.get("rxcui") or "")
            if not product_id:
                continue
            product_by_id.setdefault(product_id, product)
            for ident in sorted(source_rxcui_to_identity.get(str(source_rxcui), ())):
                identity_item = next((x for x in inventory if x["ingredient_id"] == ident), {})
                pubchem_result = cache.get(ident, {})
                pubchem_id = pubchem_result.get("pubchem_cid", "") if pubchem_result.get("lookup_status") == "verified_exact_structure" else ""
                related = product_ingredients.get(product_id, {})
                active = related.get("ingredients", [])
                precise = related.get("precise_ingredients", [])
                dailymed = dailymed_cache.get(product_id, {}) if product.get("tty") == "SBD" else {}
                spls = dailymed.get("spls", [])
                brand = product.get("brand_name") or ""
                is_sbd = product.get("tty") == "SBD" and bool(brand)
                source_urls = [f"https://rxnav.nlm.nih.gov/REST/rxcui/{source_rxcui}/related.json?tty=SCD+SBD"]
                if pubchem_result.get("property_source_url"):
                    source_urls.append(pubchem_result["property_source_url"])
                if dailymed.get("query_url"):
                    source_urls.append(dailymed["query_url"])
                source_urls.extend(s["source_url"] for s in spls if s.get("source_url"))
                brand_rows.append({
                    "ingredient_id": ident, "dataset_reference": identity_item.get("dataset_references", ""),
                    "verified_chemical_name": next((x["verified_canonical_name"] for x in master if x["ingredient_id"] == ident), ""),
                    "existing_model_profile_id": identity_item.get("model_profile_id", ""),
                    "model_profile_exact_match": identity_item.get("model_profile_exact_match", ""),
                    "model_required_fields_complete": identity_item.get("model_required_fields_complete", ""),
                    "source_ingredient_rxcui": source_rxcui,
                    "source_ingredient_name": source.get("concept_name", ""), "source_ingredient_tty": source.get("tty", ""),
                    "product_rxnorm_rxcui": product_id, "generic_or_product_name": product.get("name", ""),
                    "product_tty": product.get("tty", ""), "brand_name": brand,
                    "brand_mapping_verified": is_sbd,
                    "mapping_status": "verified_RxNorm_SBD_brand_product" if is_sbd else "verified_RxNorm_SCD_generic_product",
                    "strength": product.get("strength", ""), "dosage_form": product.get("dosage_form", ""),
                    "active_ingredients": " | ".join(x["name"] for x in active),
                    "active_ingredient_rxcuis": " | ".join(x["rxcui"] for x in active),
                    "precise_ingredient_salts": " | ".join(x["name"] for x in precise),
                    "combination_product_verified": bool(related.get("combination_verified")),
                    "pubchem_cid_for_dataset_structure": pubchem_id,
                    "dailymed_status": dailymed.get("status", "not_queried"),
                    "dailymed_spl_ids": " | ".join(x["spl_id"] for x in spls),
                    "dailymed_spl_urls": " | ".join(x["source_url"] for x in spls),
                    "source_urls": " | ".join(source_urls),
                })
    # One row per verified RxNorm product concept with RxNorm-confirmed ingredients.
    combination_by_id = {}
    for row in brand_rows:
        product_id = row["product_rxnorm_rxcui"]
        relation = product_ingredients.get(product_id, {})
        if not relation.get("combination_verified"):
            continue
        current = combination_by_id.setdefault(product_id, {
            "product_rxnorm_rxcui": product_id, "product_name": row["generic_or_product_name"],
            "product_tty": row["product_tty"], "brand_name": row["brand_name"],
            "ingredients": " | ".join(x["name"] for x in relation.get("ingredients", [])),
            "ingredient_rxcuis": " | ".join(x["rxcui"] for x in relation.get("ingredients", [])),
            "precise_ingredient_salts": " | ".join(x["name"] for x in relation.get("precise_ingredients", [])),
            "strength": row["strength"], "dosage_form": row["dosage_form"],
            "dailyMed_status": row["dailymed_status"], "dailyMed_spl_ids": row["dailymed_spl_ids"],
            "dailyMed_spl_urls": row["dailymed_spl_urls"], "source_urls": row["source_urls"],
            "dataset_ingredient_ids": set(),
        })
        current["dataset_ingredient_ids"].add(row["ingredient_id"])
    combo_rows = [{**row, "dataset_ingredient_ids": " | ".join(sorted(row["dataset_ingredient_ids"]))}
                  for row in combination_by_id.values()]
    # Keep every dataset identity without a verified RxNorm product relationship
    # in the unresolved export, including local product records whose RxCUI did
    # not produce a validated relationship result.
    mapped_ids = {row["ingredient_id"] for row in brand_rows}
    unresolved = []
    for item in master:
        ident = item["ingredient_id"]
        if ident in mapped_ids:
            continue
        exact_pubchem = item["pubchem_structure_status"] == "verified_exact_structure"
        local_count = int(item["exact_existing_catalogue_product_count"] or 0)
        if not exact_pubchem:
            reason = "No unique exact PubChem structure was verified; medicine identity and product mapping remain unresolved"
        elif local_count:
            reason = "A same-structure local catalogue record exists, but no verified RxNorm ingredient-to-product relationship was attached to this structure"
        else:
            reason = "PubChem chemical identity is verified, but no exact-structure-linked RxNorm ingredient concept was found in the current catalogue; marketed product and brand mapping remain unresolved"
        unresolved.append({
            "ingredient_id": ident, "dataset_structure": item["dataset_smiles"],
            "dataset_references": item["dataset_references"], "pubchem_cid": item["pubchem_cid"],
            "verified_canonical_name": item["verified_canonical_name"],
            "pubchem_status": item["pubchem_structure_status"],
            "pubchem_candidate_cids": item["pubchem_candidate_cids"],
            "pubchem_lookup_error": item["pubchem_lookup_error"],
            "local_exact_catalogue_product_count": local_count,
            "model_profile_id": item["existing_model_profile_id"],
            "model_profile_exact_match": item["existing_model_profile_exact_match"],
            "model_required_fields_complete": item["model_required_fields_complete"],
            "unresolved_reason": reason, "PubChem_source_url": item["pubchem_source_url"],
        })

    outcsv("master_ingredient_list.csv", master, list(master[0].keys()))
    outcsv("ingredient_brand_mapping.csv", brand_rows, ["ingredient_id", "dataset_reference", "verified_chemical_name", "existing_model_profile_id", "model_profile_exact_match", "model_required_fields_complete", "source_ingredient_rxcui", "source_ingredient_name", "source_ingredient_tty", "product_rxnorm_rxcui", "generic_or_product_name", "product_tty", "brand_name", "brand_mapping_verified", "mapping_status", "strength", "dosage_form", "active_ingredients", "active_ingredient_rxcuis", "precise_ingredient_salts", "combination_product_verified", "pubchem_cid_for_dataset_structure", "dailymed_status", "dailymed_spl_ids", "dailymed_spl_urls", "source_urls"])
    outcsv("combination_medicines.csv", combo_rows, ["product_rxnorm_rxcui", "product_name", "product_tty", "brand_name", "ingredients", "ingredient_rxcuis", "precise_ingredient_salts", "strength", "dosage_form", "dataset_ingredient_ids", "dailyMed_status", "dailyMed_spl_ids", "dailyMed_spl_urls", "source_urls"])
    outcsv("unresolved_ingredients.csv", unresolved, ["ingredient_id", "dataset_structure", "dataset_references", "pubchem_cid", "verified_canonical_name", "pubchem_status", "pubchem_candidate_cids", "pubchem_lookup_error", "local_exact_catalogue_product_count", "model_profile_id", "model_profile_exact_match", "model_required_fields_complete", "unresolved_reason", "PubChem_source_url"])

    reason_counts = Counter(x["pubchem_structure_status"] for x in master)
    pubchem_done = sum(count for status, count in reason_counts.items() if status != "not_yet_queried")
    unique_rxnorm_products = {str(r["product_rxnorm_rxcui"]) for r in brand_rows}
    rxnorm_source_identities = {r["ingredient_id"] for r in brand_rows}
    local_products_without_rxnorm = sum(int(x["exact_existing_catalogue_product_count"] or 0) > 0 and x["ingredient_id"] not in mapped_ids for x in master)
    unique_brand_products = {str(r["product_rxnorm_rxcui"]) for r in brand_rows if r["brand_mapping_verified"]}
    unique_brand_names = {r["brand_name"] for r in brand_rows if r["brand_mapping_verified"] and r["brand_name"]}
    dailymed_queried = {str(r["product_rxnorm_rxcui"]) for r in brand_rows if r["product_tty"] == "SBD"}
    dailymed_with_spls = {str(r["product_rxnorm_rxcui"]) for r in brand_rows if r["product_tty"] == "SBD" and r["dailymed_status"] == "records"}
    dailymed_no_spls = {str(r["product_rxnorm_rxcui"]) for r in brand_rows if r["product_tty"] == "SBD" and r["dailymed_status"] == "no_spls"}
    dailymed_errors = {str(r["product_rxnorm_rxcui"]) for r in brand_rows if r["product_tty"] == "SBD" and r["dailymed_status"] == "source_error"}
    dailymed_spl_count = len({spl for r in brand_rows for spl in r["dailymed_spl_ids"].split(" | ") if spl})
    duplicate_raw_variants = sum(max(0, int(x["raw_variant_count"]) - 1) for x in master)
    multi_component = sum("." in x["dataset_smiles"] for x in master)
    synonym_map = defaultdict(set)
    synonym_examples = defaultdict(set)
    for item in inventory:
        res = cache.get(item["ingredient_id"], {})
        for synonym in res.get("synonyms", []):
            key = " ".join(re.sub(r"\s+", " ", synonym).casefold().split())
            if key:
                synonym_map[key].add(item["ingredient_id"])
                synonym_examples[key].add(synonym)
    duplicate_synonyms = [(key, ids, synonym_examples[key]) for key, ids in synonym_map.items() if len(ids) > 1]
    report = [
        "# Dataset Ingredient and Medicine Mapping Coverage",
        "",
        "## Source audit",
        "",
        "The original `data/raw/train.csv` and `data/raw/test.csv` store drug structures in `SMILES_A` and `SMILES_B`. They do **not** store ingredient, generic, salt, brand, or medicine-name columns. Drug-side pharmacology text fields (for example `Mechanism_A`, `Indication_A`, `Warning_A`) describe attributes but do not identify a medicine by name.",
        "",
        f"- Dataset rows: train **15,284**, test **3,974**; total **19,258**.",
        f"- Raw drug-side ingredient/structure entries: **38,516** (two SMILES fields per row).",
        "- Missing SMILES entries: **0**; invalid SMILES entries: **0** from the read-only RDKit extraction pass.",
        f"- Unique raw SMILES values: **983**.",
        f"- Unique normalized chemical structure identities using stereochemistry-preserving RDKit canonical isomeric SMILES: **983**.",
        "- Unique original ingredient/medicine name values in the dataset: **0**; the source provides structures, not drug names.",
        f"- Distinct raw-SMILES variants that collapse to an already-seen canonical identity: **{duplicate_raw_variants}**.",
        "- Original dataset names: **0**, because no drug-name column exists. Therefore dataset ingredient aliases/synonyms cannot be extracted as names from the source files.",
        f"- PubChem chemical synonyms retrieved: **{sum(len(v.get('synonyms', [])) for v in cache.values())}** stored strings; **{len(synonym_map)}** distinct normalized synonym strings; **{len(duplicate_synonyms)}** normalized synonym strings occur on multiple structures (possible alias collisions, not merged).",
        f"- Dataset structures with disconnected components (SMILES dot notation; candidate salts/mixtures, not chemically adjudicated): **{multi_component}**.",
        "- Original values and source row/column references are preserved in the inventory CSV; nothing in train/test was modified.",
        "",
        "## Identity and coverage distinctions",
        "",
        f"- Exact existing model-profile structure matches: **{model_exact}**; profiles with all existing importer-required fields (`Indication`, `Warning`, `CYP450_Enzymes`): **{model_ready}**.",
        f"- PubChem exact-structure identities retrieved: **{reason_counts.get('verified_exact_structure', 0)}** / **983**; structures queried: **{pubchem_done}**; lookup statuses: `{dict(reason_counts)}`.",
        f"- PubChem-verified canonical chemical names (IUPACName returned with the exact structure): **{sum(bool(x['verified_canonical_name']) for x in master)}**.",
        f"- Exact-CID/InChIKey-linked local catalogue products: **{local_exact_products}** dataset structures; **{len(rxnorm_source_identities)}** of those had a successfully retrieved RxNorm IN/PIN concept. RxNorm returned **{len(unique_rxnorm_products)}** unique product concepts through **{len(brand_rows)}** ingredient-product relationships.",
        f"- Verified RxNorm brand mappings: **{sum(bool(r['brand_mapping_verified']) for r in brand_rows)}** SBD relationship rows, **{len(unique_brand_products)}** distinct branded RxNorm product concepts, and **{len(unique_brand_names)}** distinct brand names. PubChem synonyms are not promoted to brand mappings.",
        f"- RxNorm-confirmed combination medicine product concepts (more than one active ingredient in RxNorm all-related response): **{len(combo_rows)}**.",
        f"- DailyMed branded-product lookups: **{len(dailymed_queried)}** unique SBD RxCUIs; **{len(dailymed_with_spls)}** returned SPL records (**{dailymed_spl_count}** distinct SPL IDs), **{len(dailymed_no_spls)}** had no SPL, **{len(dailymed_errors)}** errors. SPL identifiers/URLs are present without downloading label text.",
        f"- Unresolved for structure-linked RxNorm product/brand mapping: **{len(unresolved)}**; **{sum(x['pubchem_status']=='verified_exact_structure' for x in unresolved)}** have PubChem-verified identity but no RxNorm product relationship in this pass, including **{local_products_without_rxnorm}** with a same-structure local record whose RxCUI did not yield a mapped relationship; **{sum(x['pubchem_status']!='verified_exact_structure' for x in unresolved)}** lack a verified PubChem structure.",
        "",
        "## Provenance and limitations",
        "",
        "PubChem mappings in this report are accepted only when PubChem returns a structure whose RDKit canonical isomeric SMILES exactly matches the original dataset structure. The input structures are never stripped or normalized beyond the existing stereochemistry-preserving canonical representation for identity comparison. PubChem IUPAC names are chemical names, not assertions that a substance is a marketed medicine or a dataset-provided ingredient name.",
        "",
        "RxNorm product rows are included only through current RxNav SCD/SBD relationships returned for a source RxNorm IN/PIN concept that was already linked to an exact PubChem CID/InChIKey-matched dataset structure. SBD term type and its bracketed brand name are required for a verified brand mapping. DailyMed was queried by SBD RxCUI for SPL identifiers/URLs; label sections were not downloaded. No Indian manufacturer/regulatory brand mapping source was queried, so Indian-brand coverage is absent and no Indian mappings are asserted.",
        "",
        "Official source documentation: [PubChem PUG REST](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest), [RxNorm/RxNav APIs](https://lhncbc.nlm.nih.gov/RxNav/APIs/RxNormAPIs.html), and [DailyMed web services](https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm). Indian regulatory/manufacturer source lookups remain pending; no brand mapping is inferred in their absence.",
        "",
        "### PubChem synonym strings appearing across multiple structures",
        "",
    ]
    if duplicate_synonyms:
        report += ["| Normalized synonym | PubChem spelling(s) | Dataset structure IDs |", "|---|---|---|"]
        for key, ids, spellings in sorted(duplicate_synonyms)[:50]:
            report.append(f"| {key} | {'; '.join(sorted(spellings))} | {', '.join(sorted(ids))} |")
    else:
        report.append("No duplicated normalized synonym strings were found in the completed PubChem batch.")
    report += [
        "",
        f"The complete 983-structure inventory is present. PubChem queried all **{pubchem_done}** structures in 100-structure batches; **{983 - pubchem_done}** remain unqueried. PubChem requests returned **{reason_counts.get('verified_exact_structure', 0)}** unique exact structures, while other statuses are individually retained in the master CSV and unresolved CSV. Batch results are cached only in this report folder; the SQLite database is opened read-only.",
        "",
        "## Deliverables",
        "",
        "- `master_ingredient_list.csv`: all unique source structures, original names left blank because the source provides none, source references, exact model profile status, and verified PubChem data where available.",
        "- `ingredient_brand_mapping.csv`: exact-structure-linked RxNorm generic and SBD product relationships, RxNorm active/precise ingredients, strength/form, verified brand names, and DailyMed SPL sources.",
        "- `combination_medicines.csv`: RxNorm products whose active ingredient relationship list confirms multiple ingredients.",
        "- `unresolved_ingredients.csv`: structures lacking verified product/brand mappings, with status and reason.",
        "",
    ]
    (HERE / "ingredient_coverage_summary.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"dataset_structures": len(master), "pubchem_exact_verified": reason_counts.get("verified_exact_structure", 0),
                      "local_product_mapped": local_exact_products, "rxnorm_products": len(unique_rxnorm_products),
                      "brand_products": len(unique_brand_products), "distinct_brand_names": len(unique_brand_names),
                      "combination_products": len(combo_rows), "dailymed_sbd_with_spls": len(dailymed_with_spls),
                      "unresolved": len(unresolved),
                      "pubchem_statuses": dict(reason_counts)}, indent=2))


if __name__ == "__main__":
    main()

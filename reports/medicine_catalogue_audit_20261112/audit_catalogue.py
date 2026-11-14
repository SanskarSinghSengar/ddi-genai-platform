#!/usr/bin/env python3
"""Read-only audit of the local medicine catalogue and model-profile matching."""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from rdkit import Chem
from rdkit.Chem import inchi

from ddi_platform.application.catalog import DRUG_TEXT_FIELDS, DrugCatalog, canonicalize_smiles

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "artifacts/medicine_catalog/medicines.sqlite3"
OUT = Path(__file__).resolve().parent
DATA = [ROOT / "data/raw/train.csv", ROOT / "data/raw/test.csv"]
REQUIRED = ("Indication", "Warning", "CYP450_Enzymes")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(value: str | None) -> str:
    return " ".join((value or "").casefold().split())


def valid_smiles(smiles: str | None):
    if not (smiles or "").strip():
        return None, "missing"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, "invalid"
    return mol, "valid"


def stringify(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    before_db = sha256(DB_PATH)
    catalog = DrugCatalog(DATA)
    uri = f"file:{quote(str(DB_PATH.resolve()))}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only=ON")
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    medicines = [dict(r) for r in con.execute("SELECT * FROM medicines ORDER BY medicine_id")]
    aliases = [dict(r) for r in con.execute("SELECT * FROM medicine_aliases ORDER BY alias COLLATE NOCASE, medicine_id")]
    ingredients = [dict(r) for r in con.execute("SELECT * FROM medicine_ingredients ORDER BY ingredient_name COLLATE NOCASE, medicine_id")]
    identifiers = [dict(r) for r in con.execute("SELECT * FROM medicine_identifiers ORDER BY namespace,identifier")]
    sources = [dict(r) for r in con.execute("SELECT * FROM medicine_sources ORDER BY medicine_id,source")]
    labels = [dict(r) for r in con.execute("SELECT * FROM medicine_labels ORDER BY medicine_id")]
    attempts = [dict(r) for r in con.execute("SELECT * FROM import_attempts ORDER BY attempt_id")]
    con.close()

    prof_by_key = catalog.by_canonical
    profile_inchi = {}
    profile_fragments = defaultdict(list)
    for key, profile in prof_by_key.items():
        mol, state = valid_smiles(profile.smiles)
        if mol is None:
            continue
        try:
            profile_inchi[inchi.MolToInchiKey(mol)] = profile
        except Exception:
            pass
        for frag in Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True):
            fk = Chem.MolToSmiles(frag, canonical=True, isomericSmiles=True)
            profile_fragments[fk].append(profile)

    aliases_by_mid = defaultdict(list)
    for a in aliases:
        aliases_by_mid[a["medicine_id"]].append(a)
    ingredients_by_mid = defaultdict(list)
    for item in ingredients:
        ingredients_by_mid[item["medicine_id"]].append(item)
    ids_by_mid = defaultdict(list)
    for item in identifiers:
        ids_by_mid[item["medicine_id"]].append(item)
    labels_by_mid = defaultdict(list)
    for item in labels:
        labels_by_mid[item["medicine_id"]].append(item)
    sources_by_mid = defaultdict(list)
    for item in sources:
        sources_by_mid[item["medicine_id"]].append(item)

    supported, unsupported, statuses = [], [], {}
    reason_counts = Counter()
    stored_supported_count = sum(bool(m["model_supported"]) for m in medicines)
    stored_recomputed_mismatch = []
    verified_pubchem = rxnorm_count = brand_field_count = brand_alias_count = 0
    both_form_count = either_form_count = missing_or_conflict = 0
    missing_identifier_rows = []
    structurally_valid = structurally_invalid = structurally_missing = 0
    exact_struct_match_count = exact_missing_fields_count = 0

    for m in medicines:
        mid = m["medicine_id"]
        smiles = m.get("isomeric_smiles") or m.get("canonical_smiles")
        mol, structure_state = valid_smiles(smiles)
        canonical = None
        if mol is None:
            if structure_state == "missing": structurally_missing += 1
            else: structurally_invalid += 1
        else:
            structurally_valid += 1
            canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        profile = prof_by_key.get(canonical) if canonical else None
        missing_fields = []
        if profile:
            exact_struct_match_count += 1
            missing_fields = [f for f in REQUIRED if not (profile.fields.get(f) or "").strip()]
            if missing_fields:
                exact_missing_fields_count += 1
        is_supported = bool(profile and not missing_fields)
        pubchem_verified = bool(m["verification_status"] == "verified" and mol is not None)
        verified_pubchem += int(pubchem_verified)
        rxnorm_count += int(bool(m.get("rxnorm_rxcui")))
        brand_field_count += int(bool((m.get("brand_name") or "").strip()))
        brand_alias_count += int(any(a["alias_type"].casefold() == "brand" for a in aliases_by_mid[mid]))
        both_form_count += int(bool(m.get("strength") and m.get("dosage_form")))
        either_form_count += int(bool(m.get("strength") or m.get("dosage_form")))

        # Detect disagreement between denormalized columns and identifier table.
        id_values = defaultdict(set)
        for it in ids_by_mid[mid]:
            id_values[norm(it["namespace"])].add(norm(it["identifier"]))
        conflicts = []
        for namespace, column in (("pubchem", "pubchem_cid"), ("rxnorm", "rxnorm_rxcui"), ("dailymed", "dailymed_spl_id")):
            table_vals = id_values.get(namespace, set())
            col_val = norm(str(m.get(column) or ""))
            if len(table_vals) > 1 or (table_vals and col_val and col_val not in table_vals) or (table_vals and not col_val):
                conflicts.append(f"{namespace}: column={col_val or '<blank>'}; identifier_table={sorted(table_vals)}")
        missing = []
        if not m.get("pubchem_cid"): missing.append("PubChem CID")
        if not (m.get("isomeric_smiles") or m.get("canonical_smiles")): missing.append("SMILES")
        if not m.get("rxnorm_rxcui"): missing.append("RxNorm RxCUI")
        if m.get("verification_status") == "verified" and (not m.get("pubchem_cid") or not smiles):
            missing.append("verified record missing PubChem identifier/structure")
        if missing or conflicts:
            missing_or_conflict += 1
            missing_identifier_rows.append({"medicine_id": mid, "generic_name": m["generic_name"], "missing": "; ".join(missing), "conflicts": "; ".join(conflicts)})

        raw_canonical = ""
        if mol is not None:
            try: raw_canonical = canonicalize_smiles(smiles)
            except Exception: pass
        representation_note = ""
        if profile and smiles != profile.smiles:
            representation_note = "Raw SMILES differs from profile string; canonical isomeric structure matches under existing rule"

        reason = ""
        primary = ""
        if is_supported:
            primary = "Exact model profile; all required pharmacology fields present"
            reason = primary
        elif profile and missing_fields:
            primary = "Missing pharmacology fields"
            reason = "Exact structure match, but model profile is missing: " + ", ".join(missing_fields)
        elif mol is None:
            primary = "No exact structure match"
            reason = "PubChem structure " + ("is missing" if structure_state == "missing" else "failed RDKit parsing") + "; no exact model-profile match can be established"
        else:
            primary = "No exact structure match; missing local model profile"
            reason = "Valid structure, but no exact stereochemistry-preserving canonical SMILES match exists in the local model catalogue"
            # Diagnostic only: check if a distinct connected component would match a model profile.
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            fragment_matches = []
            for frag in frags:
                fk = Chem.MolToSmiles(frag, canonical=True, isomericSmiles=True)
                for p in profile_fragments.get(fk, []):
                    fragment_matches.append(p.drug_id)
            if fragment_matches:
                primary = "Salt/formulation mismatch; no exact whole-structure match"
                reason += "; diagnostic only: a component matches profile(s) " + ", ".join(sorted(set(fragment_matches))) + "; component stripping is not accepted for model support"
            else:
                try:
                    pub_key = inchi.MolToInchiKey(mol)
                    same_connectivity = [k for k, p in profile_inchi.items() if k[:14] == pub_key[:14]]
                    if same_connectivity:
                        primary = "Different molecular representation/stereochemistry"
                        reason += "; InChIKey connectivity prefix matches local profile(s) " + ", ".join(sorted({profile_inchi[k].drug_id for k in same_connectivity})) + " but exact stereochemistry-preserving match fails"
                except Exception:
                    pass
        if representation_note:
            reason += "; " + representation_note
        if is_supported:
            supported.append({
                "medicine_id": mid, "generic_name": m["generic_name"], "brand_name": m.get("brand_name") or "",
                "aliases": " | ".join(a["alias"] for a in aliases_by_mid[mid]),
                "ingredients": " | ".join(i["ingredient_name"] for i in ingredients_by_mid[mid]),
                "strength": m.get("strength") or "", "dosage_form": m.get("dosage_form") or "",
                "rxnorm_rxcui": m.get("rxnorm_rxcui") or "", "pubchem_cid": m.get("pubchem_cid") or "",
                "molecular_formula": m.get("molecular_formula") or "", "inchikey": m.get("inchikey") or "",
                "isomeric_smiles": m.get("isomeric_smiles") or "", "canonical_smiles": m.get("canonical_smiles") or "",
                "model_profile_id": profile.drug_id, "verification_status": m.get("verification_status") or "",
                "model_match_reason": m.get("model_match_reason") or "", "source_urls": " | ".join(s["source_url"] for s in sources_by_mid[mid]),
            })
        else:
            reason_counts[primary] += 1
            unsupported.append({
                "medicine_id": mid, "generic_name": m["generic_name"], "brand_name": m.get("brand_name") or "",
                "aliases": " | ".join(a["alias"] for a in aliases_by_mid[mid]),
                "ingredients": " | ".join(i["ingredient_name"] for i in ingredients_by_mid[mid]),
                "strength": m.get("strength") or "", "dosage_form": m.get("dosage_form") or "",
                "rxnorm_rxcui": m.get("rxnorm_rxcui") or "", "pubchem_cid": m.get("pubchem_cid") or "",
                "molecular_formula": m.get("molecular_formula") or "", "inchikey": m.get("inchikey") or "",
                "isomeric_smiles": m.get("isomeric_smiles") or "", "canonical_smiles": m.get("canonical_smiles") or "",
                "verification_status": m.get("verification_status") or "", "structure_validity": structure_state,
                "exact_structure_match": bool(profile), "model_profile_id": profile.drug_id if profile else "",
                "missing_required_pharmacology_fields": ", ".join(missing_fields), "failure_category": primary,
                "failure_reason": reason, "stored_model_supported": bool(m.get("model_supported")),
                "stored_model_match_reason": m.get("model_match_reason") or "",
                "source_urls": " | ".join(s["source_url"] for s in sources_by_mid[mid]),
            })
        statuses[mid] = (is_supported, profile.drug_id if profile else None, primary)
        if bool(m.get("model_supported")) != is_supported or (is_supported and m.get("model_profile_id") != profile.drug_id):
            stored_recomputed_mismatch.append({"medicine_id": mid, "generic_name": m["generic_name"], "stored_supported": bool(m.get("model_supported")), "recomputed_supported": is_supported, "stored_profile": m.get("model_profile_id") or "", "recomputed_profile": profile.drug_id if profile else ""})

    # Duplicate ingredients and aliases are reported conservatively by normalized exact text.
    ingredient_map = defaultdict(set)
    for item in ingredients:
        ingredient_map[norm(item["ingredient_name"])].add(item["medicine_id"])
    duplicate_ingredients = [(k, sorted(v)) for k, v in ingredient_map.items() if k and len(v) > 1]
    alias_map = defaultdict(lambda: defaultdict(set))
    for a in aliases:
        k = norm(a["alias"])
        if k: alias_map[k][a["alias"]].add(a["medicine_id"])
    duplicate_aliases = [(k, sorted({orig for orig in originals}), sorted(set().union(*originals.values()))) for k, originals in alias_map.items() if len(set().union(*originals.values())) > 1]
    # Product candidates: exact normalized generic+strength+form, never deduplicated here.
    product_map = defaultdict(list)
    for m in medicines:
        key = (norm(m.get("generic_name")), norm(m.get("strength")), norm(m.get("dosage_form")))
        if key[0]: product_map[key].append(m)
    possible_duplicate_products = [items for key, items in product_map.items() if len(items) > 1]

    daily_attempts = [a for a in attempts if "dailymed" in (a.get("error") or "").casefold()]
    daily_details = [m for m in medicines if "dailymed" in (m.get("verification_details") or "").casefold()]
    daily_sources = [s for s in sources if "dailymed" in s["source"].casefold()]
    daily_label_ids = {label["medicine_id"] for label in labels}

    # Stored identifier consistency: duplicated values across records are conflicts only for RxCUI,
    # while PubChem CID/InChIKey reuse is surfaced as possible duplicate structure.
    namespace_record_map = defaultdict(list)
    for m in medicines:
        for ns, col in (("RxNorm RxCUI", "rxnorm_rxcui"), ("PubChem CID", "pubchem_cid"), ("InChIKey", "inchikey")):
            value = norm(str(m.get(col) or ""))
            if value: namespace_record_map[(ns, value)].append(m)
    duplicate_rxcui = [(v, rows) for (ns, v), rows in namespace_record_map.items() if ns == "RxNorm RxCUI" and len(rows) > 1]
    duplicate_cid = [(v, rows) for (ns, v), rows in namespace_record_map.items() if ns == "PubChem CID" and len(rows) > 1]
    duplicate_inchikey = [(v, rows) for (ns, v), rows in namespace_record_map.items() if ns == "InChIKey" and len(rows) > 1]

    write_csv(OUT / "model_supported_medicines.csv", supported, list(supported[0].keys()) if supported else ["medicine_id", "generic_name"])
    write_csv(OUT / "unsupported_medicines.csv", unsupported, list(unsupported[0].keys()) if unsupported else ["medicine_id", "generic_name"])
    lines = [
        "# DDI Medicine Catalogue Audit",
        "",
        f"Audit date: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "Scope: read-only audit of `artifacts/medicine_catalog/medicines.sqlite3`, matching against the local train/test-derived `DrugCatalog`. No checkpoint was loaded or changed.",
        "",
        "## Summary",
        "",
        f"- Medicine records: **{len(medicines)}**.",
        f"- Unique ingredient names (case/whitespace folded, exact wording otherwise): **{len(ingredient_map)}**.",
        f"- Records marked verified with a non-empty RDKit-valid PubChem structure: **{verified_pubchem}**.",
        f"- Records with an RxNorm RxCUI: **{rxnorm_count}**.",
        f"- Records with a populated brand-name column: **{brand_field_count}**; records with at least one brand alias: **{brand_alias_count}**.",
        f"- Records with both strength and dosage form: **{both_form_count}**; with either field: **{either_form_count}**.",
        f"- Records with missing or conflicting identifiers under the checks below: **{missing_or_conflict}**.",
        f"- Exact model-supported records by recomputation: **{len(supported)}** (stored flag was true for {stored_supported_count}).",
        f"- Structurally valid but unsupported records: **{sum(1 for r in unsupported if r['structure_validity']=='valid')}**; invalid/missing structure records: **{structurally_invalid + structurally_missing}**.",
        f"- Local model catalogue profiles: **{catalog.total}**; training CSV rows: **{catalog.row_counts.get('train.csv', 0)}**; test CSV rows: **{catalog.row_counts.get('test.csv', 0)}**.",
        "",
        "## Model compatibility rule and unsupported reasons",
        "",
        "Matching follows the existing importer: use `isomeric_smiles` (fallback `canonical_smiles`), RDKit canonicalization with stereochemistry retained, exact lookup in `DrugCatalog.by_canonical`, then require non-empty `Indication`, `Warning`, and `CYP450_Enzymes` on that exact profile. No salt stripping, stereochemistry removal, similarity threshold, or structure substitution was used.",
        "",
        "Reason counts (one primary category per unsupported record):",
        "",
    ]
    lines += [f"- **{count}** — {reason}" for reason, count in reason_counts.most_common()]
    lines += [
        "",
        "Every unsupported record and detailed per-record rationale is in `unsupported_medicines.csv`. A fragment/profile comparison or connectivity InChIKey comparison is diagnostic only and never promotes a record to supported.",
        "",
        "## Identifier gaps and conflicts",
        "",
        f"Records with at least one missing PubChem CID, SMILES, or RxCUI, or an identifier-column/table disagreement: **{missing_or_conflict}**.",
        f"Duplicate RxCUI values across records: **{len(duplicate_rxcui)}**; duplicate PubChem CIDs: **{len(duplicate_cid)}**; duplicate InChIKeys: **{len(duplicate_inchikey)}**.",
        "",
    ]
    if missing_identifier_rows:
        lines += ["| Medicine ID | Generic name | Missing identifiers | Column/table conflicts |", "|---:|---|---|---|"]
        lines += [f"| {r['medicine_id']} | {r['generic_name']} | {r['missing'] or '—'} | {r['conflicts'] or '—'} |" for r in missing_identifier_rows]
    else:
        lines += ["No missing/conflicting identifier rows were found by these checks."]
    lines += ["", "## Duplicate ingredients, aliases, and possible duplicate products", ""]
    lines += [f"- Exact normalized ingredient names appearing in multiple records: **{len(duplicate_ingredients)}**.", f"- Exact normalized aliases mapped to multiple records: **{len(duplicate_aliases)}**.", f"- Possible duplicate products with same normalized generic name, strength, and dosage form: **{len(possible_duplicate_products)} groups**.", "", "These are audit candidates only; no records were merged or normalized.", ""]
    if duplicate_ingredients:
        lines += ["### Duplicate ingredient names", "", "| Ingredient name | Medicine IDs |", "|---|---|"]
        for name, mids in duplicate_ingredients:
            lines.append(f"| {name} | {', '.join(map(str,mids))} |")
        lines.append("")
    if duplicate_aliases:
        lines += ["### Alias collisions", "", "| Normalized alias | Stored spellings | Medicine IDs |", "|---|---|---|"]
        for key, spellings, mids in duplicate_aliases:
            lines.append(f"| {key} | {'; '.join(spellings)} | {', '.join(map(str,mids))} |")
        lines.append("")
    if possible_duplicate_products:
        lines += ["### Possible duplicate product groups", "", "| Generic name | Strength | Dosage form | Records (ID: RxCUI / CID) |", "|---|---|---|---|"]
        for group in possible_duplicate_products:
            first = group[0]
            ids_text = "; ".join(f"{x['medicine_id']}: {x.get('rxnorm_rxcui') or '—'} / {x.get('pubchem_cid') or '—'}" for x in group)
            lines.append(f"| {first.get('generic_name') or ''} | {first.get('strength') or '—'} | {first.get('dosage_form') or '—'} | {ids_text} |")
        lines.append("")
    lines += [
        "## DailyMed retrieval",
        "",
        f"- Stored medicine-label records: **{len(labels)}** ({len(daily_label_ids)} medicines).",
        f"- Medicines whose verification details mention DailyMed unavailability/failure: **{len(daily_details)}**.",
        f"- Import attempts whose recorded error mentions DailyMed: **{len(daily_attempts)}**.",
        f"- DailyMed provenance/source URL rows: **{len(daily_sources)}**.",
        "",
        "A DailyMed source/query URL is provenance and does not prove a successful label retrieval. Failures are only counted where explicit text is stored; absence of a failure message is not evidence of success.",
        "",
        "## Audit integrity and limitations",
        "",
        f"- SQLite opened using read-only URI mode; schema tables seen: `{', '.join(sorted(tables))}`.",
        f"- Database SHA-256 before audit: `{before_db}`; after audit: `{sha256(DB_PATH)}`.",
        f"- Stored model-support flags/profile IDs disagree with recomputed matching on **{len(stored_recomputed_mismatch)}** records.",
        "- PubChem verification count means status `verified` plus non-empty, RDKit-parseable stored SMILES; it does not independently re-contact PubChem.",
        "- Identifier conflicts are limited to column-vs-identifier-table disagreement and repeated RxCUI values. Repeated CID/InChIKey values are listed as possible shared-structure/duplicate candidates, not automatically errors.",
        "- DailyMed outcomes are limited to information persisted in this database; transient API failures not recorded there cannot be reconstructed.",
        "- No model checkpoint was loaded and no inference was run; profile compatibility was checked against the local structure catalogue and its source pharmacology fields.",
        "",
        "## Export files",
        "",
        "- `model_supported_medicines.csv` — exact profile matches with required pharmacology fields.",
        "- `unsupported_medicines.csv` — all other records, including structure validity and per-record failure reason.",
        "",
    ]
    (OUT / "medicine_catalogue_audit.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"records": len(medicines), "unique_ingredients": len(ingredient_map), "verified_pubchem": verified_pubchem,
                      "rxnorm": rxnorm_count, "brand_column": brand_field_count, "brand_alias": brand_alias_count,
                      "both_strength_form": both_form_count, "missing_conflict": missing_or_conflict,
                      "supported": len(supported), "unsupported": len(unsupported), "valid_unsupported": sum(r['structure_validity']=='valid' for r in unsupported),
                      "invalid": structurally_invalid, "missing_structure": structurally_missing,
                      "duplicate_ingredients": len(duplicate_ingredients), "duplicate_aliases": len(duplicate_aliases),
                      "possible_duplicate_products": len(possible_duplicate_products), "labels": len(labels),
                      "dailymed_details": len(daily_details), "dailymed_attempt_failures": len(daily_attempts),
                      "dailymed_sources": len(daily_sources), "stored_flag_mismatches": len(stored_recomputed_mismatch),
                      "db_sha256_before": before_db, "db_sha256_after": sha256(DB_PATH)}, indent=2))


if __name__ == "__main__":
    main()

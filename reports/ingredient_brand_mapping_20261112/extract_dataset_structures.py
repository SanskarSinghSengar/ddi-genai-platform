"""Read-only extraction of chemical structure identities from original DDI CSVs."""
from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from rdkit import Chem
from ddi_platform.application.catalog import DrugCatalog

ROOT = Path(__file__).resolve().parents[2]
FILES = [ROOT / "data/raw/train.csv", ROOT / "data/raw/test.csv"]
OUT = Path(__file__).resolve().parent


def canonical(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("invalid SMILES")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def main() -> None:
    raw_values = defaultdict(lambda: {"references": [], "canonicals": set()})
    total_rows = raw_entries = missing = invalid = 0
    headers_by_file = {}
    for path in FILES:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            headers_by_file[path.name] = reader.fieldnames or []
            for row_number, row in enumerate(reader, 2):
                total_rows += 1
                for side in ("A", "B"):
                    raw_entries += 1
                    smiles = (row.get(f"SMILES_{side}") or "").strip()
                    if not smiles:
                        missing += 1
                        continue
                    reference = f"{path.relative_to(ROOT).as_posix()}:{row_number}:SMILES_{side}"
                    try:
                        key = canonical(smiles)
                    except ValueError:
                        invalid += 1
                        key = ""
                    raw_values[smiles]["references"].append(reference)
                    if key:
                        raw_values[smiles]["canonicals"].add(key)

    canonical_groups = defaultdict(lambda: {"raw": set(), "refs": []})
    for raw, info in raw_values.items():
        for key in info["canonicals"]:
            canonical_groups[key]["raw"].add(raw)
            canonical_groups[key]["refs"].extend(info["references"])
    model_catalog = DrugCatalog(FILES)
    required_fields = ("Indication", "Warning", "CYP450_Enzymes")
    multicomponent = sum(len(Chem.GetMolFrags(Chem.MolFromSmiles(key))) > 1 for key in canonical_groups)
    with (OUT / "dataset_structure_inventory.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["ingredient_id", "original_dataset_name", "normalized_name", "verified_canonical_name",
                  "synonyms", "canonical_isomeric_smiles", "raw_smiles_variants", "raw_variant_count",
                  "dataset_references", "reference_count", "model_profile_id", "model_profile_exact_match",
                  "model_required_fields_complete", "missing_model_fields"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for index, (key, info) in enumerate(sorted(canonical_groups.items()), 1):
            profile = model_catalog.by_canonical.get(key)
            missing_fields = [field for field in required_fields if not (profile.fields.get(field) or "").strip()] if profile else list(required_fields)
            writer.writerow({"ingredient_id": "dataset-structure-" + hashlib.sha256(key.encode()).hexdigest()[:12],
                             "original_dataset_name": "", "normalized_name": "", "verified_canonical_name": "",
                             "synonyms": "", "canonical_isomeric_smiles": key, "raw_smiles_variants": " || ".join(sorted(info["raw"])),
                             "raw_variant_count": len(info["raw"]), "dataset_references": " | ".join(sorted(info["refs"])),
                             "reference_count": len(info["refs"]), "model_profile_id": profile.drug_id if profile else "",
                             "model_profile_exact_match": bool(profile), "model_required_fields_complete": bool(profile and not missing_fields),
                             "missing_model_fields": ", ".join(missing_fields)})
    name_columns = [h for headers in headers_by_file.values() for h in headers
                    if not h.casefold().startswith("target_")
                    and any(term in h.casefold() for term in ("name", "brand", "ingredient", "salt", "generic"))]
    print({"files": {name: {"columns": len(headers), "rows": sum(1 for _ in csv.DictReader((ROOT / "data/raw" / name).open("r", encoding="utf-8-sig", newline="")))} for name, headers in headers_by_file.items()},
           "raw_smiles_entries": raw_entries, "missing_smiles_entries": missing,
           "invalid_smiles_entries": invalid, "unique_raw_smiles": len(raw_values),
           "unique_canonical_structures": len(canonical_groups),
           "raw_name_like_columns": sorted(set(name_columns)),
           "inventory_rows": len(canonical_groups), "model_profiles": model_catalog.total,
           "multicomponent_structures": multicomponent,
           "exact_model_profile_matches": sum(key in model_catalog.by_canonical for key in canonical_groups),
           "required_model_fields_complete": sum(all((model_catalog.by_canonical[key].fields.get(field) or "").strip() for field in required_fields)
                                                  for key in canonical_groups if key in model_catalog.by_canonical)})


if __name__ == "__main__":
    main()

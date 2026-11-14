"""Read-only RxNorm/RxNav enrichment for exact-structure-linked local ingredients."""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

from ddi_platform.application.medicine_sources import RestClient, RxNormClient, SourceUnavailable

HERE = Path(__file__).resolve().parent
STRENGTH = re.compile(r"\b\d+(?:\.\d+)?\s*(?:MG|MCG|UG|G|MG/\d+(?:\.\d+)?\s*ML|MCG/\d+(?:\.\d+)?\s*ML|%)(?:\s*/\s*\d+(?:\.\d+)?\s*(?:ML|ACTUATION))?\b", re.I)


def parse_product(name: str, tty: str | None) -> dict:
    matches = list(STRENGTH.finditer(name.upper()))
    strength = " / ".join(" ".join(m.group(0).split()) for m in matches)
    trailing = name[matches[-1].end():] if matches else ""
    dosage = re.sub(r"\s*\[[^\]]+\]\s*$", "", trailing).strip(" []") if matches else ""
    brand = ""
    if tty == "SBD":
        bracket = re.search(r"\[([^\]]+)\]", name)
        brand = bracket.group(1).strip() if bracket else ""
    return {"strength": strength, "dosage_form": dosage, "brand_name": brand}


def main():
    mapping = list(csv.DictReader((HERE / "ingredient_brand_mapping.csv").open(encoding="utf-8-sig", newline="")))
    rxcuis = sorted({row["rxnorm_rxcui"] for row in mapping if row.get("rxnorm_rxcui")})
    client = RxNormClient(RestClient(RxNormClient.BASE, timeout=12, retries=2, interval=0.25))
    result = {}
    for index, rxcui in enumerate(rxcuis, 1):
        entry = {"source_concept_rxcui": rxcui, "source_url": f"{RxNormClient.BASE}/rxcui/{rxcui}/properties.json", "products": []}
        try:
            source = client.concept(rxcui)
            if source is None:
                entry["status"] = "rxnorm_concept_missing"
            else:
                entry["status"] = "retrieved"
                entry["concept_name"] = source.name
                entry["tty"] = source.tty or ""
                entry["generic_name"] = source.generic_name or ""
                entry["source_ingredients"] = source.ingredients
                entry["source_brands"] = source.brand_names
                if source.tty in {"IN", "PIN"}:
                    # RxNav's documented multi-TTY syntax uses literal '+' separators.
                    payload = client.http.get(f"rxcui/{rxcui}/related.json?tty=SCD+SBD") or {}
                    groups = (((payload.get("relatedGroup") or {}).get("conceptGroup")) or [])
                    for group in groups:
                        tty = str(group.get("tty", ""))
                        for product in group.get("conceptProperties") or []:
                            name = str(product.get("name") or "")
                            if not product.get("rxcui") or not name:
                                continue
                            entry["products"].append({"rxcui": str(product["rxcui"]), "name": name, "tty": tty,
                                                       **parse_product(name, tty),
                                                       "source_url": f"{RxNormClient.BASE}/rxcui/{rxcui}/related.json?tty=SCD%2BSBD"})
                elif source.tty in {"SCD", "SBD"}:
                    entry["products"].append({"rxcui": source.rxcui, "name": source.name, "tty": source.tty,
                                               "strength": source.strength or "", "dosage_form": source.dosage_form or "",
                                               "brand_name": (source.brand_names[0] if source.brand_names else ""),
                                               "source_url": source.source_url})
            time.sleep(0.2)
        except (SourceUnavailable, Exception) as exc:
            entry["status"] = "source_error"
            entry["error"] = str(exc)
        result[rxcui] = entry
        if index % 10 == 0 or index == len(rxcuis):
            (HERE / "rxnorm_product_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"RxNorm concepts {index}/{len(rxcuis)}", flush=True)
    (HERE / "rxnorm_product_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"queried_rxcuis": len(rxcuis), "concepts_retrieved": sum(x.get("status") == "retrieved" for x in result.values()),
                      "source_errors": sum(x.get("status") == "source_error" for x in result.values()),
                      "product_concepts": sum(len(x.get("products", [])) for x in result.values()),
                      "brand_product_concepts": sum(p.get("tty") == "SBD" for x in result.values() for p in x.get("products", []))}, indent=2))


if __name__ == "__main__":
    main()

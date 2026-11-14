"""Resolve dataset structures through PubChem PUG REST, without writing to SQLite."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import time
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_PACE_LOCK = threading.Lock()
_LAST_REQUEST_START = 0.0


def canonical(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid SMILES")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def request_json(path: str, data: dict[str, str] | None = None):
    global _LAST_REQUEST_START
    with _PACE_LOCK:
        pause = 0.25 - (time.monotonic() - _LAST_REQUEST_START)
        if pause > 0:
            time.sleep(pause)
        _LAST_REQUEST_START = time.monotonic()
    url = PUG + "/" + path.lstrip("/")
    payload = urlencode(data).encode() if data else None
    req = Request(url, data=payload, headers={"Accept": "application/json", "User-Agent": "DDI-catalogue-audit/1.0 (research)"})
    for attempt in range(4):
        try:
            with urlopen(req, timeout=20) as response:
                return json.loads(response.read().decode("utf-8")), url
        except HTTPError as exc:
            if exc.code == 404:
                return None, url
            if exc.code == 429 or 500 <= exc.code < 600:
                time.sleep(min(8, 1.5 ** (attempt + 1)))
                continue
            raise RuntimeError(f"PubChem HTTP {exc.code}") from exc
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt == 3:
                raise RuntimeError(f"PubChem request failed: {exc}") from exc
            time.sleep(min(8, 1.5 ** (attempt + 1)))
    raise RuntimeError("PubChem request failed after retries")


def resolve(smiles: str) -> dict:
    input_canonical = canonical(smiles)
    try:
        # Resolve a structure and retrieve key properties in one PUG request.
        try:
            props, lookup_url = request_json("compound/smiles/property/IUPACName,MolecularFormula,CanonicalSMILES,IsomericSMILES,InChIKey/JSON", {"smiles": smiles})
        except RuntimeError:
            props, lookup_url = None, PUG + "/compound/smiles/property/IUPACName,MolecularFormula,CanonicalSMILES,IsomericSMILES,InChIKey/JSON"
        records = (((props or {}).get("PropertyTable") or {}).get("Properties")) or []
        # Fall back to separate CID/property retrieval if this PUG operation does
        # not return a synchronous property table for a particular structure.
        if not records:
            payload, lookup_url = request_json("compound/smiles/cids/JSON", {"smiles": smiles})
            cids = (((payload or {}).get("IdentifierList") or {}).get("CID")) or []
            for cid in cids[:10]:
                props, props_url = request_json(f"compound/cid/{int(cid)}/property/IUPACName,MolecularFormula,CanonicalSMILES,IsomericSMILES,InChIKey/JSON")
                row_values = (((props or {}).get("PropertyTable") or {}).get("Properties")) or []
                for row in row_values:
                    row["CID"] = row.get("CID", int(cid))
                    records.append(row)
        hits = []
        for row in records[:10]:
            cid = int(row.get("CID"))
            props_url = lookup_url
            pubchem_smiles = row.get("SMILES") or row.get("IsomericSMILES") or row.get("ConnectivitySMILES") or row.get("CanonicalSMILES")
            exact = False
            try:
                exact = bool(pubchem_smiles and canonical(pubchem_smiles) == input_canonical)
            except ValueError:
                exact = False
            synonyms, synonyms_url = request_json(f"compound/cid/{cid}/synonyms/JSON")
            info = (((synonyms or {}).get("InformationList") or {}).get("Information")) or []
            names = [str(v) for entry in info for v in (entry.get("Synonym") or [])]
            hits.append({"cid": cid, "exact_structure_match": exact, "properties": row,
                         "synonyms": list(dict.fromkeys(names))[:250], "property_source_url": props_url,
                         "synonym_source_url": synonyms_url})
            time.sleep(0.15)
        exact_hits = [h for h in hits if h["exact_structure_match"]]
        if len(exact_hits) == 1:
            chosen = exact_hits[0]
            return {"lookup_status": "verified_exact_structure", "lookup_source_url": lookup_url,
                    "pubchem_cid": chosen["cid"], "properties": chosen["properties"],
                    "synonyms": chosen["synonyms"], "property_source_url": chosen["property_source_url"],
                    "synonym_source_url": chosen["synonym_source_url"],
                    "candidate_cids": [h["cid"] for h in hits], "exact_match_candidate_count": 1,
                    "verification_basis": "Returned PubChem isomeric/canonical SMILES canonicalized to the same stereochemistry-preserving RDKit structure as the original dataset SMILES"}
        if len(exact_hits) > 1:
            status = "ambiguous_multiple_exact_cids"
        elif hits:
            status = "no_exact_returned_structure"
        else:
            status = "no_pubchem_record"
        return {"lookup_status": status, "lookup_source_url": lookup_url, "candidate_cids": [h["cid"] for h in hits],
                "exact_match_candidate_count": len(exact_hits), "verification_basis": "No unique exact structure verified; no CID/name promoted"}
    except Exception as exc:
        return {"lookup_status": "lookup_error", "lookup_error": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows = list(csv.DictReader((HERE / "dataset_structure_inventory.csv").open(encoding="utf-8-sig", newline="")))
    start = (args.batch - 1) * args.batch_size
    selected = rows[start:start + args.batch_size]
    cache_path = HERE / "pubchem_batch_results.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    pending = [row for row in selected if row["ingredient_id"] not in cache]
    with ThreadPoolExecutor(max_workers=max(1, min(4, args.workers))) as pool:
        future_map = {pool.submit(resolve, row["canonical_isomeric_smiles"]): row for row in pending}
        completed = 0
        for future in as_completed(future_map):
            row = future_map[future]
            cache[row["ingredient_id"]] = future.result()
            completed += 1
            if completed % 10 == 0 or completed == len(pending):
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"Batch {args.batch}: completed {completed}/{len(pending)} new records; total cached {len(cache)}", flush=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"batch": args.batch, "batch_size": args.batch_size, "batch_items": len(selected),
                      "cached_total": len(cache), "verified_exact": sum(r.get("lookup_status") == "verified_exact_structure" for r in cache.values()),
                      "errors": sum(r.get("lookup_status") == "lookup_error" for r in cache.values()),
                      "unresolved": sum(r.get("lookup_status") != "verified_exact_structure" for r in cache.values())}, indent=2))


if __name__ == "__main__":
    main()

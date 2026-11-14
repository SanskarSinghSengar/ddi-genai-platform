"""Read-only RxNav ingredient relationships for returned SCD/SBD products."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ddi_platform.application.medicine_sources import RxNormClient

HERE = Path(__file__).resolve().parent
BASE = RxNormClient.BASE
PACE_LOCK = threading.Lock()
LAST_START = 0.0


def get_json(rxcui: str):
    global LAST_START
    with PACE_LOCK:
        delay = 0.25 - (time.monotonic() - LAST_START)
        if delay > 0:
            time.sleep(delay)
        LAST_START = time.monotonic()
    url = f"{BASE}/rxcui/{rxcui}/allrelated.json"
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "DDI-catalogue-audit/1.0 (research project)"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=15) as response:
                return json.loads(response.read().decode("utf-8")), url
        except HTTPError as exc:
            if exc.code == 404:
                return {}, url
            if (exc.code == 429 or exc.code >= 500) and attempt < 2:
                time.sleep(1.0 + attempt)
                continue
            raise RuntimeError(f"HTTP {exc.code} from RxNav") from exc
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt < 2:
                time.sleep(1.0 + attempt)
                continue
            raise RuntimeError(str(exc)) from exc


def fetch(rxcui: str):
    payload, url = get_json(rxcui)
    groups = (((payload or {}).get("allRelatedGroup") or {}).get("conceptGroup")) or []
    ingredients = []
    precise = []
    for group in groups:
        tty = str(group.get("tty", ""))
        if tty not in {"IN", "PIN"}:
            continue
        for item in group.get("conceptProperties") or []:
            value = {"rxcui": str(item.get("rxcui") or ""), "name": str(item.get("name") or ""), "tty": tty}
            if not value["name"]:
                continue
            (ingredients if tty == "IN" else precise).append(value)
    ingredients = list({(x["rxcui"], x["name"]): x for x in ingredients}.values())
    precise = list({(x["rxcui"], x["name"]): x for x in precise}.values())
    return {"rxcui": rxcui, "source_url": url, "status": "retrieved" if payload else "no_record",
            "ingredients": ingredients, "precise_ingredients": precise,
            "combination_verified": len(ingredients) > 1}


def main():
    source = json.loads((HERE / "rxnorm_product_results.json").read_text(encoding="utf-8"))
    product_ids = sorted({str(p["rxcui"]) for x in source.values() for p in x.get("products", []) if p.get("rxcui")})
    cache_path = HERE / "rxnorm_product_ingredients.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    pending = [r for r in product_ids if r not in cache]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(fetch, rxcui): rxcui for rxcui in pending}
        done = 0
        for future in as_completed(tasks):
            rxcui = tasks[future]
            try:
                cache[rxcui] = future.result()
            except Exception as exc:
                cache[rxcui] = {"rxcui": rxcui, "status": "source_error", "error": str(exc)}
            done += 1
            if done % 50 == 0 or done == len(pending):
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"RxNorm product ingredients {done}/{len(pending)} new; cached {len(cache)}", flush=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"unique_product_concepts": len(product_ids), "ingredient_relations_retrieved": sum(x.get("status") == "retrieved" for x in cache.values()),
                      "errors": sum(x.get("status") == "source_error" for x in cache.values()),
                      "verified_combination_products": sum(bool(x.get("combination_verified")) for x in cache.values())}, indent=2))


if __name__ == "__main__":
    main()

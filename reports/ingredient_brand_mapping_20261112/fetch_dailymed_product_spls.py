"""Read-only DailyMed SPL identifier lookup for RxNorm branded product concepts."""
from __future__ import annotations

import csv
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
BASE = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
PACE_LOCK = threading.Lock()
LAST_START = 0.0


def fetch(rxcui: str):
    global LAST_START
    with PACE_LOCK:
        delay = 0.25 - (time.monotonic() - LAST_START)
        if delay > 0:
            time.sleep(delay)
        LAST_START = time.monotonic()
    url = f"{BASE}/spls.json?{urlencode({'rxcui': rxcui, 'pagesize': 100})}"
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "DDI-catalogue-audit/1.0 (research project)"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=15) as response:
                payload = json.loads(response.read().decode("utf-8"))
            items = []
            for row in (payload.get("data") or []):
                spl = row.get("setid")
                if not spl:
                    continue
                items.append({"spl_id": str(spl), "title": row.get("title") or "",
                              "source_url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={spl}"})
            return {"rxcui": rxcui, "status": "records" if items else "no_spls", "query_url": url, "spls": items}
        except HTTPError as exc:
            if exc.code == 404:
                return {"rxcui": rxcui, "status": "no_spls", "query_url": url, "spls": []}
            if exc.code == 429 or exc.code >= 500:
                time.sleep(1 + attempt)
                continue
            return {"rxcui": rxcui, "status": "source_error", "query_url": url, "error": f"HTTP {exc.code}"}
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            if attempt < 2:
                time.sleep(1 + attempt)
                continue
            return {"rxcui": rxcui, "status": "source_error", "query_url": url, "error": str(exc)}
    return {"rxcui": rxcui, "status": "source_error", "query_url": url, "error": "retry limit reached"}


def main():
    rx = json.loads((HERE / "rxnorm_product_results.json").read_text(encoding="utf-8"))
    ids = sorted({str(p["rxcui"]) for result in rx.values() for p in result.get("products", []) if p.get("tty") == "SBD" and p.get("rxcui")})
    cache_path = HERE / "dailymed_product_spls.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    pending = [i for i in ids if i not in cache]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, rxcui): rxcui for rxcui in pending}
        complete = 0
        for future in as_completed(futures):
            cache[futures[future]] = future.result()
            complete += 1
            if complete % 25 == 0 or complete == len(pending):
                cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"DailyMed product queries {complete}/{len(pending)} new", flush=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"queried_SBD_RxCUIs": len(ids), "with_SPLs": sum(x.get("status") == "records" for x in cache.values()),
                      "without_SPLs": sum(x.get("status") == "no_spls" for x in cache.values()),
                      "errors": sum(x.get("status") == "source_error" for x in cache.values()),
                      "SPL_records": sum(len(x.get("spls", [])) for x in cache.values())}, indent=2))


if __name__ == "__main__":
    main()

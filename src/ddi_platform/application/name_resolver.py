"""Conservative PubChem PUG REST structure/name resolver with local JSON cache."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from typing import Any

from ddi_platform.application.catalog import DrugCatalog, DrugProfile, canonicalize_smiles

logger = logging.getLogger(__name__)
BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


class PubChemNameResolver:
    """Resolve exact structures to PubChem IUPAC names; uncertain results stay unnamed."""

    def __init__(self, cache_path: str | Path, timeout: float = 3.0) -> None:
        self.cache_path = Path(cache_path)
        self.timeout = timeout
        self._lock = threading.RLock()
        try:
            self.cache: dict[str, dict[str, Any]] = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            self.cache = {}

    def _request(self, path: str) -> dict[str, Any] | None:
        if os.getenv("DDI_PUBCHEM_LOOKUP", "true").casefold() in {"0", "false", "no"}:
            return None
        request = Request(f"{BASE_URL}/{path}", headers={"User-Agent": "DDI-Platform/0.1 (compound-name lookup)"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                if response.status != 200:
                    return None
                return json.loads(response.read())
        except HTTPError as exc:
            if exc.code == 404:
                return {"_not_found": True}
            logger.info("PubChem lookup unavailable: %s", exc)
            return None
        except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            logger.info("PubChem lookup unavailable: %s", exc)
            return None

    def _persist(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.cache_path.parent,
                                             delete=False, suffix=".tmp") as handle:
                json.dump(self.cache, handle, ensure_ascii=False, sort_keys=True)
                temp_name = handle.name
            Path(temp_name).replace(self.cache_path)
        except OSError as exc:
            logger.info("Could not persist PubChem name cache: %s", exc)
            if temp_name:
                Path(temp_name).unlink(missing_ok=True)

    @staticmethod
    def _properties(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
        return (((payload or {}).get("PropertyTable") or {}).get("Properties") or [])

    def _fetch_candidates(self, kind: str, value: str) -> list[int] | None:
        safe_value = quote(value, safe="")
        payload = self._request(f"compound/{kind}/{safe_value}/cids/JSON")
        cids = ((payload or {}).get("IdentifierList") or {}).get("CID")
        return [int(cid) for cid in cids[:10]] if cids else ([] if payload is not None else None)

    def _candidate_properties(self, cid: int) -> dict[str, Any] | None:
        payload = self._request(f"compound/cid/{cid}/property/IUPACName,SMILES/JSON")
        rows = self._properties(payload)
        return rows[0] if rows else None

    def resolve_profile(self, profile: DrugProfile) -> tuple[str | None, int | None]:
        try:
            key = canonicalize_smiles(profile.smiles)
        except ValueError:
            return None, None
        with self._lock:
            entry = self.cache.get(key)
        if entry:
            return entry.get("name"), entry.get("cid")
        cids = self._fetch_candidates("smiles", profile.smiles)
        # A request failure is not cached as a negative match, so later searches retry.
        if cids is None:
            return None, None
        for cid in cids:
            properties = self._candidate_properties(cid)
            if not properties:
                continue
            # ConnectivitySMILES omits stereochemistry; accept only the stereo-aware field.
            result_smiles = properties.get("SMILES")
            try:
                exact_match = result_smiles and canonicalize_smiles(str(result_smiles)) == key
            except ValueError:
                exact_match = False
            name = properties.get("IUPACName")
            if exact_match and name:
                with self._lock:
                    self.cache[key] = {"name": str(name), "cid": cid, "status": "resolved"}
                    self._persist()
                return str(name), cid
        with self._lock:
            self.cache[key] = {"name": None, "cid": None, "status": "not_found"}
            self._persist()
        return None, None

    def resolve_page(self, catalog: DrugCatalog, profiles: list[DrugProfile]) -> None:
        # Resolve visible results on demand rather than firing a lookup for the entire dataset.
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(self.resolve_profile, profiles))
        for profile, (name, cid) in zip(profiles, results):
            if name:
                catalog.attach_name(profile.smiles, name, cid)

    def search_by_name(self, catalog: DrugCatalog, query: str) -> list[DrugProfile] | None:
        """Map a typed name through PubChem, then require exact catalog structure match."""
        key_query = query.strip().casefold()
        if len(key_query) < 3:
            return []
        # Search already cached names without a network call.
        cached = [p for p in catalog.by_canonical.values()
                  if p.display_name and key_query in p.display_name.casefold()]
        if cached:
            return cached
        cids = self._fetch_candidates("name", query.strip())
        if cids is None:
            return None
        found: dict[str, DrugProfile] = {}
        for cid in cids:
            properties = self._candidate_properties(cid)
            if not properties:
                continue
            smiles = properties.get("SMILES")
            name = properties.get("IUPACName")
            if not smiles or not name:
                continue
            try:
                canonical = canonicalize_smiles(str(smiles))
            except ValueError:
                continue
            profile = catalog.by_canonical.get(canonical)
            if profile is not None:
                catalog.attach_name(profile.smiles, str(name), cid)
                found[canonical] = catalog.by_canonical[canonical]
        return list(found.values())

    @property
    def resolved_count(self) -> int:
        with self._lock:
            return sum(entry.get("status") == "resolved" for entry in self.cache.values())

"""Conservative PubChem PUG REST structure/name resolver with local JSON cache."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from typing import Any

from ddi_platform.application.catalog import DrugCatalog, DrugProfile, canonicalize_smiles
from ddi_platform.application.name_selection import choose_display_name

logger = logging.getLogger(__name__)
BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


class PubChemNameResolver:
    """Resolve exact structures to PubChem IUPAC names; uncertain results stay unnamed."""

    def __init__(self, cache_path: str | Path, timeout: float = 3.0) -> None:
        self.cache_path = Path(cache_path)
        self.timeout = timeout
        self._lock = threading.RLock()
        self._request_lock = threading.Lock()
        self._next_request_at = 0.0
        self._cooldown_until = 0.0
        try:
            self.cache: dict[str, dict[str, Any]] = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            self.cache = {}

    def _request(self, path: str, timeout: float | None = None) -> dict[str, Any] | None:
        if os.getenv("DDI_PUBCHEM_LOOKUP", "true").casefold() in {"0", "false", "no"}:
            return None
        request = Request(f"{BASE_URL}/{path}", headers={"User-Agent": "DDI-Platform/0.1 (compound-name lookup)"})
        for attempt in range(4):
            with self._request_lock:
                now = time.monotonic()
                wait_until = max(self._next_request_at, self._cooldown_until)
                delay = max(0.0, wait_until - now)
                if delay:
                    time.sleep(delay)
                self._next_request_at = time.monotonic() + 0.3
            try:
                with urlopen(request, timeout=timeout or self.timeout) as response:
                    if response.status != 200:
                        return None
                    return json.loads(response.read())
            except HTTPError as exc:
                if exc.code == 404:
                    return {"_not_found": True}
                if exc.code in {429, 503}:
                    try:
                        retry_after = max(1.0, float(exc.headers.get("Retry-After", "2")))
                    except (TypeError, ValueError):
                        retry_after = 2.0
                    with self._request_lock:
                        self._cooldown_until = max(self._cooldown_until, time.monotonic() + retry_after)
                    if attempt < 3:
                        continue
                logger.info("PubChem lookup unavailable: %s", exc)
                return None
            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                logger.info("PubChem lookup unavailable: %s", exc)
                return None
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

    def _properties_for_smiles(self, smiles: str) -> list[dict[str, Any]] | None:
        """Fetch CID, IUPAC name, and isomeric SMILES in one PUG REST call."""
        safe_smiles = quote(smiles, safe="")
        payload = self._request(f"compound/smiles/{safe_smiles}/property/IUPACName,SMILES/JSON")
        if payload is None:
            return None
        return self._properties(payload)

    def resolve_profile(self, profile: DrugProfile) -> tuple[str | None, int | None]:
        try:
            key = canonicalize_smiles(profile.smiles)
        except ValueError:
            return None, None
        with self._lock:
            entry = self.cache.get(key)
        if entry:
            # Older cache entries were written only after the same exact
            # canonical-SMILES comparison below. New entries also retain the
            # source structure so the verification is auditable.
            if (entry.get("status") == "resolved" and entry.get("name")
                    and (not entry.get("verified_smiles")
                         or self._same_structure(str(entry["verified_smiles"]), key))):
                return str(entry["name"]), entry.get("cid")
            if entry.get("status") == "not_found":
                return None, None
        candidates = self._properties_for_smiles(profile.smiles)
        # A request failure is not cached as a negative match, so later searches retry.
        if candidates is None:
            return None, None
        for properties in candidates:
            # ConnectivitySMILES omits stereochemistry; accept only the stereo-aware field.
            result_smiles = properties.get("SMILES")
            try:
                exact_match = result_smiles and canonicalize_smiles(str(result_smiles)) == key
            except ValueError:
                exact_match = False
            name = properties.get("IUPACName")
            if exact_match and name:
                cid = int(properties["CID"]) if properties.get("CID") is not None else None
                with self._lock:
                    self.cache[key] = {
                        "name": str(name), "cid": cid, "status": "resolved",
                        "verified_smiles": str(result_smiles),
                    }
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
                catalog.attach_name(profile.smiles, name, cid, verified_smiles=profile.smiles)
        profile_keys: set[str] = set()
        for profile in profiles:
            try:
                profile_keys.add(canonicalize_smiles(profile.smiles))
            except ValueError:
                continue
        self.enrich_readable_names(catalog, keys=profile_keys)
        self.apply_cached_names(catalog)

    def resolve_catalog(
        self, catalog: DrugCatalog, workers: int = 6, metadata_batch_size: int = 4
    ) -> dict[str, int]:
        """Resolve/cache names for this catalogue's existing unique structures."""
        profiles = list(catalog.by_canonical.values())
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(self.resolve_profile, profiles))
        for profile, (name, cid) in zip(profiles, results):
            if name:
                catalog.attach_name(profile.smiles, name, cid, verified_smiles=profile.smiles)
        enrichment = self.enrich_readable_names(catalog, batch_size=metadata_batch_size)
        self.apply_cached_names(catalog)
        enrichment = self.name_category_counts(catalog)
        common_generic = enrichment["verified_common_generic"]
        readable_title = enrichment["readable_title_only"]
        systematic_only = enrichment["systematic_only"]
        unresolved = enrichment["unresolved"]
        return {
            "catalog_structures": len(profiles),
            "verified_common_generic": common_generic,
            "readable_title_only": readable_title,
            "systematic_only": systematic_only,
            "unresolved": unresolved,
        }

    @staticmethod
    def _information(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
        return (((payload or {}).get("InformationList") or {}).get("Information") or [])

    def _fetch_name_metadata(
        self, cids: list[int]
    ) -> tuple[dict[int, str], dict[int, list[str]], bool]:
        if not cids:
            return {}, {}, False
        joined = ",".join(str(cid) for cid in cids)
        title_payload = self._request(f"compound/cid/{joined}/description/JSON", timeout=15.0)
        synonym_payload = self._request(f"compound/cid/{joined}/synonyms/JSON", timeout=15.0)
        titles: dict[int, str] = {}
        synonyms: dict[int, list[str]] = {}
        for info in self._information(title_payload):
            if info.get("CID") is not None and info.get("Title"):
                titles[int(info["CID"])] = str(info["Title"])
        for info in self._information(synonym_payload):
            if info.get("CID") is not None:
                synonyms[int(info["CID"])] = [str(value) for value in info.get("Synonym", [])]
        return titles, synonyms, title_payload is not None and synonym_payload is not None

    def enrich_readable_names(
        self,
        catalog: DrugCatalog,
        *,
        keys: set[str] | None = None,
        batch_size: int = 12,
    ) -> dict[str, int]:
        """Choose readable names from CID-bound titles/synonyms, never IUPAC text."""
        with self._lock:
            entries = dict(self.cache)
        cid_to_keys: dict[int, list[str]] = {}
        for key, profile in catalog.by_canonical.items():
            if keys is not None and key not in keys:
                continue
            entry = entries.get(key, {})
            if entry.get("status") != "resolved" or entry.get("cid") is None:
                continue
            # Previously enriched records are stable; unresolved and systematic
            # records can be retried when PubChem metadata was temporarily down.
            if entry.get("name_metadata_checked"):
                continue
            matched = str(entry.get("verified_smiles") or key)
            if not self._same_structure(matched, key):
                continue
            cid_to_keys.setdefault(int(entry["cid"]), []).append(key)

        cids = list(cid_to_keys)
        for start in range(0, len(cids), max(1, batch_size)):
            batch = cids[start:start + max(1, batch_size)]
            titles, synonym_map, metadata_checked = self._fetch_name_metadata(batch)
            if not metadata_checked:
                continue
            changed = False
            with self._lock:
                for cid in batch:
                    for key in cid_to_keys[cid]:
                        entry = self.cache.get(key)
                        if not entry or entry.get("cid") != cid:
                            continue
                        title = titles.get(cid)
                        synonyms = synonym_map.get(cid, [])
                        choice = choose_display_name(title, synonyms)
                        entry["pubchem_title"] = title
                        entry["common_name"] = choice.name if choice.kind == "common_generic" else None
                        entry["selection_name"] = choice.name
                        entry["selection_name_source"] = choice.source
                        entry["name_metadata_checked"] = True
                        entry["name_selection_status"] = choice.kind or (
                            "systematic_only" if entry.get("name") else "unresolved"
                        )
                        changed = True
                if changed:
                    self._persist()
        return self.name_category_counts(catalog)

    def name_category_counts(self, catalog: DrugCatalog) -> dict[str, int]:
        """Return mutually exclusive name-coverage counts for catalogue entries."""
        counts = {
            "catalog_structures": catalog.total,
            "verified_common_generic": 0,
            "readable_title_only": 0,
            "systematic_only": 0,
            "unresolved": 0,
        }
        with self._lock:
            entries = dict(self.cache)
        for key in catalog.by_canonical:
            entry = entries.get(key, {})
            if entry.get("status") == "resolved" and entry.get("cid") is not None:
                verified = str(entry.get("verified_smiles") or key)
                if not self._same_structure(verified, key):
                    counts["unresolved"] += 1
                elif entry.get("name_selection_status") == "common_generic":
                    counts["verified_common_generic"] += 1
                elif entry.get("name_selection_status") == "pubchem_title":
                    choice = choose_display_name(entry.get("pubchem_title"), ())
                    if choice.kind == "pubchem_title":
                        counts["readable_title_only"] += 1
                    elif entry.get("name_metadata_checked") and entry.get("name"):
                        counts["systematic_only"] += 1
                    else:
                        counts["unresolved"] += 1
                elif entry.get("name_metadata_checked") and entry.get("name"):
                    counts["systematic_only"] += 1
                else:
                    counts["unresolved"] += 1
            else:
                counts["unresolved"] += 1
        return counts

    def apply_cached_names(self, catalog: DrugCatalog) -> int:
        """Hydrate only catalogue profiles backed by verified cache entries."""
        applied = 0
        with self._lock:
            entries = dict(self.cache)
        for key, profile in catalog.by_canonical.items():
            entry = entries.get(key, {})
            if entry.get("status") != "resolved" or not entry.get("name") or entry.get("cid") is None:
                continue
            # Legacy successful entries predate the explicit field but were
            # stored only after an exact structure comparison.
            matched_smiles = str(entry.get("verified_smiles") or key)
            if not self._same_structure(matched_smiles, key):
                continue
            selected_name = entry.get("selection_name")
            selected_kind = entry.get("name_selection_status")
            if selected_kind == "pubchem_title":
                choice = choose_display_name(entry.get("pubchem_title"), ())
                selected_name, selected_kind = choice.name, choice.kind
                if choice.kind is None:
                    # Cached metadata may have been classified under an older
                    # readability policy. Persist the stricter classification.
                    with self._lock:
                        current = self.cache.get(key)
                        if current is not None:
                            current["selection_name"] = None
                            current["selection_name_source"] = None
                            current["name_selection_status"] = (
                                "systematic_only" if current.get("name") else "unresolved"
                            )
                            self._persist()
            if selected_kind not in {"common_generic", "pubchem_title"}:
                selected_name = None
                selected_kind = None
            catalog.attach_name(profile.smiles, str(entry["name"]), int(entry["cid"]),
                                verified_smiles=matched_smiles,
                                selection_name=selected_name, name_kind=selected_kind)
            if catalog.get(profile.drug_id).systematic_name:
                applied += 1
        return applied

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
                catalog.attach_name(profile.smiles, str(name), cid, verified_smiles=str(smiles))
                with self._lock:
                    self.cache[canonical] = {
                        "name": str(name), "cid": cid, "status": "resolved",
                        "verified_smiles": str(smiles),
                    }
                    self._persist()
                found[canonical] = catalog.by_canonical[canonical]
        if found:
            self.enrich_readable_names(catalog, keys=set(found))
            self.apply_cached_names(catalog)
            return [catalog.by_canonical[key] for key in found]
        return []

    def rxnorm_candidates(self, query: str) -> list[dict[str, Any]] | None:
        """Search RxNorm names; results require explicit user selection.

        RxNorm is used for product/ingredient identity only. Structures are
        attached later through PubChem and an exact local catalog match.
        """
        if os.getenv("DDI_RXNORM_LOOKUP", "true").casefold() in {"0", "false", "no"}:
            return None
        key = "rxnorm:" + " ".join(query.casefold().split())
        with self._lock:
            cached = self.cache.get(key)
        if cached and cached.get("status") == "resolved":
            return list(cached.get("items", []))
        safe = quote(query.strip(), safe="")
        payload = self._rxnorm_request(f"approximateTerm.json?term={safe}&maxEntries=12")
        if payload is None:
            return None
        concepts = (((payload.get("approximateGroup") or {}).get("candidate")) or [])
        results = []
        for concept in concepts:
            rxcui = str(concept.get("rxcui", ""))
            if not rxcui:
                continue
            detail = self._rxnorm_request(f"rxcui/{quote(rxcui, safe='')}/allProperties.json?prop=all")
            props = (((detail or {}).get("propConceptGroup") or {}).get("propConcept")) or []
            names = {str(p.get("propName")): str(p.get("propValue", "")) for p in props}
            results.append({
                "rxcui": rxcui, "name": str(concept.get("name", "")),
                "tty": str(concept.get("tty", "")), "score": concept.get("score"),
                "ingredients": names.get("Active Ingredient", ""),
                "dose_form": names.get("Dose Form", ""), "brand": names.get("Brand Name", ""),
            })
        with self._lock:
            self.cache[key] = {"status": "resolved", "items": results}
            self._persist()
        return results

    @staticmethod
    def _rxnorm_request(path: str) -> dict[str, Any] | None:
        if os.getenv("DDI_RXNORM_LOOKUP", "true").casefold() in {"0", "false", "no"}:
            return None
        request = Request(f"https://rxnav.nlm.nih.gov/REST/{path}", headers={"User-Agent": "DDI-Platform/0.1"})
        try:
            with urlopen(request, timeout=3.0) as response:
                return json.loads(response.read())
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            logger.info("RxNorm lookup unavailable: %s", exc)
            return None

    @property
    def resolved_count(self) -> int:
        with self._lock:
            return sum(entry.get("status") == "resolved" for entry in self.cache.values())

    @staticmethod
    def _same_structure(left: str, right: str) -> bool:
        try:
            return canonicalize_smiles(left) == canonicalize_smiles(right)
        except ValueError:
            return False

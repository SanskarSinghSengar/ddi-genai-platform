"""Small, retrying clients for PubChem PUG REST, RxNav, and DailyMed."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


class SourceUnavailable(RuntimeError):
    """A remote source could not be reached after retrying."""


class RestClient:
    def __init__(self, base_url: str, *, timeout: float = 8.0, retries: int = 2, interval: float = 0.22) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retries = max(0, retries)
        self.interval = max(0.0, interval)
        self._lock = threading.Lock()
        self._last_request = 0.0

    def get(self, path: str, *, params: dict[str, Any] | None = None, accept: str = "application/json") -> Any | None:
        suffix = "?" + urlencode(params) if params else ""
        url = f"{self.base_url}/{path.lstrip('/')}{suffix}"
        request = Request(url, headers={"Accept": accept, "User-Agent": "DDI-Medicine-Catalog/0.1 (research project)"})
        for attempt in range(self.retries + 1):
            with self._lock:
                delay = self.interval - (time.monotonic() - self._last_request)
                if delay > 0:
                    time.sleep(delay)
                self._last_request = time.monotonic()
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    body = response.read()
                if "xml" in accept:
                    return ET.fromstring(body)
                return json.loads(body)
            except HTTPError as exc:
                if exc.code == 404:
                    return None
                if exc.code == 429 or 500 <= exc.code < 600:
                    if attempt < self.retries:
                        try:
                            wait = min(5.0, max(0.2, float(exc.headers.get("Retry-After", "0.5"))))
                        except (TypeError, ValueError):
                            wait = 0.5 * (attempt + 1)
                        time.sleep(wait)
                        continue
                raise SourceUnavailable(f"HTTP {exc.code} from {self.base_url}") from exc
            except (URLError, TimeoutError, OSError, json.JSONDecodeError, ET.ParseError) as exc:
                if attempt < self.retries:
                    time.sleep(0.25 * (attempt + 1))
                    continue
                raise SourceUnavailable(f"Request failed for {self.base_url}: {exc}") from exc
        raise SourceUnavailable(f"Request failed for {self.base_url}")


@dataclass
class PubChemCompound:
    cid: int
    molecular_formula: str | None = None
    canonical_smiles: str | None = None
    isomeric_smiles: str | None = None
    inchi: str | None = None
    inchikey: str | None = None
    synonyms: list[str] = field(default_factory=list)
    source_url: str = ""


class PubChemClient:
    BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    PROPERTIES = "MolecularFormula,CanonicalSMILES,IsomericSMILES,InChI,InChIKey"

    def __init__(self, client: RestClient | None = None) -> None:
        self.http = client or RestClient(self.BASE, interval=0.25)

    def cids_by_name(self, name: str, limit: int = 10) -> list[int]:
        payload = self.http.get(f"compound/name/{quote(name.strip(), safe='')}/cids/JSON")
        cids = (((payload or {}).get("IdentifierList") or {}).get("CID")) or []
        return [int(cid) for cid in cids[:max(0, limit)]]

    def compound(self, cid: int) -> PubChemCompound | None:
        properties = self.http.get(f"compound/cid/{int(cid)}/property/{self.PROPERTIES}/JSON")
        rows = (((properties or {}).get("PropertyTable") or {}).get("Properties")) or []
        if not rows:
            return None
        row = rows[0]
        synonyms_payload = self.http.get(f"compound/cid/{int(cid)}/synonyms/JSON")
        synonyms = (((synonyms_payload or {}).get("InformationList") or {}).get("Information") or [])
        synonyms = [str(value) for entry in synonyms for value in entry.get("Synonym", [])]
        canonical = row.get("ConnectivitySMILES") or row.get("CanonicalSMILES")
        isomeric = row.get("SMILES") or row.get("IsomericSMILES") or canonical
        return PubChemCompound(
            cid=int(row.get("CID", cid)), molecular_formula=row.get("MolecularFormula"),
            canonical_smiles=canonical, isomeric_smiles=isomeric,
            inchi=row.get("InChI"), inchikey=row.get("InChIKey"),
            synonyms=synonyms, source_url=f"{self.BASE}/compound/cid/{int(cid)}/property/{self.PROPERTIES}/JSON",
        )

    def search(self, name: str, limit: int = 10) -> list[PubChemCompound]:
        found = []
        for cid in self.cids_by_name(name, limit=limit):
            compound = self.compound(cid)
            if compound is not None:
                found.append(compound)
        return found


@dataclass
class RxNormConcept:
    rxcui: str
    name: str
    tty: str | None = None
    generic_name: str | None = None
    brand_names: list[str] = field(default_factory=list)
    ingredients: list[dict[str, str | None]] = field(default_factory=list)
    strength: str | None = None
    dosage_form: str | None = None
    aliases: list[str] = field(default_factory=list)
    source_url: str = ""


class RxNormClient:
    BASE = "https://rxnav.nlm.nih.gov/REST"
    _STRENGTH = re.compile(r"\b\d+(?:\.\d+)?\s*(?:MG|MCG|UG|G|MG/\d+(?:\.\d+)?\s*ML|MCG/\d+(?:\.\d+)?\s*ML|%)(?:\s*/\s*\d+(?:\.\d+)?\s*(?:ML|ACTUATION))?\b", re.I)

    def __init__(self, client: RestClient | None = None) -> None:
        self.http = client or RestClient(self.BASE, interval=0.18)

    def search(self, name: str, limit: int = 12) -> list[RxNormConcept]:
        exact = self.http.get("rxcui.json", params={"name": name.strip(), "search": 2})
        rxcuis = (((exact or {}).get("idGroup") or {}).get("rxnormId")) or []
        if not rxcuis:
            approximate = self.http.get("approximateTerm.json", params={"term": name.strip(), "maxEntries": min(20, max(1, limit))})
            candidates = (((approximate or {}).get("approximateGroup") or {}).get("candidate")) or []
            # Keep top-rank concepts; preserving ties prevents silent ambiguity collapse.
            best_rank = min((int(c.get("rank", 1)) for c in candidates), default=1)
            rxcuis = list(dict.fromkeys(str(c["rxcui"]) for c in candidates if c.get("rxcui") and int(c.get("rank", 1)) == best_rank))
        return [concept for rxcui in rxcuis[:limit] if (concept := self.concept(str(rxcui))) is not None]

    def concept(self, rxcui: str) -> RxNormConcept | None:
        payload = self.http.get(f"rxcui/{quote(str(rxcui), safe='')}/properties.json")
        props = (payload or {}).get("properties") or {}
        if not props.get("rxcui"):
            return None
        name = str(props.get("name") or "")
        tty = str(props.get("tty") or "") or None
        related = self.http.get(f"rxcui/{quote(str(rxcui), safe='')}/allrelated.json")
        groups = (((related or {}).get("allRelatedGroup") or {}).get("conceptGroup")) or []
        ingredients: list[dict[str, str | None]] = []
        brands: list[str] = []
        aliases = [str(props["synonym"])] if props.get("synonym") else []
        for group in groups:
            group_tty = str(group.get("tty", ""))
            for item in group.get("conceptProperties", []) or []:
                item_name = str(item.get("name") or "")
                if group_tty in {"IN", "PIN"} and item.get("rxcui"):
                    ingredients.append({"name": item_name, "rxcui": str(item["rxcui"])})
                elif group_tty == "BN":
                    if item_name and tty == "SBD":
                        brands.append(item_name)
                elif item_name:
                    aliases.append(item_name)
        generic = ingredients[0]["name"] if ingredients else (name if tty in {"IN", "PIN"} else None)
        # Product names use RxNorm's published name format; only capture explicit values.
        if tty == "BN" and name:
            brands = [name, *brands]
        bracket = re.search(r"\[([^\]]+)\]", name) if tty == "SBD" else None
        if bracket:
            brands = list(dict.fromkeys([*brands, bracket.group(1)]))
        strength_matches = list(self._STRENGTH.finditer(name.upper()))
        strength = " / ".join(" ".join(match.group(0).split()) for match in strength_matches) or None
        dose_form = None
        if strength_matches:
            trailing = name[strength_matches[-1].end():]
            trailing = re.sub(r"\s*\[[^\]]+\]\s*$", "", trailing).strip(" []")
            dose_form = trailing or None
        elif tty == "DF":
            dose_form = name
        return RxNormConcept(
            rxcui=str(rxcui), name=name, tty=tty, generic_name=generic,
            brand_names=list(dict.fromkeys(brands)), ingredients=ingredients,
            strength=strength, dosage_form=dose_form,
            aliases=list(dict.fromkeys([name, *aliases])),
            source_url=f"{self.BASE}/rxcui/{quote(str(rxcui), safe='')}/properties.json",
        )

    def products_for_ingredient(self, ingredient_rxcui: str) -> list[RxNormConcept]:
        related = self.http.get(f"rxcui/{quote(str(ingredient_rxcui), safe='')}/related.json", params={"tty": "SCD+SBD"})
        groups = (((related or {}).get("relatedGroup") or {}).get("conceptGroup")) or []
        ids = [str(item["rxcui"]) for group in groups for item in (group.get("conceptProperties") or []) if item.get("rxcui")]
        return [concept for rxcui in dict.fromkeys(ids) if (concept := self.concept(rxcui)) is not None]


@dataclass
class DailyMedLabel:
    spl_id: str
    title: str | None
    source_url: str
    boxed_warning: str | None = None
    contraindications: str | None = None
    warnings_precautions: str | None = None
    adverse_reactions: str | None = None


class DailyMedClient:
    BASE = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
    SECTIONS = {
        "boxed_warning": {"BOXED WARNING"},
        "contraindications": {"CONTRAINDICATIONS"},
        "warnings_precautions": {"WARNINGS", "WARNINGS AND PRECAUTIONS"},
        "adverse_reactions": {"ADVERSE REACTIONS"},
    }

    def __init__(self, client: RestClient | None = None) -> None:
        self.http = client or RestClient(self.BASE, interval=0.18)

    def labels_for_rxcui(self, rxcui: str, limit: int = 5) -> list[DailyMedLabel]:
        payload = self.http.get("spls.json", params={"rxcui": str(rxcui), "pagesize": min(100, max(1, limit))})
        rows = (payload or {}).get("data") or []
        results = []
        for row in rows[:limit]:
            spl_id = row.get("setid")
            if not spl_id:
                continue
            xml = self.http.get(f"spls/{quote(str(spl_id), safe='')}.xml", accept="application/xml")
            sections = self._extract_sections(xml) if xml is not None else {}
            results.append(DailyMedLabel(
                spl_id=str(spl_id), title=row.get("title"),
                source_url=f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={quote(str(spl_id), safe='')}",
                **sections,
            ))
        return results

    @classmethod
    def _extract_sections(cls, root: ET.Element) -> dict[str, str | None]:
        extracted: dict[str, list[str]] = {field: [] for field in cls.SECTIONS}
        for section in root.iter():
            if section.tag.split("}")[-1] != "section":
                continue
            names = []
            for node in section.iter():
                if node.tag.split("}")[-1] in {"code", "title"}:
                    value = node.attrib.get("displayName") or (node.text or "")
                    if value:
                        names.append(" ".join(value.split()).upper())
            text = " ".join(" ".join(node.itertext()).split())
            if not text:
                continue
            for field, aliases in cls.SECTIONS.items():
                if aliases.intersection(names):
                    extracted[field].append(text)
        return {field: "\n\n".join(dict.fromkeys(values)) or None for field, values in extracted.items()}

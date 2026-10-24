"""Conservative selection of readable labels from structure-linked PubChem data."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class NameChoice:
    name: str | None
    kind: str | None
    source: str | None


_TAG_PRIORITY = (("INN", "inn"), ("USAN", "usan"), ("BAN", "ban"), ("JAN", "jan"))
_SYSTEMATIC_START = re.compile(r"^(?:\d{1,3}[a-z]?(?:,\d+[a-z]?)*[-,)]|n,n[-,]|o,n[-,])", re.I)
_SYSTEMATIC_TERMS = re.compile(
    r"\b(?:cyclo|hydroxy|methoxy|ethoxy|oxo|dihydro|tetrahydro|octahydro|"
    r"pentacyclo|tricyclo|carboxamide|carboxylate|propan|butan|pentan|hexan|"
    r"heptan|octan|nonan|decan|ethan|methan)\b",
    re.I,
)
_FORMULA = re.compile(r"(?:[A-Z][a-z]?\d*){2,}")
_NON_NAME_TITLE = re.compile(r"\b(?:impurity|reference standard|analytical standard|npc\d+)\b", re.I)


def _looks_systematic(value: str) -> bool:
    text = value.strip()
    if not text or len(text) > 58 or any(char in text for char in "[]{};"):
        return True
    if _SYSTEMATIC_START.search(text):
        return True
    if _SYSTEMATIC_TERMS.search(text) and (re.search(r"\d|,|\(|\)", text) or len(text) > 35):
        return True
    if len(text.split()) > 7:
        return True
    return False


def _readable(value: str) -> bool:
    text = value.strip()
    if not 2 <= len(text) <= 58 or _looks_systematic(text):
        return False
    if _FORMULA.fullmatch(text) or re.search(r"\d", text) or _NON_NAME_TITLE.search(text):
        return False
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 '\u2019+./-]*", text):
        return False
    # Exclude registry identifiers and short codes masquerading as names.
    if re.fullmatch(r"[A-Z]{2,}[A-Z0-9_-]*\d+[A-Z0-9_-]*", text):
        return False
    return True


def _display_case(value: str) -> str:
    text = value.strip()
    if text.isupper() and len(text) > 3:
        return text.title()
    return text


def _marked_generic(synonyms: Iterable[str]) -> NameChoice | None:
    candidates: list[tuple[int, str, str]] = []
    for raw in synonyms:
        match = re.fullmatch(r"\s*(.+?)\s*(?:\[([^\]]+)\]|\(([^)]+)\))\s*", raw)
        if not match:
            continue
        base = match.group(1).strip()
        qualifiers = (match.group(2) or match.group(3) or "").upper()
        if "SPANISH" in qualifiers or "LATIN" in qualifiers or "SALT/MIX" in qualifiers:
            continue
        for rank, (tag, source) in enumerate(_TAG_PRIORITY):
            if re.search(rf"(?<![A-Z]){tag}(?![A-Z])", qualifiers):
                if _readable(base):
                    candidates.append((rank, _display_case(base), source))
                break
    if not candidates:
        return None
    _, name, source = min(candidates, key=lambda item: (item[0], len(item[1]), item[1].casefold()))
    return NameChoice(name, "common_generic", f"PubChem synonym ({source.upper()})")


def choose_display_name(title: str | None, synonyms: Iterable[str] = ()) -> NameChoice:
    """Prefer explicit INN/USAN/BAN/JAN names, then readable PubChem titles.

    IUPAC names are intentionally not an input: they remain available for
    chemical metadata, but never become a display-label fallback.
    """
    common = _marked_generic(synonyms)
    if common:
        return common
    if title and _readable(title) and (" " in title.strip() or len(title.strip()) >= 6
                                       or title.strip().isupper()):
        return NameChoice(_display_case(title), "pubchem_title", "PubChem compound title")
    return NameChoice(None, None, None)


def fallback_label(drug_id: str) -> str:
    return f"Unresolved compound · {drug_id}"

"""Structure-keyed catalogue built from training and test inputs only."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

DRUG_TEXT_FIELDS = (
    "Mechanism", "Pharmacodynamics", "Metabolism", "Half_Life", "Absorption",
    "Toxicity", "Protein_Binding", "Elimination_Route", "Indication", "Warning",
    "CYP450_Enzymes",
)


def canonicalize_smiles(smiles: str) -> str:
    """Return stereochemistry-preserving RDKit canonical SMILES."""
    from rdkit import Chem, rdBase

    blocker = rdBase.BlockLogs()
    molecule = Chem.MolFromSmiles(smiles)
    del blocker
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def _drug_id(smiles: str) -> str:
    # Retain the established source-string ID scheme for existing train structures.
    return "mol-" + hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class DrugProfile:
    drug_id: str
    smiles: str
    fields: dict[str, str | None]
    source_pair_id: str | None = None
    display_name: str | None = None
    pubchem_cid: int | None = None
    systematic_name: str | None = None
    display_name_kind: str | None = None

    @property
    def completeness(self) -> int:
        return sum(len(value or "") for value in self.fields.values())


class DrugCatalog:
    """Unique structures from train+test, searchable by ID, name, and SMILES."""

    def __init__(self, csv_paths: str | Path | Iterable[str | Path]) -> None:
        paths = [csv_paths] if isinstance(csv_paths, (str, Path)) else list(csv_paths)
        profiles: dict[str, DrugProfile] = {}
        self.id_to_key: dict[str, str] = {}
        self.training_keys: set[str] = set()
        self.row_counts: dict[str, int] = {}
        for pathlike in paths:
            path = Path(pathlike)
            if not path.is_file():
                continue
            rows = 0
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle, strict=True):
                    rows += 1
                    for side in ("A", "B"):
                        smiles = (row.get(f"SMILES_{side}") or "").strip()
                        if not smiles:
                            continue
                        try:
                            key = canonicalize_smiles(smiles)
                        except ValueError:
                            # Retain unsupported source input for catalogue visibility;
                            # model validation remains responsible for rejecting it.
                            key = smiles
                        fields = {field: row.get(f"{field}_{side}") for field in DRUG_TEXT_FIELDS}
                        candidate = DrugProfile(_drug_id(smiles), smiles, fields, row.get("Pair_ID"))
                        current = profiles.get(key)
                        # Preserve training preprocessing inputs when structures overlap;
                        # test-only entries are still represented with their own text.
                        training_source = path.name.casefold() == "train.csv"
                        current_training = key in self.training_keys
                        if current is None or (training_source and not current_training) or (
                            training_source == current_training and candidate.completeness > current.completeness
                        ):
                            profiles[key] = candidate
                            if training_source:
                                self.training_keys.add(key)
                        self.id_to_key[candidate.drug_id] = key
            self.row_counts[path.name] = rows
        if not profiles:
            raise ValueError(f"No molecular structures found in {[str(p) for p in paths]}")
        self.by_smiles = profiles
        self.by_id = {profile.drug_id: profile for profile in profiles.values()}
        self.alias_ids: dict[str, list[str]] = {}
        # Also resolve IDs made from duplicate, noncanonical source strings.
        for drug_id, key in self.id_to_key.items():
            self.by_id[drug_id] = profiles[key]
            self.alias_ids.setdefault(key, []).append(drug_id)
        self.by_canonical = profiles
        self.names: dict[str, str] = {}

    @property
    def total(self) -> int:
        return len(self.by_canonical)

    def attach_name(
        self,
        smiles: str,
        name: str | None,
        cid: int | None = None,
        *,
        verified_smiles: str | None = None,
        selection_name: str | None = None,
        name_kind: str | None = None,
    ) -> None:
        """Attach a name only when its source structure matches the catalog entry.

        ``verified_smiles`` must be the structure returned alongside the name by
        the external source. Comparing canonical, stereochemistry-preserving
        SMILES prevents names from being attached on CID/name similarity alone.
        """
        try:
            key = canonicalize_smiles(smiles)
            verified_key = canonicalize_smiles(verified_smiles) if verified_smiles else None
        except ValueError:
            return
        profile = self.by_canonical.get(key)
        if profile is None or not name or verified_key != key:
            return
        named = DrugProfile(
            drug_id=profile.drug_id,
            smiles=profile.smiles,
            fields=profile.fields,
            source_pair_id=profile.source_pair_id,
            display_name=selection_name,
            pubchem_cid=cid,
            systematic_name=name,
            display_name_kind=name_kind,
        )
        self.by_canonical[key] = named
        for alias, alias_key in self.id_to_key.items():
            if alias_key == key:
                self.by_id[alias] = named
        self.by_id[named.drug_id] = named
        self.names[key] = name.casefold()

    @staticmethod
    def serialize(profile: DrugProfile) -> dict[str, Any]:
        from ddi_platform.application.name_selection import fallback_label

        name = profile.display_name or fallback_label(profile.drug_id)
        return {
            "drug_id": profile.drug_id,
            "display_name": name,
            "selection_name": profile.display_name,
            "name_kind": profile.display_name_kind,
            "name_verified": bool(profile.display_name and profile.pubchem_cid),
            "name_source": f"PubChem CID {profile.pubchem_cid}" if profile.pubchem_cid else None,
            "pubchem_cid": profile.pubchem_cid,
            "smiles": profile.smiles,
            "label": name,
        }

    def search(self, query: str = "", limit: int = 30, offset: int = 0) -> dict[str, Any]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        normalized = query.strip().casefold()
        matches = []
        canonical_query = None
        if normalized:
            try:
                canonical_query = canonicalize_smiles(query.strip())
            except ValueError:
                pass
        for key, profile in self.by_canonical.items():
            if (not normalized or normalized in profile.drug_id.casefold()
                    or any(normalized in alias.casefold() for alias in self.alias_ids.get(key, ()))
                    or normalized in profile.smiles.casefold()
                    or (canonical_query is not None and canonical_query == key)
                    or (profile.display_name and normalized in profile.display_name.casefold())):
                matches.append(profile)
        matches.sort(key=lambda p: ((p.display_name or "Unknown compound").casefold(), p.drug_id))
        page = matches[offset:offset + limit]
        return {"items": [self.serialize(p) for p in page], "total": len(matches), "offset": offset,
                "limit": limit, "has_more": offset + len(page) < len(matches)}

    def get(self, identifier: str) -> DrugProfile:
        profile = self.by_id.get(identifier)
        if profile is None:
            try:
                key = canonicalize_smiles(identifier)
            except ValueError:
                key = identifier
            profile = self.by_canonical.get(key)
        if profile is None:
            raise KeyError(f"Unknown structure ID: {identifier}")
        return profile

    def resolve(self, identifier: str) -> DrugProfile:
        """Resolve ID/exact catalog structure or validate a caller supplied SMILES."""
        try:
            return self.get(identifier.strip())
        except KeyError:
            pass
        from ddi_platform.molecular.graph import smiles_to_graph
        smiles = identifier.strip()
        if not smiles:
            raise ValueError("Provide a catalog ID or valid SMILES")
        smiles_to_graph(smiles)
        try:
            canonical = canonicalize_smiles(smiles)
        except ValueError as exc:
            raise ValueError(str(exc)) from exc
        return self.by_canonical.get(canonical) or DrugProfile(
            _drug_id(smiles), smiles, {field: None for field in DRUG_TEXT_FIELDS}
        )

"""Convert one SMILES string to CPU PyTorch molecular graph tensors.

``MolecularGraph.x`` has one row per atom and seven integer columns, in the
order listed by :data:`ATOM_FEATURE_NAMES`. ``edge_index`` has shape ``(2,E)``
with directed source/destination atom indices. Each chemical bond contributes
two edges, one in each direction. ``edge_attr`` has shape ``(E,4)`` and rows
aligned to ``edge_index``. Categorical feature ID 0 is reserved for unknown
RDKit values; positive IDs are positions in the corresponding ``*_NAMES``
vocabulary tuple. Boolean columns are integer 0/1. ``component_id`` identifies
disconnected components without splitting a salts/multi-component input into
examples.

All returned tensors are CPU ``torch.long`` tensors. This module never selects
or transfers to an accelerator; callers must use the project's centralized
device utility for device placement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from rdkit import Chem
from rdkit.Chem import rdchem


ATOM_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "atomic_number",
    "degree",
    "formal_charge",
    "hybridization_id",
    "aromatic",
    "in_ring",
    "attached_hydrogens",
)

BOND_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "bond_type_id",
    "conjugated",
    "in_ring",
    "stereochemistry_id",
)

HYBRIDIZATION_NAMES: Final[tuple[str, ...]] = (
    "<unknown>",
    "UNSPECIFIED",
    "S",
    "SP",
    "SP2",
    "SP3",
    "SP2D",
    "SP3D",
    "SP3D2",
    "OTHER",
)
BOND_TYPE_NAMES: Final[tuple[str, ...]] = (
    "<unknown>",
    "UNSPECIFIED",
    "SINGLE",
    "DOUBLE",
    "TRIPLE",
    "AROMATIC",
    "QUADRUPLE",
    "QUINTUPLE",
    "HEXTUPLE",
    "ZERO",
    "IONIC",
    "HYDROGEN",
    "THREECENTER",
    "DATIVE",
    "DATIVEONE",
    "DATIVEL",
    "DATIVER",
    "OTHER",
)
BOND_STEREO_NAMES: Final[tuple[str, ...]] = (
    "<unknown>",
    "STEREONONE",
    "STEREOANY",
    "STEREOZ",
    "STEREOE",
    "STEREOCIS",
    "STEREOTRANS",
    "STEREOATROPCW",
    "STEREOATROPCCW",
)


def _enum_ids(enum_type: type, names: tuple[str, ...]) -> dict[object, int]:
    """Map RDKit enum values to their stable positions in a name vocabulary."""
    values: dict[object, int] = {}
    for feature_id, name in enumerate(names):
        if feature_id == 0:
            continue
        value = getattr(enum_type, name, None)
        if value is not None:
            values[value] = feature_id
    return values


_HYBRIDIZATION_IDS = _enum_ids(rdchem.HybridizationType, HYBRIDIZATION_NAMES)
_BOND_TYPE_IDS = _enum_ids(rdchem.BondType, BOND_TYPE_NAMES)
_BOND_STEREO_IDS = _enum_ids(rdchem.BondStereo, BOND_STEREO_NAMES)


class InvalidSmilesError(ValueError):
    """Raised when an input cannot be parsed as a nonempty sanitized molecule."""


@dataclass(frozen=True)
class MolecularGraph:
    """Tensor representation of one complete molecule, possibly disconnected."""

    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    component_id: torch.Tensor
    num_components: int

    @property
    def num_atoms(self) -> int:
        """Number of atoms represented by ``x``."""
        return int(self.x.shape[0])

    @property
    def num_bonds(self) -> int:
        """Number of undirected chemical bonds (half the directed edge count)."""
        return int(self.edge_index.shape[1] // 2)


def smiles_to_graph(smiles: str) -> MolecularGraph:
    """Parse a SMILES string and return CPU graph tensors.

    Disconnected fragments are retained as disconnected components in one
    graph. Invalid, empty, or zero-atom SMILES raise :class:`InvalidSmilesError`
    rather than producing a fabricated empty graph.
    """
    if not isinstance(smiles, str):
        raise TypeError(f"SMILES must be str, got {type(smiles).__name__}")
    if not smiles.strip():
        raise InvalidSmilesError("SMILES is empty or whitespace-only")

    try:
        molecule = Chem.MolFromSmiles(smiles.strip(), sanitize=True)
    except Exception as exc:
        raise InvalidSmilesError(f"RDKit failed to parse SMILES {smiles!r}: {exc}") from exc
    if molecule is None:
        raise InvalidSmilesError(f"RDKit could not parse SMILES {smiles!r}")

    atom_count = molecule.GetNumAtoms()
    if atom_count == 0:
        raise InvalidSmilesError(f"SMILES produced an empty molecule: {smiles!r}")

    atom_rows: list[list[int]] = []
    for atom in molecule.GetAtoms():
        atom_rows.append(
            [
                int(atom.GetAtomicNum()),
                int(atom.GetDegree()),
                int(atom.GetFormalCharge()),
                int(_HYBRIDIZATION_IDS.get(atom.GetHybridization(), 0)),
                int(atom.GetIsAromatic()),
                int(atom.IsInRing()),
                int(atom.GetTotalNumHs(includeNeighbors=True)),
            ]
        )

    directed_edges: list[tuple[int, int]] = []
    edge_features: list[list[int]] = []
    for bond in molecule.GetBonds():
        begin, end = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        attr = [
            int(_BOND_TYPE_IDS.get(bond.GetBondType(), 0)),
            int(bond.GetIsConjugated()),
            int(bond.IsInRing()),
            int(_BOND_STEREO_IDS.get(bond.GetStereo(), 0)),
        ]
        directed_edges.extend(((begin, end), (end, begin)))
        edge_features.extend((attr.copy(), attr.copy()))

    components = Chem.GetMolFrags(molecule, asMols=False, sanitizeFrags=False)
    component_ids = [-1] * atom_count
    for component_number, atom_indices in enumerate(components):
        for atom_index in atom_indices:
            component_ids[int(atom_index)] = component_number
    if any(component_id < 0 for component_id in component_ids):
        raise RuntimeError("RDKit component assignment omitted one or more atoms")

    if directed_edges:
        edge_index = torch.tensor(directed_edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, len(BOND_FEATURE_NAMES)), dtype=torch.long)

    return MolecularGraph(
        x=torch.tensor(atom_rows, dtype=torch.long),
        edge_index=edge_index,
        edge_attr=edge_attr,
        component_id=torch.tensor(component_ids, dtype=torch.long),
        num_components=len(components),
    )

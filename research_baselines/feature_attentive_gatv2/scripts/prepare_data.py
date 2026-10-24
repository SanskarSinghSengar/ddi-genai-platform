from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, MACCSkeys
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from common import ROOT, config, validate_targets

DESC = (Descriptors.MolWt, Descriptors.ExactMolWt, Descriptors.MolLogP,
        Descriptors.TPSA, Descriptors.NumHDonors, Descriptors.NumHAcceptors,
        Descriptors.NumRotatableBonds, Descriptors.RingCount,
        Descriptors.NumAromaticRings, Descriptors.HeavyAtomCount,
        Chem.GetFormalCharge)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate training CSV and cache deterministic RDKit features.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--train-csv", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    cfg = config(args.config)
    source = Path(args.train_csv or cfg["data"]["train_csv"])
    if not source.is_absolute():
        source = (ROOT / source).resolve()
    out = Path(args.output_dir or cfg["data"]["prepared_dir"])
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty prepared-data directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        if not header or len(header) != len(set(header)):
            raise ValueError("CSV header is missing or contains duplicate names")
        required = {"Pair_ID", "SMILES_A", "SMILES_B", "Severity"}
        if not required.issubset(header):
            raise ValueError(f"Missing required columns: {sorted(required - set(header))}")
        binary = [c for c in header if c.startswith("Target_Binary_")]
        prr = [c for c in header if c.startswith("Target_PRR_")]
        rows = list(reader)
    if not rows:
        raise ValueError("Training CSV has no rows")
    smiles = sorted({r[s] for r in rows for s in ("SMILES_A", "SMILES_B")})
    generator = GetMorganGenerator(radius=int(cfg["features"]["morgan_radius"]), fpSize=int(cfg["features"]["morgan_bits"]))
    morgan, maccs, descriptors = [], [], []
    bad = []
    for text in smiles:
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            bad.append(text[:120]); continue
        morgan.append(np.asarray(generator.GetFingerprintAsNumPy(mol), dtype=np.float32))
        maccs.append(np.asarray(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32))
        descriptors.append([float(d(mol)) for d in DESC])
    if bad:
        raise ValueError(f"RDKit could not parse {len(bad)} unique SMILES; first examples: {bad[:3]}")
    idx = {s: i for i, s in enumerate(smiles)}
    severity_labels = sorted({r["Severity"].strip() for r in rows})
    if any(not x for x in severity_labels):
        raise ValueError("Severity contains empty labels")
    ysev = np.asarray([severity_labels.index(r["Severity"].strip()) for r in rows], dtype=np.int64)
    # The CSV encodes binary labels as numeric strings (including values like "0.0").
    # validate_targets below still rejects anything other than exactly 0 or 1.
    ybin = np.asarray([[float(r[c]) for c in binary] for r in rows], dtype=np.float32)
    yprr = np.asarray([[float(r[c]) for c in prr] for r in rows], dtype=np.float32)
    validate_targets([r["Severity"] for r in rows], ybin, yprr)
    pairs = np.asarray([[idx[r["SMILES_A"]], idx[r["SMILES_B"]]] for r in rows], dtype=np.int32)
    pair_ids = [r["Pair_ID"] for r in rows]
    with source.open("rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    np.savez_compressed(out / "features.npz", morgan=np.asarray(morgan), maccs=np.asarray(maccs), descriptors=np.asarray(descriptors, dtype=np.float32), pairs=pairs, y_severity=ysev, y_binary=ybin, y_prr=yprr, pair_ids=np.asarray(pair_ids), smiles=np.asarray(smiles))
    metadata = {"source": str(source), "source_sha256": digest, "rows": len(rows), "unique_drugs": len(smiles), "binary_columns": binary, "prr_columns": prr, "severity_labels": severity_labels, "severity_counts": {x: int(sum(r["Severity"].strip() == x for r in rows)) for x in severity_labels}, "rdkit_version": rdBase.rdkitVersion, "feature_dimensions": {"morgan": int(cfg["features"]["morgan_bits"]), "maccs": len(maccs[0]), "descriptors": len(DESC)}, "label_semantics": "supplied targets only; severity is not an interaction-type proxy"}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({k: metadata[k] for k in ("source", "rows", "unique_drugs", "severity_counts", "feature_dimensions")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

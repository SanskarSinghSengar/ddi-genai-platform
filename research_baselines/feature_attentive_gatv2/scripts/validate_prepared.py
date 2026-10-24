from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import baseline_path, config, load_prepared, pair_fold


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate cached feature arrays, target schemas, and grouped fold assignments.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--prepared-dir", default=None)
    args = ap.parse_args()
    cfg = config(args.config)
    data_dir = baseline_path(args.prepared_dir or cfg["data"]["prepared_dir"])
    meta, data = load_prepared(data_dir)
    n = int(meta["rows"]); node_count = int(meta["unique_drugs"])
    expected = {"morgan": (node_count, int(cfg["features"]["morgan_bits"])),
                "maccs": (node_count, int(cfg["features"]["maccs_bits"])),
                "descriptors": (node_count, 11), "pairs": (n, 2),
                "y_severity": (n,), "y_binary": (n, len(meta["binary_columns"])),
                "y_prr": (n, len(meta["prr_columns"])), "pair_ids": (n,),
                "smiles": (node_count,)}
    for key, shape in expected.items():
        if data[key].shape != shape:
            raise ValueError(f"{key} shape {data[key].shape} != expected {shape}")
    for key in ("morgan", "maccs", "descriptors", "y_prr"):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"{key} contains NaN or infinite values")
    if not np.isin(data["y_binary"], [0, 1]).all():
        raise ValueError("Binary targets are not exactly 0/1")
    if data["y_severity"].min() < 0 or data["y_severity"].max() >= len(meta["severity_labels"]):
        raise ValueError("Severity IDs are outside the saved observed-label mapping")
    if len(np.unique(data["pair_ids"])) != n:
        raise ValueError("Pair_ID values are not unique")
    if any(not str(value).strip() for value in data["pair_ids"]) or any(not str(value).strip() for value in data["smiles"]):
        raise ValueError("Prepared Pair_ID or SMILES values contain missing/blank strings")
    if data["pairs"].min() < 0 or data["pairs"].max() >= node_count:
        raise ValueError("Pair matrix contains an invalid drug index")
    pair_smiles = data["smiles"][data["pairs"]]
    fold_ids = np.asarray([pair_fold(a, b, int(cfg["training"]["seed"]), int(cfg["training"]["folds"])) for a, b in pair_smiles])
    group_to_fold = {}
    for pair, fold in zip(pair_smiles, fold_ids):
        group = tuple(sorted((str(pair[0]).strip(), str(pair[1]).strip())))
        previous = group_to_fold.setdefault(group, int(fold))
        if previous != int(fold):
            raise AssertionError("Unordered drug pair was assigned to multiple folds")
    report = {"prepared_dir": str(data_dir), "rows": n, "unique_drugs": node_count,
              "feature_shapes": {k: list(data[k].shape) for k in ("morgan", "maccs", "descriptors")},
              "all_features_finite": True, "binary_values_valid": True,
              "severity_labels": meta["severity_labels"], "severity_counts": meta["severity_counts"],
              "binary_target_count": len(meta["binary_columns"]), "prr_target_count": len(meta["prr_columns"]),
              "positive_prr_entries": int((data["y_prr"] > 0).sum()),
              "unordered_pair_groups": len(group_to_fold),
              "fold_row_counts": {str(i): int(np.sum(fold_ids == i)) for i in range(int(cfg["training"]["folds"]))},
              "fold_assignment": "ddi-pair-fold-v1; target-blind unordered raw-SMILES pair key"}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

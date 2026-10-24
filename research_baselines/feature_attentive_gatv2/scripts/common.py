from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def baseline_path(value: str | Path) -> Path:
    """Resolve config values and CLI paths relative to this baseline directory."""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "configs/default.yaml"
    if not p.is_absolute():
        p = (Path.cwd() / p).resolve() if p.exists() else (ROOT / p).resolve()
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def pair_fold(a: str, b: str, seed: int, folds: int) -> int:
    x, y = sorted((a.strip(), b.strip()))
    payload = json.dumps([seed, x, y], ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(b"ddi-pair-fold-v1\0" + payload).digest()
    return int.from_bytes(digest[:8], "big") % folds


def training_graph_edges(pairs: np.ndarray, node_count: int) -> np.ndarray:
    """Create bidirectional edges and self loops from this fold's pairs only."""
    pairs = np.asarray(pairs, dtype=np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError("pairs must have shape [rows, 2]")
    reverse = pairs[:, ::-1]
    loops = np.arange(node_count, dtype=np.int64)
    return np.concatenate((pairs, reverse, np.stack((loops, loops), axis=1)), axis=0)


def validate_targets(severity: list[str], binary: np.ndarray, prr: np.ndarray) -> None:
    if not severity or any(not str(x).strip() for x in severity):
        raise ValueError("Severity contains missing labels")
    if binary.ndim != 2 or (binary.size and not np.isin(binary, [0, 1]).all()):
        raise ValueError("Binary targets must be a 2D array containing only 0/1")
    if prr.ndim != 2 or not np.isfinite(prr).all():
        raise ValueError("PRR targets must be a finite 2D array")


def fit_task_statistics(severity: np.ndarray, binary: np.ndarray,
                        prr: np.ndarray, classes: int | None = None) -> dict[str, np.ndarray]:
    """Fit objective-balancing statistics from fit rows only.

    Callers must pass only the inner-fit subset. PRR moments use observed
    positive targets because zero denotes a masked/unobserved entry here.
    """
    severity = np.asarray(severity, dtype=np.int64)
    binary = np.asarray(binary, dtype=np.float32)
    prr = np.asarray(prr, dtype=np.float32)
    if severity.ndim != 1 or len(severity) == 0:
        raise ValueError("Fit severity labels must be a non-empty vector")
    if binary.ndim != 2 or len(binary) != len(severity):
        raise ValueError("Fit binary labels must be a 2D array aligned to severity")
    if prr.ndim != 2 or len(prr) != len(severity):
        raise ValueError("Fit PRR labels must be a 2D array aligned to severity")
    if not np.isin(binary, [0, 1]).all() or not np.isfinite(prr).all():
        raise ValueError("Invalid fit targets")

    class_count = int(severity.max()) + 1 if classes is None else int(classes)
    if class_count <= int(severity.max()) or int(severity.min()) < 0:
        raise ValueError("Fit severity labels are outside the configured class range")
    counts = np.bincount(severity, minlength=class_count).astype(np.float64)
    class_weights = np.zeros(class_count, dtype=np.float32)
    present = counts > 0
    class_weights[present] = (len(severity) / (present.sum() * counts[present])).astype(np.float32)

    positives = binary.sum(axis=0, dtype=np.float64)
    negatives = len(binary) - positives
    pos_weight = np.ones(binary.shape[1], dtype=np.float32)
    has_positive = positives > 0
    pos_weight[has_positive] = (negatives[has_positive] / positives[has_positive]).astype(np.float32)

    observed = prr > 0
    prr_mean = np.zeros(prr.shape[1], dtype=np.float32)
    prr_scale = np.ones(prr.shape[1], dtype=np.float32)
    for column in range(prr.shape[1]):
        values = prr[observed[:, column], column]
        if len(values):
            transformed = np.log1p(values.astype(np.float64))
            prr_mean[column] = transformed.mean()
            scale = transformed.std()
            prr_scale[column] = scale if np.isfinite(scale) and scale > 1e-8 else 1.0
    return {"severity_class_weights": class_weights, "binary_pos_weight": pos_weight,
            "prr_mean": prr_mean, "prr_scale": prr_scale,
            "severity_counts": counts.astype(np.int64),
            "binary_positive_counts": positives.astype(np.int64),
            "prr_observed_counts": observed.sum(axis=0).astype(np.int64)}


def load_prepared(directory: Path):
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    arrays = np.load(directory / "features.npz", allow_pickle=False)
    return meta, arrays


def grouped_inner_split(rows: np.ndarray, pair_smiles: np.ndarray, seed: int,
                        outer_fold: int, folds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Match the project protocol: reuse pair hashes, hold (outer+1)%K for stop."""
    stop_fold = (outer_fold + 1) % folds
    inner = np.asarray([pair_fold(*pair_smiles[i], seed, folds) for i in rows])
    fit_rows, stop_rows = rows[inner != stop_fold], rows[inner == stop_fold]
    if len(fit_rows) == 0 or len(stop_rows) == 0:
        raise ValueError(f"Outer fold {outer_fold} cannot form a non-empty grouped inner split")
    fit_groups = {tuple(sorted(map(str, pair_smiles[i]))) for i in fit_rows}
    stop_groups = {tuple(sorted(map(str, pair_smiles[i]))) for i in stop_rows}
    if fit_groups & stop_groups:
        raise AssertionError("Unordered pair leaked across inner train/early-stop groups")
    return fit_rows, stop_rows

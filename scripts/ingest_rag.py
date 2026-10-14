"""Build the local target-free pharmacology evidence index."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ddi_platform.application.rag import build_evidence_index  # noqa: E402


def main() -> int:
    train_csv = Path(os.getenv("DDI_TRAIN_CSV", ROOT / "data/raw/train.csv"))
    output = Path(os.getenv("DDI_RAG_INDEX_DIR", ROOT / "artifacts/rag/local_dataset_index"))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing RAG index: {output}")
    index = build_evidence_index(train_csv)
    index.save(output)
    print(f"Indexed {len(index.chunks)} target-free pharmacology chunks at {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

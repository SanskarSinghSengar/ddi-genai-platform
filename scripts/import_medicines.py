"""Import a bounded list of medicine names into the local knowledge catalogue."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ddi_platform.application.catalog import DrugCatalog
from ddi_platform.application.medicine_importer import MedicineImporter
from ddi_platform.application.medicine_store import MedicineStore


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Medicine names (maximum 100)")
    parser.add_argument("--input", type=Path, help="UTF-8 file containing one medicine name per line")
    parser.add_argument("--limit", type=int, default=100, help="Maximum unique names to import (1..100)")
    args = parser.parse_args()
    names = list(args.names)
    if args.input:
        names.extend(line.strip() for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip())
    if not names:
        parser.error("Provide medicine names or --input")
    store = MedicineStore(Path(os.getenv("DDI_MEDICINE_DB", root / "artifacts/medicine_catalog/medicines.sqlite3")))
    catalog = DrugCatalog([Path(os.getenv("DDI_TRAIN_CSV", root / "data/raw/train.csv")),
                           Path(os.getenv("DDI_TEST_CSV", root / "data/raw/test.csv"))])
    importer = MedicineImporter(store, model_catalog=catalog)
    results = importer.import_batch(names, max_items=args.limit)
    print(json.dumps({"results": [result.__dict__ for result in results], "counts": store.counts()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

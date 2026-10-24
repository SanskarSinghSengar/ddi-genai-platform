"""Resolve PubChem names for the existing train/test structure catalogue.

Names are cached only after PubChem's returned stereochemistry-aware SMILES
matches a catalogue structure. Unresolved structures remain searchable by ID.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from ddi_platform.application.catalog import DrugCatalog
from ddi_platform.application.name_resolver import PubChemNameResolver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/raw/test.csv"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/cache/pubchem_names.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--metadata-batch-size", type=int, default=4)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    catalog = DrugCatalog((args.train, args.test))
    resolver = PubChemNameResolver(args.cache)
    counts = resolver.resolve_catalog(
        catalog, workers=args.workers, metadata_batch_size=args.metadata_batch_size
    )
    counts["cache_verified_names"] = resolver.resolved_count
    counts["name_lookup_enabled"] = os.getenv("DDI_PUBCHEM_LOOKUP", "true").casefold() not in {"0", "false", "no"}
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

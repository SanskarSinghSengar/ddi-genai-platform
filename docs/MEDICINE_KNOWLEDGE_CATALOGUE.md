# Medicine knowledge catalogue

This is an API-backed reference catalogue separate from model inference. The existing `/medicines/search` dropdown remains local and model-profile constrained. It does not call RxNorm or PubChem while a user types.

## Data and provenance

SQLite defaults to `artifacts/medicine_catalog/medicines.sqlite3`; override with `DDI_MEDICINE_DB`. The normalized schema stores medicine products, aliases, active ingredients, identifiers, provenance URLs and retrieval times, DailyMed label sections, and import attempts. Products remain separate by RxCUI; PubChem CID is deliberately non-unique because formulations can share a chemical structure. No salt stripping or formulation merging is performed.

`verification_status=verified` means a unique PubChem result was returned for the exact RxNorm product name and its SMILES passed RDKit parsing. It does not imply clinical approval. `model_supported` additionally requires a stereochemistry-preserving canonical structure match to the existing local train/test profile plus non-empty `Indication`, `Warning`, and `CYP450_Enzymes` training-time fields. No checkpoint, adapter, architecture, or prediction input code is changed.

## API

- `GET /knowledge/medicines?q=...` searches the local SQLite cache only.
- `POST /knowledge/medicines/import` explicitly imports up to 100 names. Example: `{"names":["aspirin","Tylenol"]}`.
- `DDI_MEDICINE_DB` selects the database file.

The import route is intentionally separate from dropdown search and prediction. It makes outbound source requests; failures are represented in the import result/attempt log.

## Import pilot

The reusable service is `ddi_platform.application.medicine_importer.MedicineImporter`. CLI:

```bash
PYTHONPATH=src python scripts/import_medicines.py --input medicine_names.txt --limit 100
```

The limit is hard-capped at 100 unique names. Review the emitted per-name statuses and `counts` before using the catalogue. This implementation does not run an automatic bulk import at startup.

### Initial live pilot

On 2026-11-12, 100 distinct common-generic names from the existing verified PubChem name cache were submitted. The SQLite catalogue contains 99 deduplicated RxNorm concepts: 98 with a unique RDKit-valid PubChem structure and 23 exact model-profile matches with all required pharmacology fields. One RxNorm lookup failed; one stored concept remains unverified because PubChem did not return a unique structure. DailyMed returned no labels during the run and its service calls were unavailable, so the pilot has **zero stored labels**. The pilot's brand fields were withheld because the related RxNorm concepts did not provide product-level TTY provenance; brand concepts are retained only when RxNorm identifies them as SBD/BN. These numbers describe the run, not coverage of all medicines.

## Source APIs

- PubChem PUG REST: `/compound/name/{name}/cids/JSON`, `/compound/cid/{cid}/property/MolecularFormula,CanonicalSMILES,IsomericSMILES,InChI,InChIKey/JSON`, and `/compound/cid/{cid}/synonyms/JSON`.
- RxNav/RxNorm: `/rxcui.json?name=...&search=2`, `/approximateTerm.json`, `/rxcui/{rxcui}/properties.json`, `/rxcui/{rxcui}/allrelated.json`, and `/rxcui/{rxcui}/related.json?tty=SCD+SBD`.
- DailyMed: `/spls.json?rxcui=...` and `/spls/{setid}.xml`.
- [PubChem PUG REST](https://pubchem.ncbi.nlm.nih.gov/pcfe/docs/markdown/pug-rest.md)
- [RxNorm/RxNav APIs](https://lhncbc.nlm.nih.gov/RxNav/APIs/RxNormAPIs.html)
- [DailyMed web services](https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm)

Automated tests use mocked source responses. The pilot was run separately against live PubChem, RxNorm, and DailyMed endpoints; PubChem and RxNorm returned usable records, while DailyMed was unavailable during that run.

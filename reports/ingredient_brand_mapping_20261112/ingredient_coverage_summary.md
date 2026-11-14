# Dataset Ingredient and Medicine Mapping Coverage

## Source audit

The original `data/raw/train.csv` and `data/raw/test.csv` store drug structures in `SMILES_A` and `SMILES_B`. They do **not** store ingredient, generic, salt, brand, or medicine-name columns. Drug-side pharmacology text fields (for example `Mechanism_A`, `Indication_A`, `Warning_A`) describe attributes but do not identify a medicine by name.

- Dataset rows: train **15,284**, test **3,974**; total **19,258**.
- Raw drug-side ingredient/structure entries: **38,516** (two SMILES fields per row).
- Missing SMILES entries: **0**; invalid SMILES entries: **0** from the read-only RDKit extraction pass.
- Unique raw SMILES values: **983**.
- Unique normalized chemical structure identities using stereochemistry-preserving RDKit canonical isomeric SMILES: **983**.
- Unique original ingredient/medicine name values in the dataset: **0**; the source provides structures, not drug names.
- Distinct raw-SMILES variants that collapse to an already-seen canonical identity: **0**.
- Original dataset names: **0**, because no drug-name column exists. Therefore dataset ingredient aliases/synonyms cannot be extracted as names from the source files.
- PubChem chemical synonyms retrieved: **99793** stored strings; **99786** distinct normalized synonym strings; **2** normalized synonym strings occur on multiple structures (possible alias collisions, not merged).
- Dataset structures with disconnected components (SMILES dot notation; candidate salts/mixtures, not chemically adjudicated): **36**.
- Original values and source row/column references are preserved in the inventory CSV; nothing in train/test was modified.

## Identity and coverage distinctions

- Exact existing model-profile structure matches: **983**; profiles with all existing importer-required fields (`Indication`, `Warning`, `CYP450_Enzymes`): **288**.
- PubChem exact-structure identities retrieved: **973** / **983**; structures queried: **983**; lookup statuses: `{'verified_exact_structure': 973, 'no_exact_returned_structure': 7, 'lookup_error': 3}`.
- PubChem-verified canonical chemical names (IUPACName returned with the exact structure): **973**.
- Exact-CID/InChIKey-linked local catalogue products: **91** dataset structures; **32** of those had a successfully retrieved RxNorm IN/PIN concept. RxNorm returned **933** unique product concepts through **988** ingredient-product relationships.
- Verified RxNorm brand mappings: **289** SBD relationship rows, **265** distinct branded RxNorm product concepts, and **150** distinct brand names. PubChem synonyms are not promoted to brand mappings.
- RxNorm-confirmed combination medicine product concepts (more than one active ingredient in RxNorm all-related response): **549**.
- DailyMed branded-product lookups: **265** unique SBD RxCUIs; **194** returned SPL records (**332** distinct SPL IDs), **71** had no SPL, **0** errors. SPL identifiers/URLs are present without downloading label text.
- Unresolved for structure-linked RxNorm product/brand mapping: **951**; **941** have PubChem-verified identity but no RxNorm product relationship in this pass, including **59** with a same-structure local record whose RxCUI did not yield a mapped relationship; **10** lack a verified PubChem structure.

## Provenance and limitations

PubChem mappings in this report are accepted only when PubChem returns a structure whose RDKit canonical isomeric SMILES exactly matches the original dataset structure. The input structures are never stripped or normalized beyond the existing stereochemistry-preserving canonical representation for identity comparison. PubChem IUPAC names are chemical names, not assertions that a substance is a marketed medicine or a dataset-provided ingredient name.

RxNorm product rows are included only through current RxNav SCD/SBD relationships returned for a source RxNorm IN/PIN concept that was already linked to an exact PubChem CID/InChIKey-matched dataset structure. SBD term type and its bracketed brand name are required for a verified brand mapping. DailyMed was queried by SBD RxCUI for SPL identifiers/URLs; label sections were not downloaded. No Indian manufacturer/regulatory brand mapping source was queried, so Indian-brand coverage is absent and no Indian mappings are asserted.

Official source documentation: [PubChem PUG REST](https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest), [RxNorm/RxNav APIs](https://lhncbc.nlm.nih.gov/RxNav/APIs/RxNormAPIs.html), and [DailyMed web services](https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm). Indian regulatory/manufacturer source lookups remain pending; no brand mapping is inferred in their absence.

### PubChem synonym strings appearing across multiple structures

| Normalized synonym | PubChem spelling(s) | Dataset structure IDs |
|---|---|---|
| euphylline | Euphylline | dataset-structure-664126eb77bb, dataset-structure-a6cb4b75d1bc |
| tefamin | Tefamin | dataset-structure-664126eb77bb, dataset-structure-a6cb4b75d1bc |

The complete 983-structure inventory is present. PubChem queried all **983** structures in 100-structure batches; **0** remain unqueried. PubChem requests returned **973** unique exact structures, while other statuses are individually retained in the master CSV and unresolved CSV. Batch results are cached only in this report folder; the SQLite database is opened read-only.

## Deliverables

- `master_ingredient_list.csv`: all unique source structures, original names left blank because the source provides none, source references, exact model profile status, and verified PubChem data where available.
- `ingredient_brand_mapping.csv`: exact-structure-linked RxNorm generic and SBD product relationships, RxNorm active/precise ingredients, strength/form, verified brand names, and DailyMed SPL sources.
- `combination_medicines.csv`: RxNorm products whose active ingredient relationship list confirms multiple ingredients.
- `unresolved_ingredients.csv`: structures lacking verified product/brand mappings, with status and reason.

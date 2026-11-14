# DDI Medicine Catalogue Audit

Audit date: 2026-11-12 14:49 UTC
Scope: read-only audit of `artifacts/medicine_catalog/medicines.sqlite3`, matching against the local train/test-derived `DrugCatalog`. No checkpoint was loaded or changed.

## Summary

- Medicine records: **99**.
- Unique ingredient names (case/whitespace folded, exact wording otherwise): **180**.
- Records marked verified with a non-empty RDKit-valid PubChem structure: **98**.
- Records with an RxNorm RxCUI: **99**.
- Records with a populated brand-name column: **0**; records with at least one brand alias: **0**.
- Records with both strength and dosage form: **0**; with either field: **0**.
- Records with missing or conflicting identifiers under the checks below: **1**.
- Exact model-supported records by recomputation: **23** (stored flag was true for 23).
- Structurally valid but unsupported records: **75**; invalid/missing structure records: **1**.
- Local model catalogue profiles: **983**; training CSV rows: **15284**; test CSV rows: **3974**.

## Model compatibility rule and unsupported reasons

Matching follows the existing importer: use `isomeric_smiles` (fallback `canonical_smiles`), RDKit canonicalization with stereochemistry retained, exact lookup in `DrugCatalog.by_canonical`, then require non-empty `Indication`, `Warning`, and `CYP450_Enzymes` on that exact profile. No salt stripping, stereochemistry removal, similarity threshold, or structure substitution was used.

Reason counts (one primary category per unsupported record):

- **68** â€” Missing pharmacology fields
- **5** â€” Different molecular representation/stereochemistry
- **2** â€” No exact structure match; missing local model profile
- **1** â€” No exact structure match

Every unsupported record and detailed per-record rationale is in `unsupported_medicines.csv`. A fragment/profile comparison or connectivity InChIKey comparison is diagnostic only and never promotes a record to supported.

## Identifier gaps and conflicts

Records with at least one missing PubChem CID, SMILES, or RxCUI, or an identifier-column/table disagreement: **1**.
Duplicate RxCUI values across records: **0**; duplicate PubChem CIDs: **0**; duplicate InChIKeys: **0**.

| Medicine ID | Generic name | Missing identifiers | Column/table conflicts |
|---:|---|---|---|
| 9 | sevelamer | PubChem CID; SMILES | â€” |

## Duplicate ingredients, aliases, and possible duplicate products

- Exact normalized ingredient names appearing in multiple records: **0**.
- Exact normalized aliases mapped to multiple records: **329**.
- Possible duplicate products with same normalized generic name, strength, and dosage form: **0 groups**.

These are audit candidates only; no records were merged or normalized.

### Alias collisions

| Normalized alias | Stored spellings | Medicine IDs |
|---|---|---|
| 100 ml acetaminophen 10 mg/ml / ibuprofen 3 mg/ml injection | 100 ML acetaminophen 10 MG/ML / ibuprofen 3 MG/ML Injection | 18, 43 |
| 100 ml acetaminophen 10 mg/ml / ibuprofen 3 mg/ml injection [combogesic] | 100 ML acetaminophen 10 MG/ML / ibuprofen 3 MG/ML Injection [Combogesic] | 18, 43 |
| acetaminophen / aspirin | acetaminophen / aspirin | 18, 22 |
| acetaminophen / aspirin / caffeine | acetaminophen / aspirin / caffeine | 18, 22 |
| acetaminophen / aspirin / caffeine / calcium gluconate | acetaminophen / aspirin / caffeine / calcium gluconate | 18, 22 |
| acetaminophen / aspirin / caffeine / codeine / salicylamide | acetaminophen / aspirin / caffeine / codeine / salicylamide | 18, 22 |
| acetaminophen / aspirin / caffeine / hydrocodone | acetaminophen / aspirin / caffeine / hydrocodone | 18, 22 |
| acetaminophen / aspirin / caffeine / salicylamide | acetaminophen / aspirin / caffeine / salicylamide | 18, 22 |
| acetaminophen / aspirin / caffeine / salicylamide oral product | acetaminophen / aspirin / caffeine / salicylamide Oral Product | 18, 22 |
| acetaminophen / aspirin / caffeine / salicylamide oral tablet | acetaminophen / aspirin / caffeine / salicylamide Oral Tablet | 18, 22 |
| acetaminophen / aspirin / caffeine / salicylamide oral tablet [exaprin] | acetaminophen / aspirin / caffeine / salicylamide Oral Tablet [Exaprin] | 18, 22 |
| acetaminophen / aspirin / caffeine / salicylamide oral tablet [saleto] | acetaminophen / aspirin / caffeine / salicylamide Oral Tablet [Saleto] | 18, 22 |
| acetaminophen / aspirin / caffeine / salicylamide pill | acetaminophen / aspirin / caffeine / salicylamide Pill | 18, 22 |
| acetaminophen / aspirin / caffeine oral capsule | acetaminophen / aspirin / caffeine Oral Capsule | 18, 22 |
| acetaminophen / aspirin / caffeine oral powder | acetaminophen / aspirin / caffeine Oral Powder | 18, 22 |
| acetaminophen / aspirin / caffeine oral powder product | acetaminophen / aspirin / caffeine Oral Powder Product | 18, 22 |
| acetaminophen / aspirin / caffeine oral product | acetaminophen / aspirin / caffeine Oral Product | 18, 22 |
| acetaminophen / aspirin / caffeine oral tablet | acetaminophen / aspirin / caffeine Oral Tablet | 18, 22 |
| acetaminophen / aspirin / caffeine oral tablet [anacin advanced headache formula] | acetaminophen / aspirin / caffeine Oral Tablet [Anacin Advanced Headache Formula] | 18, 22 |
| acetaminophen / aspirin / caffeine oral tablet [arthriten inflammatory pain] | acetaminophen / aspirin / caffeine Oral Tablet [Arthriten Inflammatory Pain] | 18, 22 |
| acetaminophen / aspirin / caffeine oral tablet [backaid ipf] | acetaminophen / aspirin / caffeine Oral Tablet [Backaid IPF] | 18, 22 |
| acetaminophen / aspirin / caffeine oral tablet [exaprin plus] | acetaminophen / aspirin / caffeine Oral Tablet [Exaprin Plus] | 18, 22 |
| acetaminophen / aspirin / caffeine oral tablet [excedrin] | acetaminophen / aspirin / caffeine Oral Tablet [Excedrin] | 18, 22 |
| acetaminophen / aspirin / caffeine oral tablet [pamprin max formula] | acetaminophen / aspirin / caffeine Oral Tablet [Pamprin Max Formula] | 18, 22 |
| acetaminophen / aspirin / caffeine oral tablet [vanquish] | acetaminophen / aspirin / caffeine Oral Tablet [Vanquish] | 18, 22 |
| acetaminophen / aspirin / caffeine pill | acetaminophen / aspirin / caffeine Pill | 18, 22 |
| acetaminophen / aspirin / codeine | acetaminophen / aspirin / codeine | 18, 22 |
| acetaminophen / aspirin / diphenhydramine | acetaminophen / aspirin / diphenhydramine | 18, 22 |
| acetaminophen / aspirin / diphenhydramine citrate oral product | acetaminophen / aspirin / diphenhydramine citrate Oral Product | 18, 22 |
| acetaminophen / aspirin / diphenhydramine citrate oral tablet | acetaminophen / aspirin / diphenhydramine citrate Oral Tablet | 18, 22 |
| acetaminophen / aspirin / diphenhydramine citrate oral tablet [excedrin pm triple action] | acetaminophen / aspirin / diphenhydramine citrate Oral Tablet [Excedrin PM Triple Action] | 18, 22 |
| acetaminophen / aspirin / diphenhydramine citrate pill | acetaminophen / aspirin / diphenhydramine citrate Pill | 18, 22 |
| acetaminophen / aspirin / diphenhydramine oral product | acetaminophen / aspirin / diphenhydramine Oral Product | 18, 22 |
| acetaminophen / aspirin / diphenhydramine oral tablet | acetaminophen / aspirin / diphenhydramine Oral Tablet | 18, 22 |
| acetaminophen / aspirin / diphenhydramine oral tablet [excedrin pm triple action] | acetaminophen / aspirin / diphenhydramine Oral Tablet [Excedrin PM Triple Action] | 18, 22 |
| acetaminophen / aspirin / diphenhydramine pill | acetaminophen / aspirin / diphenhydramine Pill | 18, 22 |
| acetaminophen / aspirin / phenylpropanolamine | acetaminophen / aspirin / phenylpropanolamine | 18, 22 |
| acetaminophen / aspirin / salicylamide | acetaminophen / aspirin / salicylamide | 18, 22 |
| acetaminophen / aspirin oral powder | acetaminophen / aspirin Oral Powder | 18, 22 |
| acetaminophen / aspirin oral powder product | acetaminophen / aspirin Oral Powder Product | 18, 22 |
| acetaminophen / aspirin oral product | acetaminophen / aspirin Oral Product | 18, 22 |
| acetaminophen / aspirin oral tablet | acetaminophen / aspirin Oral Tablet | 18, 22 |
| acetaminophen / butabarbital | acetaminophen / butabarbital | 18, 88 |
| acetaminophen / butalbital | acetaminophen / butalbital | 8, 18 |
| acetaminophen / butalbital / caffeine | acetaminophen / butalbital / caffeine | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine | acetaminophen / butalbital / caffeine / codeine | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine oral capsule | acetaminophen / butalbital / caffeine / codeine Oral Capsule | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine oral capsule [fioricet with codeine] | acetaminophen / butalbital / caffeine / codeine Oral Capsule [Fioricet with Codeine] | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine oral product | acetaminophen / butalbital / caffeine / codeine Oral Product | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine phosphate oral capsule | acetaminophen / butalbital / caffeine / codeine phosphate Oral Capsule | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine phosphate oral capsule [fioricet with codeine] | acetaminophen / butalbital / caffeine / codeine phosphate Oral Capsule [Fioricet with Codeine] | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine phosphate oral product | acetaminophen / butalbital / caffeine / codeine phosphate Oral Product | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine phosphate pill | acetaminophen / butalbital / caffeine / codeine phosphate Pill | 8, 18 |
| acetaminophen / butalbital / caffeine / codeine pill | acetaminophen / butalbital / caffeine / codeine Pill | 8, 18 |
| acetaminophen / butalbital / caffeine / hydrocodone | acetaminophen / butalbital / caffeine / hydrocodone | 8, 18 |
| acetaminophen / butalbital / caffeine oral capsule | acetaminophen / butalbital / caffeine Oral Capsule | 8, 18 |
| acetaminophen / butalbital / caffeine oral capsule [capacet] | acetaminophen / butalbital / caffeine Oral Capsule [Capacet] | 8, 18 |
| acetaminophen / butalbital / caffeine oral capsule [esgic] | acetaminophen / butalbital / caffeine Oral Capsule [Esgic] | 8, 18 |
| acetaminophen / butalbital / caffeine oral capsule [fioricet] | acetaminophen / butalbital / caffeine Oral Capsule [Fioricet] | 8, 18 |
| acetaminophen / butalbital / caffeine oral capsule [zebutal] | acetaminophen / butalbital / caffeine Oral Capsule [Zebutal] | 8, 18 |
| acetaminophen / butalbital / caffeine oral liquid product | acetaminophen / butalbital / caffeine Oral Liquid Product | 8, 18 |
| acetaminophen / butalbital / caffeine oral product | acetaminophen / butalbital / caffeine Oral Product | 8, 18 |
| acetaminophen / butalbital / caffeine oral solution | acetaminophen / butalbital / caffeine Oral Solution | 8, 18 |
| acetaminophen / butalbital / caffeine oral solution [vanatol] | acetaminophen / butalbital / caffeine Oral Solution [Vanatol] | 8, 18 |
| acetaminophen / butalbital / caffeine oral solution [vtol] | acetaminophen / butalbital / caffeine Oral Solution [Vtol] | 8, 18 |
| acetaminophen / butalbital / caffeine oral tablet | acetaminophen / butalbital / caffeine Oral Tablet | 8, 18 |
| acetaminophen / butalbital / caffeine oral tablet [esgic] | acetaminophen / butalbital / caffeine Oral Tablet [Esgic] | 8, 18 |
| acetaminophen / butalbital / caffeine oral tablet [repan] | acetaminophen / butalbital / caffeine Oral Tablet [Repan] | 8, 18 |
| acetaminophen / butalbital / caffeine pill | acetaminophen / butalbital / caffeine Pill | 8, 18 |
| acetaminophen / butalbital / codeine | acetaminophen / butalbital / codeine | 8, 18 |
| acetaminophen / butalbital oral capsule | acetaminophen / butalbital Oral Capsule | 8, 18 |
| acetaminophen / butalbital oral product | acetaminophen / butalbital Oral Product | 8, 18 |
| acetaminophen / butalbital oral tablet | acetaminophen / butalbital Oral Tablet | 8, 18 |
| acetaminophen / butalbital oral tablet [allzital] | acetaminophen / butalbital Oral Tablet [Allzital] | 8, 18 |
| acetaminophen / butalbital oral tablet [bupap] | acetaminophen / butalbital Oral Tablet [Bupap] | 8, 18 |
| acetaminophen / butalbital oral tablet [marten-tab] | acetaminophen / butalbital Oral Tablet [Marten-Tab] | 8, 18 |
| acetaminophen / butalbital oral tablet [tencon] | acetaminophen / butalbital Oral Tablet [Tencon] | 8, 18 |
| acetaminophen / butalbital pill | acetaminophen / butalbital Pill | 8, 18 |
| acetaminophen / ibuprofen | acetaminophen / ibuprofen | 18, 43 |
| acetaminophen / ibuprofen injectable product | acetaminophen / ibuprofen Injectable Product | 18, 43 |
| acetaminophen / ibuprofen injection | acetaminophen / ibuprofen Injection | 18, 43 |
| acetaminophen / ibuprofen injection [combogesic] | acetaminophen / ibuprofen Injection [Combogesic] | 18, 43 |
| acetaminophen / ibuprofen oral liquid product | acetaminophen / ibuprofen Oral Liquid Product | 18, 43 |
| acetaminophen / ibuprofen oral product | acetaminophen / ibuprofen Oral Product | 18, 43 |
| acetaminophen / ibuprofen oral suspension | acetaminophen / ibuprofen Oral Suspension | 18, 43 |
| acetaminophen / ibuprofen oral tablet | acetaminophen / ibuprofen Oral Tablet | 18, 43 |
| acetaminophen / ibuprofen oral tablet [combogesic] | acetaminophen / ibuprofen Oral Tablet [Combogesic] | 18, 43 |
| acetaminophen / ibuprofen pill | acetaminophen / ibuprofen Pill | 18, 43 |
| acetaminophen / ketoprofen | acetaminophen / ketoprofen | 18, 26 |
| acetaminophen / phenobarbital | acetaminophen / phenobarbital | 18, 95 |
| acetaminophen / promethazine | acetaminophen / promethazine | 18, 64 |
| acetaminophen / promethazine hydrochloride oral liquid product | acetaminophen / promethazine hydrochloride Oral Liquid Product | 18, 64 |
| acetaminophen / promethazine hydrochloride oral product | acetaminophen / promethazine hydrochloride Oral Product | 18, 64 |
| acetaminophen / promethazine hydrochloride oral suspension | acetaminophen / promethazine hydrochloride Oral Suspension | 18, 64 |
| acetaminophen / promethazine oral liquid product | acetaminophen / promethazine Oral Liquid Product | 18, 64 |
| acetaminophen / promethazine oral product | acetaminophen / promethazine Oral Product | 18, 64 |
| acetaminophen / promethazine oral suspension | acetaminophen / promethazine Oral Suspension | 18, 64 |
| acetaminophen 10 mg/ml / ibuprofen 3 mg/ml [combogesic] | acetaminophen 10 MG/ML / ibuprofen 3 MG/ML [Combogesic] | 18, 43 |
| acetaminophen 110 mg / aspirin 162 mg / caffeine 32.4 mg / salicylamide 152 mg [exaprin] | acetaminophen 110 MG / aspirin 162 MG / caffeine 32.4 MG / salicylamide 152 MG [Exaprin] | 18, 22 |
| acetaminophen 110 mg / aspirin 162 mg / caffeine 32.4 mg / salicylamide 152 mg oral tablet | acetaminophen 110 MG / aspirin 162 MG / caffeine 32.4 MG / salicylamide 152 MG Oral Tablet | 18, 22 |
| acetaminophen 110 mg / aspirin 162 mg / caffeine 32.4 mg / salicylamide 152 mg oral tablet [exaprin] | acetaminophen 110 MG / aspirin 162 MG / caffeine 32.4 MG / salicylamide 152 MG Oral Tablet [Exaprin] | 18, 22 |
| acetaminophen 115 mg / aspirin 210 mg / caffeine 16 mg / salicylamide 65 mg [saleto] | acetaminophen 115 MG / aspirin 210 MG / caffeine 16 MG / salicylamide 65 MG [Saleto] | 18, 22 |
| acetaminophen 115 mg / aspirin 210 mg / caffeine 16 mg / salicylamide 65 mg oral tablet | acetaminophen 115 MG / aspirin 210 MG / caffeine 16 MG / salicylamide 65 MG Oral Tablet | 18, 22 |
| acetaminophen 115 mg / aspirin 210 mg / caffeine 16 mg / salicylamide 65 mg oral tablet [saleto] | acetaminophen 115 MG / aspirin 210 MG / caffeine 16 MG / salicylamide 65 MG Oral Tablet [Saleto] | 18, 22 |
| acetaminophen 160 mg / aspirin 230 mg / caffeine 33 mg oral tablet | acetaminophen 160 MG / aspirin 230 MG / caffeine 33 MG Oral Tablet | 18, 22 |
| acetaminophen 194 mg / aspirin 227 mg / caffeine 33 mg [vanquish] | acetaminophen 194 MG / aspirin 227 MG / caffeine 33 MG [Vanquish] | 18, 22 |
| acetaminophen 194 mg / aspirin 227 mg / caffeine 33 mg oral tablet | acetaminophen 194 MG / aspirin 227 MG / caffeine 33 MG Oral Tablet | 18, 22 |
| acetaminophen 194 mg / aspirin 227 mg / caffeine 33 mg oral tablet [vanquish] | acetaminophen 194 MG / aspirin 227 MG / caffeine 33 MG Oral Tablet [Vanquish] | 18, 22 |
| acetaminophen 21.7 mg/ml / butalbital 3.33 mg/ml / caffeine 2.67 mg/ml [vanatol] | acetaminophen 21.7 MG/ML / butalbital 3.33 MG/ML / caffeine 2.67 MG/ML [Vanatol] | 8, 18 |
| acetaminophen 21.7 mg/ml / butalbital 3.33 mg/ml / caffeine 2.67 mg/ml [vtol] | acetaminophen 21.7 MG/ML / butalbital 3.33 MG/ML / caffeine 2.67 MG/ML [Vtol] | 8, 18 |
| acetaminophen 21.7 mg/ml / butalbital 3.33 mg/ml / caffeine 2.67 mg/ml oral solution | acetaminophen 21.7 MG/ML / butalbital 3.33 MG/ML / caffeine 2.67 MG/ML Oral Solution | 8, 18 |
| acetaminophen 21.7 mg/ml / butalbital 3.33 mg/ml / caffeine 2.67 mg/ml oral solution [vanatol] | acetaminophen 21.7 MG/ML / butalbital 3.33 MG/ML / caffeine 2.67 MG/ML Oral Solution [Vanatol] | 8, 18 |
| acetaminophen 21.7 mg/ml / butalbital 3.33 mg/ml / caffeine 2.67 mg/ml oral solution [vtol] | acetaminophen 21.7 MG/ML / butalbital 3.33 MG/ML / caffeine 2.67 MG/ML Oral Solution [Vtol] | 8, 18 |
| acetaminophen 24 mg/ml / promethazine hydrochloride 0.3 mg/ml oral suspension | acetaminophen 24 MG/ML / promethazine hydrochloride 0.3 MG/ML Oral Suspension | 18, 64 |
| acetaminophen 25 mg/ml / ibuprofen 20 mg/ml oral suspension | acetaminophen 25 MG/ML / ibuprofen 20 MG/ML Oral Suspension | 18, 43 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg [anacin advanced headache formula] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG [Anacin Advanced Headache Formula] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg [arthriten inflammatory pain] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG [Arthriten Inflammatory Pain] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg [backaid ipf] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG [Backaid IPF] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg [exaprin plus] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG [Exaprin Plus] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg [excedrin] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG [Excedrin] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg [pamprin max formula] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG [Pamprin Max Formula] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral capsule | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Capsule | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet [anacin advanced headache formula] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Anacin Advanced Headache Formula] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet [arthriten inflammatory pain] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Arthriten Inflammatory Pain] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet [backaid ipf] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Backaid IPF] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet [exaprin plus] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Exaprin Plus] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet [excedrin] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Excedrin] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet [pamprin max formula] | acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Pamprin Max Formula] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / diphenhydramine citrate 38 mg [excedrin pm triple action] | acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG [Excedrin PM Triple Action] | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / diphenhydramine citrate 38 mg oral tablet | acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG Oral Tablet | 18, 22 |
| acetaminophen 250 mg / aspirin 250 mg / diphenhydramine citrate 38 mg oral tablet [excedrin pm triple action] | acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG Oral Tablet [Excedrin PM Triple Action] | 18, 22 |
| acetaminophen 250 mg / ibuprofen 125 mg oral tablet | acetaminophen 250 MG / ibuprofen 125 MG Oral Tablet | 18, 43 |
| acetaminophen 260 mg / aspirin 520 mg / caffeine 32.5 mg oral powder | acetaminophen 260 MG / aspirin 520 MG / caffeine 32.5 MG Oral Powder | 18, 22 |
| acetaminophen 300 mg / butalbital 50 mg / caffeine 40 mg / codeine phosphate 30 mg [fioricet with codeine] | acetaminophen 300 MG / butalbital 50 MG / caffeine 40 MG / codeine phosphate 30 MG [Fioricet with Codeine] | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg / caffeine 40 mg / codeine phosphate 30 mg oral capsule | acetaminophen 300 MG / butalbital 50 MG / caffeine 40 MG / codeine phosphate 30 MG Oral Capsule | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg / caffeine 40 mg / codeine phosphate 30 mg oral capsule [fioricet with codeine] | acetaminophen 300 MG / butalbital 50 MG / caffeine 40 MG / codeine phosphate 30 MG Oral Capsule [Fioricet with Codeine] | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg / caffeine 40 mg [fioricet] | acetaminophen 300 MG / butalbital 50 MG / caffeine 40 MG [Fioricet] | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg / caffeine 40 mg oral capsule | acetaminophen 300 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg / caffeine 40 mg oral capsule [fioricet] | acetaminophen 300 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule [Fioricet] | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg [bupap] | acetaminophen 300 MG / butalbital 50 MG [Bupap] | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg oral capsule | acetaminophen 300 MG / butalbital 50 MG Oral Capsule | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg oral tablet | acetaminophen 300 MG / butalbital 50 MG Oral Tablet | 8, 18 |
| acetaminophen 300 mg / butalbital 50 mg oral tablet [bupap] | acetaminophen 300 MG / butalbital 50 MG Oral Tablet [Bupap] | 8, 18 |
| acetaminophen 325 mg / aspirin 500 mg / caffeine 65 mg oral powder | acetaminophen 325 MG / aspirin 500 MG / caffeine 65 MG Oral Powder | 18, 22 |
| acetaminophen 325 mg / aspirin 500 mg oral powder | acetaminophen 325 MG / aspirin 500 MG Oral Powder | 18, 22 |
| acetaminophen 325 mg / butalbital 25 mg [allzital] | acetaminophen 325 MG / butalbital 25 MG [Allzital] | 8, 18 |
| acetaminophen 325 mg / butalbital 25 mg oral tablet | acetaminophen 325 MG / butalbital 25 MG Oral Tablet | 8, 18 |
| acetaminophen 325 mg / butalbital 25 mg oral tablet [allzital] | acetaminophen 325 MG / butalbital 25 MG Oral Tablet [Allzital] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg / codeine phosphate 30 mg oral capsule | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG / codeine phosphate 30 MG Oral Capsule | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg [capacet] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG [Capacet] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg [esgic] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG [Esgic] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg [repan] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG [Repan] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg [zebutal] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG [Zebutal] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg oral capsule | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg oral capsule [capacet] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule [Capacet] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg oral capsule [esgic] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule [Esgic] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg oral capsule [zebutal] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule [Zebutal] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg oral tablet | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG Oral Tablet | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg oral tablet [esgic] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG Oral Tablet [Esgic] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg / caffeine 40 mg oral tablet [repan] | acetaminophen 325 MG / butalbital 50 MG / caffeine 40 MG Oral Tablet [Repan] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg [marten-tab] | acetaminophen 325 MG / butalbital 50 MG [Marten-Tab] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg [tencon] | acetaminophen 325 MG / butalbital 50 MG [Tencon] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg oral capsule | acetaminophen 325 MG / butalbital 50 MG Oral Capsule | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg oral tablet | acetaminophen 325 MG / butalbital 50 MG Oral Tablet | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg oral tablet [marten-tab] | acetaminophen 325 MG / butalbital 50 MG Oral Tablet [Marten-Tab] | 8, 18 |
| acetaminophen 325 mg / butalbital 50 mg oral tablet [tencon] | acetaminophen 325 MG / butalbital 50 MG Oral Tablet [Tencon] | 8, 18 |
| acetaminophen 325 mg / ibuprofen 97.5 mg [combogesic] | acetaminophen 325 MG / ibuprofen 97.5 MG [Combogesic] | 18, 43 |
| acetaminophen 325 mg / ibuprofen 97.5 mg oral tablet | acetaminophen 325 MG / ibuprofen 97.5 MG Oral Tablet | 18, 43 |
| acetaminophen 325 mg / ibuprofen 97.5 mg oral tablet [combogesic] | acetaminophen 325 MG / ibuprofen 97.5 MG Oral Tablet [Combogesic] | 18, 43 |
| acetaminophen 500 mg / aspirin 500 mg / caffeine 130 mg oral powder | acetaminophen 500 MG / aspirin 500 MG / caffeine 130 MG Oral Powder | 18, 22 |
| acetaminophen 500 mg / aspirin 500 mg / caffeine 65 mg oral powder | acetaminophen 500 MG / aspirin 500 MG / caffeine 65 MG Oral Powder | 18, 22 |
| acetaminophen 500 mg / butalbital 50 mg / caffeine 40 mg oral capsule | acetaminophen 500 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule | 8, 18 |
| acetaminophen 500 mg / butalbital 50 mg / caffeine 40 mg oral tablet | acetaminophen 500 MG / butalbital 50 MG / caffeine 40 MG Oral Tablet | 8, 18 |
| acetaminophen 650 mg / butalbital 50 mg oral capsule | acetaminophen 650 MG / butalbital 50 MG Oral Capsule | 8, 18 |
| acetaminophen 650 mg / butalbital 50 mg oral tablet | acetaminophen 650 MG / butalbital 50 MG Oral Tablet | 8, 18 |
| allzital | Allzital | 8, 18 |
| allzital oral product | Allzital Oral Product | 8, 18 |
| allzital pill | Allzital Pill | 8, 18 |
| amobarbital / secobarbital | amobarbital / secobarbital | 7, 92 |
| amobarbital / secobarbital oral capsule | amobarbital / secobarbital Oral Capsule | 7, 92 |
| amobarbital / secobarbital oral product | amobarbital / secobarbital Oral Product | 7, 92 |
| amobarbital / secobarbital pill | amobarbital / secobarbital Pill | 7, 92 |
| amobarbital 100 mg / secobarbital 100 mg oral capsule | amobarbital 100 MG / secobarbital 100 MG Oral Capsule | 7, 92 |
| amobarbital 50 mg / secobarbital 50 mg oral capsule | amobarbital 50 MG / secobarbital 50 MG Oral Capsule | 7, 92 |
| amphetamine / phenobarbital | amphetamine / phenobarbital | 68, 95 |
| anacin advanced headache formula | Anacin Advanced Headache Formula | 18, 22 |
| anacin advanced headache formula oral product | Anacin Advanced Headache Formula Oral Product | 18, 22 |
| anacin advanced headache formula pill | Anacin Advanced Headache Formula Pill | 18, 22 |
| aprobarbital / butabarbital / phenobarbital | aprobarbital / butabarbital / phenobarbital | 88, 95 |
| arthriten inflammatory pain | Arthriten Inflammatory Pain | 18, 22 |
| arthriten inflammatory pain oral product | Arthriten Inflammatory Pain Oral Product | 18, 22 |
| arthriten inflammatory pain pill | Arthriten Inflammatory Pain Pill | 18, 22 |
| ascomp | Ascomp | 8, 22 |
| ascomp oral product | Ascomp Oral Product | 8, 22 |
| ascomp pill | Ascomp Pill | 8, 22 |
| aspirin / butalbital | aspirin / butalbital | 8, 22 |
| aspirin / butalbital / caffeine | aspirin / butalbital / caffeine | 8, 22 |
| aspirin / butalbital / caffeine / codeine | aspirin / butalbital / caffeine / codeine | 8, 22 |
| aspirin / butalbital / caffeine / codeine oral capsule | aspirin / butalbital / caffeine / codeine Oral Capsule | 8, 22 |
| aspirin / butalbital / caffeine / codeine oral capsule [ascomp] | aspirin / butalbital / caffeine / codeine Oral Capsule [Ascomp] | 8, 22 |
| aspirin / butalbital / caffeine / codeine oral product | aspirin / butalbital / caffeine / codeine Oral Product | 8, 22 |
| aspirin / butalbital / caffeine / codeine phosphate oral capsule | aspirin / butalbital / caffeine / codeine phosphate Oral Capsule | 8, 22 |
| aspirin / butalbital / caffeine / codeine phosphate oral capsule [ascomp] | aspirin / butalbital / caffeine / codeine phosphate Oral Capsule [Ascomp] | 8, 22 |
| aspirin / butalbital / caffeine / codeine phosphate oral product | aspirin / butalbital / caffeine / codeine phosphate Oral Product | 8, 22 |
| aspirin / butalbital / caffeine / codeine phosphate pill | aspirin / butalbital / caffeine / codeine phosphate Pill | 8, 22 |
| aspirin / butalbital / caffeine / codeine pill | aspirin / butalbital / caffeine / codeine Pill | 8, 22 |
| aspirin / butalbital / caffeine / phenacetin | aspirin / butalbital / caffeine / phenacetin | 8, 22 |
| aspirin / butalbital / caffeine oral capsule | aspirin / butalbital / caffeine Oral Capsule | 8, 22 |
| aspirin / butalbital / caffeine oral product | aspirin / butalbital / caffeine Oral Product | 8, 22 |
| aspirin / butalbital / caffeine oral tablet | aspirin / butalbital / caffeine Oral Tablet | 8, 22 |
| aspirin / butalbital / caffeine pill | aspirin / butalbital / caffeine Pill | 8, 22 |
| aspirin / butalbital oral tablet | aspirin / butalbital Oral Tablet | 8, 22 |
| aspirin / caffeine / dihydrocodeine / promethazine | aspirin / caffeine / dihydrocodeine / promethazine | 22, 64 |
| aspirin / papaverine / phenobarbital | aspirin / papaverine / phenobarbital | 22, 95 |
| aspirin / phenobarbital | aspirin / phenobarbital | 22, 95 |
| aspirin / promethazine / pseudoephedrine | aspirin / promethazine / pseudoephedrine | 22, 64 |
| aspirin 325 mg / butalbital 50 mg / caffeine 40 mg / codeine phosphate 30 mg [ascomp] | aspirin 325 MG / butalbital 50 MG / caffeine 40 MG / codeine phosphate 30 MG [Ascomp] | 8, 22 |
| aspirin 325 mg / butalbital 50 mg / caffeine 40 mg / codeine phosphate 30 mg oral capsule | aspirin 325 MG / butalbital 50 MG / caffeine 40 MG / codeine phosphate 30 MG Oral Capsule | 8, 22 |
| aspirin 325 mg / butalbital 50 mg / caffeine 40 mg / codeine phosphate 30 mg oral capsule [ascomp] | aspirin 325 MG / butalbital 50 MG / caffeine 40 MG / codeine phosphate 30 MG Oral Capsule [Ascomp] | 8, 22 |
| aspirin 325 mg / butalbital 50 mg / caffeine 40 mg oral capsule | aspirin 325 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule | 8, 22 |
| aspirin 325 mg / butalbital 50 mg / caffeine 40 mg oral tablet | aspirin 325 MG / butalbital 50 MG / caffeine 40 MG Oral Tablet | 8, 22 |
| aspirin 500 mg / butalbital 50 mg / caffeine 40 mg oral capsule | aspirin 500 MG / butalbital 50 MG / caffeine 40 MG Oral Capsule | 8, 22 |
| backaid ipf | Backaid IPF | 18, 22 |
| backaid ipf oral product | Backaid IPF Oral Product | 18, 22 |
| backaid ipf pill | Backaid IPF Pill | 18, 22 |
| bupap | Bupap | 8, 18 |
| bupap oral product | Bupap Oral Product | 8, 18 |
| bupap pill | Bupap Pill | 8, 18 |
| butabarbital / phenobarbital / secobarbital | butabarbital / phenobarbital / secobarbital | 7, 88, 95 |
| capacet | Capacet | 8, 18 |
| capacet oral product | Capacet Oral Product | 8, 18 |
| capacet pill | Capacet Pill | 8, 18 |
| cartridge | Cartridge | 61, 86 |
| chewable product | Chewable Product | 18, 22, 43 |
| chewable tablet | Chewable Tablet | 18, 22, 43 |
| combogesic | Combogesic | 18, 43 |
| combogesic injectable product | Combogesic Injectable Product | 18, 43 |
| combogesic oral product | Combogesic Oral Product | 18, 43 |
| combogesic pill | Combogesic Pill | 18, 43 |
| delayed release oral capsule | Delayed Release Oral Capsule | 57, 72 |
| disintegrating oral product | Disintegrating Oral Product | 18, 22, 29, 68 |
| disintegrating oral tablet | Disintegrating Oral Tablet | 18, 22, 29, 68 |
| effervescent oral tablet | Effervescent Oral Tablet | 18, 22 |
| esgic | Esgic | 8, 18 |
| esgic oral product | Esgic Oral Product | 8, 18 |
| esgic pill | Esgic Pill | 8, 18 |
| exaprin | Exaprin | 18, 22 |
| exaprin oral product | Exaprin Oral Product | 18, 22 |
| exaprin pill | Exaprin Pill | 18, 22 |
| exaprin plus | Exaprin Plus | 18, 22 |
| exaprin plus oral product | Exaprin Plus Oral Product | 18, 22 |
| exaprin plus pill | Exaprin Plus Pill | 18, 22 |
| excedrin | Excedrin | 18, 22 |
| excedrin oral product | Excedrin Oral Product | 18, 22 |
| excedrin pill | Excedrin Pill | 18, 22 |
| excedrin pm triple action | Excedrin PM Triple Action | 18, 22 |
| excedrin pm triple action oral product | Excedrin PM Triple Action Oral Product | 18, 22 |
| excedrin pm triple action pill | Excedrin PM Triple Action Pill | 18, 22 |
| extended release oral capsule | Extended Release Oral Capsule | 20, 22, 25, 26, 34, 38, 43, 44, 47, 51, 68, 77 |
| extended release oral tablet | Extended Release Oral Tablet | 11, 18, 29, 33, 34, 43, 44, 68, 69, 74, 78, 80, 95 |
| fioricet | Fioricet | 8, 18 |
| fioricet oral product | Fioricet Oral Product | 8, 18 |
| fioricet pill | Fioricet Pill | 8, 18 |
| fioricet with codeine | Fioricet with Codeine | 8, 18 |
| fioricet with codeine oral product | Fioricet with Codeine Oral Product | 8, 18 |
| fioricet with codeine pill | Fioricet with Codeine Pill | 8, 18 |
| granule product | Granule Product | 18, 22, 36 |
| granules for oral solution | Granules for Oral Solution | 18, 22 |
| inhalant product | Inhalant Product | 33, 34, 35, 52 |
| inhalation solution | Inhalation Solution | 34, 52 |
| injectable product | Injectable Product | 6, 10, 12, 15, 18, 20, 23, 26, 33, 34, 43, 44, 45, 47, 51, 53, 54, 58, 59, 60, 61, 64, 65, 72, 78, 79, 81, 82, 83, 84, 85, 86, 92, 95, 99 |
| injectable solution | Injectable Solution | 6, 23, 26, 33, 34, 44, 47, 53, 59, 60, 61, 65, 72, 78, 79, 82, 85, 95 |
| injection | Injection | 15, 18, 20, 33, 43, 45, 51, 53, 54, 58, 60, 61, 64, 72, 83, 84, 85, 86, 92, 95, 99 |
| lozenge product | Lozenge Product | 25, 86 |
| marten-tab | Marten-Tab | 8, 18 |
| marten-tab oral product | Marten-Tab Oral Product | 8, 18 |
| marten-tab pill | Marten-Tab Pill | 8, 18 |
| mephobarbital / phenobarbital / phenytoin | mephobarbital / phenobarbital / phenytoin | 94, 95 |
| metered dose inhaler | Metered Dose Inhaler | 34, 35 |
| ophthalmic product | Ophthalmic Product | 25, 32, 48, 79 |
| ophthalmic solution | Ophthalmic Solution | 25, 32, 48, 79 |
| oral capsule | Oral Capsule | 3, 7, 8, 18, 22, 23, 24, 26, 27, 29, 30, 37, 38, 40, 41, 43, 44, 46, 47, 51, 55, 57, 62, 64, 65, 91, 92, 95, 98 |
| oral granules | Oral Granules | 18, 36 |
| oral liquid product | Oral Liquid Product | 5, 8, 18, 19, 22, 23, 29, 33, 34, 37, 43, 47, 51, 52, 53, 63, 64, 68, 71, 77, 78, 82, 88, 91, 95, 96 |
| oral lozenge | Oral Lozenge | 25, 86 |
| oral powder | Oral Powder | 18, 22 |
| oral powder product | Oral Powder Product | 5, 9, 18, 22, 30 |
| oral product | Oral Product | 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 86, 88, 91, 92, 93, 94, 95, 96, 97, 98 |
| oral solution | Oral Solution | 5, 8, 18, 19, 22, 23, 33, 34, 47, 51, 52, 53, 63, 64, 77, 82, 88, 91, 95 |
| oral suspension | Oral Suspension | 18, 29, 43, 64, 71, 78, 96 |
| oral tablet | Oral Tablet | 1, 2, 4, 5, 8, 9, 10, 11, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31, 32, 33, 34, 36, 38, 39, 40, 42, 43, 45, 47, 48, 49, 50, 51, 52, 53, 56, 57, 61, 62, 63, 64, 66, 67, 68, 69, 70, 71, 73, 74, 75, 76, 77, 78, 79, 80, 82, 88, 92, 93, 94, 95, 96, 97, 98 |
| pamprin max formula | Pamprin Max Formula | 18, 22 |
| pamprin max formula oral product | Pamprin Max Formula Oral Product | 18, 22 |
| pamprin max formula pill | Pamprin Max Formula Pill | 18, 22 |
| pill | Pill | 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 55, 56, 57, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 82, 84, 86, 88, 91, 92, 93, 94, 95, 96, 97, 98 |
| powder for oral solution | Powder for Oral Solution | 5, 18 |
| powder for oral suspension | Powder for Oral Suspension | 9, 30 |
| prefilled syringe | Prefilled Syringe | 61, 72, 86 |
| rectal product | Rectal Product | 18, 22, 25, 26, 64 |
| rectal suppository | Rectal Suppository | 18, 22, 25, 26, 64 |
| repan | Repan | 8, 18 |
| repan oral product | Repan Oral Product | 8, 18 |
| repan pill | Repan Pill | 8, 18 |
| saleto | Saleto | 18, 22 |
| saleto oral product | Saleto Oral Product | 18, 22 |
| saleto pill | Saleto Pill | 18, 22 |
| sublingual product | Sublingual Product | 84, 86 |
| sublingual tablet | Sublingual Tablet | 84, 86 |
| tablet for oral suspension | Tablet for Oral Suspension | 37, 82 |
| tencon | Tencon | 8, 18 |
| tencon oral product | Tencon Oral Product | 8, 18 |
| tencon pill | Tencon Pill | 8, 18 |
| topical gel | Topical Gel | 3, 26, 43 |
| topical product | Topical Product | 3, 23, 26, 43, 86 |
| vanatol | Vanatol | 8, 18 |
| vanatol oral liquid product | Vanatol Oral Liquid Product | 8, 18 |
| vanatol oral product | Vanatol Oral Product | 8, 18 |
| vanquish | Vanquish | 18, 22 |
| vanquish oral product | Vanquish Oral Product | 18, 22 |
| vanquish pill | Vanquish Pill | 18, 22 |
| vtol | Vtol | 8, 18 |
| vtol oral liquid product | Vtol Oral Liquid Product | 8, 18 |
| vtol oral product | Vtol Oral Product | 8, 18 |
| zebutal | Zebutal | 8, 18 |
| zebutal oral product | Zebutal Oral Product | 8, 18 |
| zebutal pill | Zebutal Pill | 8, 18 |
| {100 (acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet [excedrin]) / 24 (acetaminophen 250 mg / aspirin 250 mg / diphenhydramine citrate 38 mg oral tablet [excedrin pm triple action]) } pack [excedrin pm triple action caplets and excedrin extra strength pain reliever] | {100 (acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Excedrin]) / 24 (acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG Oral Tablet [Excedrin PM Triple Action]) } Pack [Excedrin PM Triple Action Caplets and Excedrin Extra Strength Pain Reliever] | 18, 22 |
| {100 (acetaminophen 250 mg / aspirin 250 mg / caffeine 65 mg oral tablet) / 24 (acetaminophen 250 mg / aspirin 250 mg / diphenhydramine citrate 38 mg oral tablet) } pack | {100 (acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet) / 24 (acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG Oral Tablet) } Pack | 18, 22 |

## DailyMed retrieval

- Stored medicine-label records: **0** (0 medicines).
- Medicines whose verification details mention DailyMed unavailability/failure: **83**.
- Import attempts whose recorded error mentions DailyMed: **0**.
- DailyMed provenance/source URL rows: **99**.

A DailyMed source/query URL is provenance and does not prove a successful label retrieval. Failures are only counted where explicit text is stored; absence of a failure message is not evidence of success.

## Audit integrity and limitations

- SQLite opened using read-only URI mode; schema tables seen: `import_attempts, medicine_aliases, medicine_identifiers, medicine_ingredients, medicine_labels, medicine_sources, medicines`.
- Database SHA-256 before audit: `50b4375063164b22759be050fd38cc1bb7e40b5ef70ad2d149c1372f755940fb`; after audit: `50b4375063164b22759be050fd38cc1bb7e40b5ef70ad2d149c1372f755940fb`.
- Stored model-support flags/profile IDs disagree with recomputed matching on **0** records.
- PubChem verification count means status `verified` plus non-empty, RDKit-parseable stored SMILES; it does not independently re-contact PubChem.
- Identifier conflicts are limited to column-vs-identifier-table disagreement and repeated RxCUI values. Repeated CID/InChIKey values are listed as possible shared-structure/duplicate candidates, not automatically errors.
- DailyMed outcomes are limited to information persisted in this database; transient API failures not recorded there cannot be reconstructed.
- No model checkpoint was loaded and no inference was run; profile compatibility was checked against the local structure catalogue and its source pharmacology fields.

## Export files

- `model_supported_medicines.csv` â€” exact profile matches with required pharmacology fields.
- `unsupported_medicines.csv` â€” all other records, including structure validity and per-record failure reason.


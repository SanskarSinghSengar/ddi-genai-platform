# Focused Phase 1.5 data-quality investigation

This review uses the local raw dataset and Phase 1 audit outputs only. No dataset rows were changed or removed, no packages were installed, no models were trained, and no external data was used. Test inspection was limited to Pair_ID, SMILES_A/SMILES_B, and the six pharmacology fields needed for missingness; **no test labels or targets were read**.

Unordered pair identity uses the exact raw SMILES strings, sorted lexicographically and named Drug A / Drug B below. No canonicalization was performed.

## Repeated unordered training pairs

Found **489 repeated unordered pair groups**, representing 989 rows. Full per-group records, including all Pair_IDs, raw SMILES identifiers, orientation counts, observed severity labels, and conflicting target names are in `artifacts/data_audit/data_quality_report.json`.

- Groups containing both orientations: 32.
- Groups with severity conflicts: 29.
- Groups with any conflict in the complete 100-target vector: 294.

## Severity-conflicting groups

| Pair_IDs | Occurrences | Severity labels | Both orientations | Binary conflict | PRR conflict |
| --- | --- | --- | --- | --- | --- |
| `Train_001146`, `Train_011145` | 2 | Major, Moderate | False | False | False |
| `Train_003846`, `Train_010922` | 2 | Major, Moderate | False | True | True |
| `Train_003841`, `Train_010895` | 2 | Major, Moderate | False | False | False |
| `Train_003833`, `Train_010864` | 2 | Major, Moderate | False | True | True |
| `Train_003837`, `Train_010905` | 2 | Major, Moderate | False | False | False |
| `Train_003839`, `Train_010893` | 2 | Major, Moderate | False | False | False |
| `Train_003834`, `Train_010892` | 2 | Major, Moderate | False | True | True |
| `Train_003843`, `Train_010910` | 2 | Major, Moderate | False | False | False |
| `Train_003847`, `Train_010907`, `Train_010924` | 3 | Major, Moderate | False | True | True |
| `Train_003549`, `Train_010909` | 2 | Major, Moderate | True | True | True |
| `Train_003836`, `Train_010904` | 2 | Major, Moderate | False | True | True |
| `Train_003832`, `Train_010862` | 2 | Major, Moderate | False | False | False |
| `Train_003889`, `Train_005223` | 2 | Major, Moderate | False | True | True |
| `Train_005301`, `Train_014861` | 2 | Minor, Moderate | False | True | True |
| `Train_003842`, `Train_010903` | 2 | Major, Moderate | False | False | False |
| `Train_002690`, `Train_008726` | 2 | Major, Moderate | False | False | False |
| `Train_001144`, `Train_011150` | 2 | Major, Moderate | False | False | False |
| `Train_003838`, `Train_010908` | 2 | Major, Moderate | False | False | False |
| `Train_001139`, `Train_011156` | 2 | Major, Moderate | False | True | True |
| `Train_001145`, `Train_011144` | 2 | Major, Moderate | False | True | True |
| `Train_003840`, `Train_010894` | 2 | Major, Moderate | False | False | False |
| `Train_003865`, `Train_005267` | 2 | Major, Moderate | False | True | True |
| `Train_003402`, `Train_006975` | 2 | Major, Moderate | False | True | True |
| `Train_001630`, `Train_011352` | 2 | Major, Moderate | False | False | False |
| `Train_000602`, `Train_007003` | 2 | Major, Moderate | False | True | True |
| `Train_000607`, `Train_000608`, `Train_007006`, `Train_007013` | 4 | Major, Moderate | False | False | True |
| `Train_000599`, `Train_006995` | 2 | Major, Moderate | False | True | True |
| `Train_010999`, `Train_015051` | 2 | Minor, Moderate | False | True | True |
| `Train_003399`, `Train_006983` | 2 | Major, Moderate | False | True | True |

## Target conflict types

| Conflict combination | Group count |
| --- | --- |
| no conflicts | 183 |
| PRR only | 30 |
| binary + PRR | 247 |
| severity only | 12 |
| severity + PRR | 1 |
| severity + binary + PRR | 16 |

Among the 294 conflicting 100-target vectors: **0** conflict only in binary targets, **31** only in PRR targets, and **263** in both target families. Severity conflicts are counted separately; combinations are shown in the table.

## Train/test overlap

Found **12 unordered pairs** in both train and test. All are reversed-only across splits. Test labels and targets were not read.

| Train Pair_IDs | Test Pair_IDs | Drug A raw SMILES | Drug B raw SMILES | Reversed only |
| --- | --- | --- | --- | --- |
| `Train_007729` | `Test_002778` | `C=CC1CN2CCC1CC2C(O)c1ccnc2ccc(OC)cc12` | `Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1` | True |
| `Train_005062` | `Test_003377` | `C=CCC1C=C(C)CC(C)CC(OC)C2OC(O)(C(=O)C(=O)N3CCCCC3C(=O)OC(C(C)=CC3CCC(O)C(OC)C3)C(C)C(O)CC1=O)C(C)CC2OC` | `COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(=O)CO)CC3OC1CC(N)C(O)C(C)O1` | True |
| `Train_014503` | `Test_001967` | `CC(=O)OC12COC1CC(O)C1(C)C(=O)C(O)C3=C(C)C(OC(=O)C(O)C(NC(=O)OC(C)(C)C)c4ccccc4)CC(O)(C(OC(=O)c4ccccc4)C21)C3(C)C` | `COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(=O)CO)CC3OC1CC(N)C(O)C(C)O1` | True |
| `Train_006446` | `Test_003111` | `CC(CN1c2ccccc2Sc2ccccc21)N(C)C` | `O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1` | True |
| `Train_002752` | `Test_000915` | `CC1COc2c(N3CCN(C)CC3)c(F)cc3c(=O)c(C(=O)O)cn1c23` | `CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2c[nH]c3ncc(-c4ccc(Cl)cc4)cc23)c1F` | True |
| `Train_004479` | `Test_001481` | `CC=CCC(C)C(O)C1C(=O)NC(CC)C(=O)N(C)CC(=O)N(C)C(CC(C)C)C(=O)NC(C(C)C)C(=O)N(C)C(CC(C)C)C(=O)NC(C)C(=O)NC(C)C(=O)N(C)C(CC(C)C)C(=O)N(C)C(CC(C)C)C(=O)N(C)C(C(C)C)C(=O)N1C` | `COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1` | True |
| `Train_015134` | `Test_003883` | `CCCCNC(=O)NS(=O)(=O)c1ccc(C)cc1` | `COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1` | True |
| `Train_002852` | `Test_000893` | `CCN(CC)CCCC(C)Nc1ccnc2cc(Cl)ccc12` | `CN(C)CCCC1(c2ccc(F)cc2)OCc2cc(C#N)ccc21` | True |
| `Train_013688` | `Test_001843` | `CN(C)CCCC1(c2ccc(F)cc2)OCc2cc(C#N)ccc21` | `CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5` | True |
| `Train_012209` | `Test_003097` | `CN1C(=O)CC(=O)N(c2ccccc2)c2cc(Cl)ccc21` | `O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1` | True |
| `Train_007989` | `Test_003112` | `COc1cc(C(C)=O)ccc1OCCCN1CCC(c2noc3cc(F)ccc23)CC1` | `O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1` | True |
| `Train_012205` | `Test_002495` | `Clc1cccc(Cl)c1NC1=NCCN1` | `O=C(O)COCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1` | True |

## Severity

Training severity values: `Major`, `Minor`, `Moderate`. Counts: `{"Major": 4086, "Minor": 630, "Moderate": 10568}`. Contraindication has **0** training examples. No synthetic examples were created.

## Missing pharmacology fields

Percentages use all rows in the corresponding split; missing values here are empty cells.

| Column | Train missing / rows | Train % | Test missing / rows | Test % |
| --- | --- | --- | --- | --- |
| `Indication_A` | 2,922 / 15,284 | 19.118032% | 779 / 3,974 | 19.602416% |
| `Warning_A` | 4,758 / 15,284 | 31.130594% | 1,237 / 3,974 | 31.127328% |
| `CYP450_Enzymes_A` | 9,089 / 15,284 | 59.467417% | 2,500 / 3,974 | 62.908908% |
| `Indication_B` | 1,730 / 15,284 | 11.319026% | 421 / 3,974 | 10.593860% |
| `Warning_B` | 1,730 / 15,284 | 11.319026% | 421 / 3,974 | 10.593860% |
| `CYP450_Enzymes_B` | 7,193 / 15,284 | 47.062287% | 1,886 / 3,974 | 47.458480% |

## Notes

- Conflicts are documented, not resolved. No rows were deduplicated or rewritten.
- SMILES identifiers are exact strings; alternate encodings for the same chemical structure may not be recognized as matches.

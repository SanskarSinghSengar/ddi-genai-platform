# Curated Medicine Name Catalogue Audit

Audit date: 2026-11-14

## Eligibility method

The audit used the existing model profile inventory, ingredient/brand mapping audit, saved medicine SQLite catalogue, and saved PubChem/RxNorm provenance. A medicine entry is admitted only when a verified RxNorm-backed medicine record resolves by exact, stereochemistry-preserving structure to an existing model profile and dataset structure. Records with unresolved structures, no exact profile, or a combination generic name are excluded. Product strengths, dosage forms, and aliases are grouped by exact model profile. The API-level product mapping audit provides a further structure-linked RxNorm verification for 31 of the entries.

No external records were imported. Chemical-only identities without a verified RxNorm medicine relationship are not used as Medicine Name results.

## Audit results

| Measure | Result |
| --- | ---: |
| Dataset chemical structures | 983 |
| Structures with exact existing model profiles | 983 |
| Structures with exact PubChem identity matches | 973 |
| Structures linked to verified RxNorm products in the mapping audit | 32 |
| Verified RxNorm product concepts in the mapping audit | 933 |
| Combination product concepts excluded | 549 |
| Single-ingredient product concepts before structure deduplication | 384 |
| Verified medicine SQLite records | 98 |
| SQLite records with an exact dataset structure/profile match | 91 |
| SQLite records without an exact dataset structure/profile match | 7 |
| Unique generic medicines with exact model profiles | 91 |
| Repeated product/form/strength concepts collapsed within mapped structures | 353 |
| Duplicate generic display names across distinct eligible profiles | 0 |
| Dataset structures without an eligible verified medicine-name relationship | 892 |

All 983 structures have exact model profiles; the 892 structures omitted from Medicine Name lack a verified medicine-name relationship in the saved medicine sources. They remain browseable in Salt / Chemical Identity. The 7 verified SQLite identities without exact dataset profile matches are excluded.

The target of 100 is not achievable from the current saved, exact-profile, RxNorm-backed medicine records. The result is 91; reaching 100 would require new verified records, which this implementation does not import.

## Final Medicine Name catalogue

One generic entry per exact profile, in alphabetical order:

1. Acebutolol
2. Acetaminophen
3. Acetazolamide
4. Albuterol
5. Alfentanil
6. Aminoglutethimide
7. Amobarbital
8. Amphetamine
9. Anastrozole
10. Aspirin
11. Atenolol
12. Bepridil
13. Betaxolol
14. Bexarotene
15. Bicalutamide
16. Bisoprolol
17. Bupropion
18. Butabarbital
19. Butalbital
20. Calcium Acetate
21. Calcium Lactate
22. Carteolol
23. Clevidipine
24. Clofazimine
25. Dabrafenib
26. Deferoxamine
27. Delavirdine
28. Diatrizoic Acid
29. Diazoxide
30. Disopyramide
31. Dobutamine
32. Enasidenib
33. Erlotinib
34. Ethacrynate
35. Ethosuximide
36. Fenofibrate
37. Fenoprofen
38. Fentanyl
39. Fexofenadine
40. Flurbiprofen
41. Flutamide
42. Fospropofol
43. Glimepiride
44. Ibuprofen
45. Indapamide
46. Iodixanol
47. Iohexol
48. Ioxilan
49. Isoproterenol
50. Ivacaftor
51. Ketoprofen
52. Labetalol
53. Lofexidine
54. Memantine
55. Mephobarbital
56. Metaproterenol
57. Methadone
58. Methadyl Acetate
59. Methazolamide
60. Methohexital
61. Nilutamide
62. Ofloxacin
63. Osimertinib
64. Oxamniquine
65. Palbociclib
66. Paraldehyde
67. Pentoxifylline
68. Phenobarbital
69. Phenoxybenzamine
70. Phentermine
71. Pindolol
72. Pirbuterol
73. Prasugrel
74. Primidone
75. Promethazine
76. Propofol
77. Propranolol
78. Remifentanil
79. Secobarbital
80. Selexipag
81. Sibutramine
82. Sotalol
83. Sufentanil
84. Terbutaline
85. Trametinib
86. Trimeprazine
87. Trimipramine
88. Venetoclax
89. Vigabatrin
90. Warfarin
91. Zileuton

Paracetamol is a verified synonym for the exact structure displayed as Acetaminophen. Both searches return the same catalogue entry and model profile.

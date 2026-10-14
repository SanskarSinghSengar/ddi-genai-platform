# Dataset data dictionary and Phase 1 audit

Source files: `data/raw/train.csv`, `data/raw/test.csv`, and `data/raw/sample_submission.csv`. This document was generated from the local CSVs only. No outside dataset was used, no model was trained, and raw files were opened read-only.

## Profile

- Training rows/columns: 15,284 / 126
- Test rows/columns: 3,974 / 25
- Sample submission rows/columns: 3,974 / 102
- Severity labels: Major, Minor, Moderate; counts: `{"Major": 4086, "Minor": 630, "Moderate": 10568}`.
- Targets: 50 binary adverse-event columns and 50 PRR columns.
- Train/test exact unordered SMILES-pair overlap: 12; exact ordered overlap: 0; reversed orientation overlap: 12.
- Sample submission schema and Pair_ID order match test/training target schema: True / True.
- Inferred dtypes are determined by value inspection with the standard-library CSV parser; they are not pandas runtime dtypes.
- Missing values count empty/whitespace-only fields and explicit null tokens (`NA`, `N/A`, `NaN`, `null`, `none`, `<na>`). These categories are separately reported.
- SMILES are compared as raw strings. This audit does not canonicalize or chemically validate structures.

## Column roles

- Pair identifier: `Pair_ID`
- SMILES: `SMILES_A, SMILES_B`
- Other molecular identifiers/features: `none detected`
- Pharmacology inputs: Mechanism_A, Pharmacodynamics_A, Metabolism_A, Half_Life_A, Absorption_A, Toxicity_A, Protein_Binding_A, Elimination_Route_A, Mechanism_B, Pharmacodynamics_B, Metabolism_B, Half_Life_B, Absorption_B, Toxicity_B, Protein_Binding_B, Elimination_Route_B, Indication_A, Warning_A, CYP450_Enzymes_A, Indication_B, Warning_B, CYP450_Enzymes_B
- Severity target: `Severity`

## Severity distribution

| Label | Train rows |
| --- | --- |
| `Major` | 4086 |
| `Minor` | 630 |
| `Moderate` | 10568 |

## Binary adverse-event targets (train column order)

`Target_Binary_Abdominal_pain`, `Target_Binary_Anaemia`, `Target_Binary_Anxiety`, `Target_Binary_Arthralgia`, `Target_Binary_Asthenia`, `Target_Binary_Atrial_fibrillation`, `Target_Binary_Back_pain`, `Target_Binary_Chest_pain`, `Target_Binary_Condition_aggravated`, `Target_Binary_Confusional_state`, `Target_Binary_Constipation`, `Target_Binary_Cough`, `Target_Binary_Death`, `Target_Binary_Decreased_appetite`, `Target_Binary_Dehydration`, `Target_Binary_Depression`, `Target_Binary_Diarrhoea`, `Target_Binary_Dizziness`, `Target_Binary_Drug_ineffective`, `Target_Binary_Drug_interaction`, `Target_Binary_Dyspnoea`, `Target_Binary_Fall`, `Target_Binary_Fatigue`, `Target_Binary_Gait_disturbance`, `Target_Binary_General_physical_health_deterioration`, `Target_Binary_Haemoglobin_decreased`, `Target_Binary_Headache`, `Target_Binary_Hypertension`, `Target_Binary_Hypoaesthesia`, `Target_Binary_Hypotension`, `Target_Binary_Insomnia`, `Target_Binary_Loss_of_consciousness`, `Target_Binary_Malaise`, `Target_Binary_Myocardial_infarction`, `Target_Binary_Nausea`, `Target_Binary_Oedema_peripheral`, `Target_Binary_Pain`, `Target_Binary_Pain_in_extremity`, `Target_Binary_Pneumonia`, `Target_Binary_Pruritus`, `Target_Binary_Pyrexia`, `Target_Binary_Rash`, `Target_Binary_Renal_failure`, `Target_Binary_Renal_failure_acute`, `Target_Binary_Somnolence`, `Target_Binary_Tremor`, `Target_Binary_Urinary_tract_infection`, `Target_Binary_Vomiting`, `Target_Binary_Weight_decreased`, `Target_Binary_Weight_increased`

## PRR targets (train column order)

`Target_PRR_Abdominal_pain`, `Target_PRR_Anaemia`, `Target_PRR_Anxiety`, `Target_PRR_Arthralgia`, `Target_PRR_Asthenia`, `Target_PRR_Atrial_fibrillation`, `Target_PRR_Back_pain`, `Target_PRR_Chest_pain`, `Target_PRR_Condition_aggravated`, `Target_PRR_Confusional_state`, `Target_PRR_Constipation`, `Target_PRR_Cough`, `Target_PRR_Death`, `Target_PRR_Decreased_appetite`, `Target_PRR_Dehydration`, `Target_PRR_Depression`, `Target_PRR_Diarrhoea`, `Target_PRR_Dizziness`, `Target_PRR_Drug_ineffective`, `Target_PRR_Drug_interaction`, `Target_PRR_Dyspnoea`, `Target_PRR_Fall`, `Target_PRR_Fatigue`, `Target_PRR_Gait_disturbance`, `Target_PRR_General_physical_health_deterioration`, `Target_PRR_Haemoglobin_decreased`, `Target_PRR_Headache`, `Target_PRR_Hypertension`, `Target_PRR_Hypoaesthesia`, `Target_PRR_Hypotension`, `Target_PRR_Insomnia`, `Target_PRR_Loss_of_consciousness`, `Target_PRR_Malaise`, `Target_PRR_Myocardial_infarction`, `Target_PRR_Nausea`, `Target_PRR_Oedema_peripheral`, `Target_PRR_Pain`, `Target_PRR_Pain_in_extremity`, `Target_PRR_Pneumonia`, `Target_PRR_Pruritus`, `Target_PRR_Pyrexia`, `Target_PRR_Rash`, `Target_PRR_Renal_failure`, `Target_PRR_Renal_failure_acute`, `Target_PRR_Somnolence`, `Target_PRR_Tremor`, `Target_PRR_Urinary_tract_infection`, `Target_PRR_Vomiting`, `Target_PRR_Weight_decreased`, `Target_PRR_Weight_increased`

## Column dictionary

| Column | Role | Inferred dtype by file | Missing by file | Unique count (categorical fields) |
| --- | --- | --- | --- | --- |
| `Pair_ID` | Drug-pair row identifier | train: string/object, test: string/object, sample_submission: string/object | train: 0, test: 0, sample_submission: 0 | train: n/a, test: n/a, sample_submission: n/a |
| `SMILES_A` | Molecular structure (SMILES) | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `SMILES_B` | Molecular structure (SMILES) | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Mechanism_A` | Pharmacology: mechanism of action | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Pharmacodynamics_A` | Pharmacology: pharmacodynamics | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Metabolism_A` | Pharmacology: metabolism | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Half_Life_A` | Pharmacology: half-life | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Absorption_A` | Pharmacology: absorption | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Toxicity_A` | Pharmacology: toxicity | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Protein_Binding_A` | Pharmacology: protein binding | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Elimination_Route_A` | Pharmacology: elimination route | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Mechanism_B` | Pharmacology: mechanism of action | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Pharmacodynamics_B` | Pharmacology: pharmacodynamics | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Metabolism_B` | Pharmacology: metabolism | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Half_Life_B` | Pharmacology: half-life | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Absorption_B` | Pharmacology: absorption | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Toxicity_B` | Pharmacology: toxicity | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Protein_Binding_B` | Pharmacology: protein binding | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Elimination_Route_B` | Pharmacology: elimination route | train: string/object, test: string/object | train: 0, test: 0 | train: n/a, test: n/a |
| `Indication_A` | Pharmacology: indication | train: string/object, test: string/object | train: 2,922, test: 779 | train: n/a, test: n/a |
| `Warning_A` | Pharmacology: warning | train: string/object, test: string/object | train: 4,758, test: 1,237 | train: n/a, test: n/a |
| `CYP450_Enzymes_A` | Pharmacology: CYP450 enzyme information | train: string/object, test: string/object | train: 9,089, test: 2,500 | train: 102, test: 89 |
| `Indication_B` | Pharmacology: indication | train: string/object, test: string/object | train: 1,730, test: 421 | train: n/a, test: n/a |
| `Warning_B` | Pharmacology: warning | train: string/object, test: string/object | train: 1,730, test: 421 | train: n/a, test: n/a |
| `CYP450_Enzymes_B` | Pharmacology: CYP450 enzyme information | train: string/object, test: string/object | train: 7,193, test: 1,886 | train: 90, test: 80 |
| `Severity` | Severity classification target | train: string/object, sample_submission: string/object | train: 0, sample_submission: 0 | train: 3, sample_submission: 1 |
| `Target_Binary_Abdominal_pain` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Anaemia` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Anxiety` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Arthralgia` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Asthenia` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Atrial_fibrillation` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Back_pain` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Chest_pain` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Condition_aggravated` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Confusional_state` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Constipation` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Cough` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Death` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Decreased_appetite` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Dehydration` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Depression` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Diarrhoea` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Dizziness` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Drug_ineffective` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Drug_interaction` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Dyspnoea` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Fall` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Fatigue` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Gait_disturbance` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_General_physical_health_deterioration` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Haemoglobin_decreased` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Headache` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Hypertension` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Hypoaesthesia` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Hypotension` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Insomnia` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Loss_of_consciousness` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Malaise` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Myocardial_infarction` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Nausea` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Oedema_peripheral` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Pain` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Pain_in_extremity` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Pneumonia` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Pruritus` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Pyrexia` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Rash` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Renal_failure` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Renal_failure_acute` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Somnolence` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Tremor` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Urinary_tract_infection` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Vomiting` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Weight_decreased` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_Binary_Weight_increased` | Binary adverse-event target | train: int64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: 2, sample_submission: 1 |
| `Target_PRR_Abdominal_pain` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Anaemia` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Anxiety` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Arthralgia` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Asthenia` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Atrial_fibrillation` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Back_pain` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Chest_pain` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Condition_aggravated` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Confusional_state` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Constipation` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Cough` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Death` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Decreased_appetite` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Dehydration` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Depression` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Diarrhoea` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Dizziness` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Drug_ineffective` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Drug_interaction` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Dyspnoea` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Fall` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Fatigue` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Gait_disturbance` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_General_physical_health_deterioration` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Haemoglobin_decreased` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Headache` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Hypertension` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Hypoaesthesia` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Hypotension` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Insomnia` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Loss_of_consciousness` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Malaise` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Myocardial_infarction` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Nausea` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Oedema_peripheral` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Pain` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Pain_in_extremity` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Pneumonia` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Pruritus` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Pyrexia` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Rash` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Renal_failure` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Renal_failure_acute` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Somnolence` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Tremor` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Urinary_tract_infection` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Vomiting` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Weight_decreased` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |
| `Target_PRR_Weight_increased` | PRR regression target | train: float64-like, sample_submission: int64-like | train: 0, sample_submission: 0 | train: n/a, sample_submission: n/a |

## Exact column order: `train.csv`

1. `Pair_ID` ? string/object; missing 0 (0.0%).
2. `SMILES_A` ? string/object; missing 0 (0.0%).
3. `SMILES_B` ? string/object; missing 0 (0.0%).
4. `Mechanism_A` ? string/object; missing 0 (0.0%).
5. `Pharmacodynamics_A` ? string/object; missing 0 (0.0%).
6. `Metabolism_A` ? string/object; missing 0 (0.0%).
7. `Half_Life_A` ? string/object; missing 0 (0.0%).
8. `Absorption_A` ? string/object; missing 0 (0.0%).
9. `Toxicity_A` ? string/object; missing 0 (0.0%).
10. `Protein_Binding_A` ? string/object; missing 0 (0.0%).
11. `Elimination_Route_A` ? string/object; missing 0 (0.0%).
12. `Mechanism_B` ? string/object; missing 0 (0.0%).
13. `Pharmacodynamics_B` ? string/object; missing 0 (0.0%).
14. `Metabolism_B` ? string/object; missing 0 (0.0%).
15. `Half_Life_B` ? string/object; missing 0 (0.0%).
16. `Absorption_B` ? string/object; missing 0 (0.0%).
17. `Toxicity_B` ? string/object; missing 0 (0.0%).
18. `Protein_Binding_B` ? string/object; missing 0 (0.0%).
19. `Elimination_Route_B` ? string/object; missing 0 (0.0%).
20. `Indication_A` ? string/object; missing 2,922 (19.118032%).
21. `Warning_A` ? string/object; missing 4,758 (31.130594%).
22. `CYP450_Enzymes_A` ? string/object; missing 9,089 (59.467417%).
23. `Indication_B` ? string/object; missing 1,730 (11.319026%).
24. `Warning_B` ? string/object; missing 1,730 (11.319026%).
25. `CYP450_Enzymes_B` ? string/object; missing 7,193 (47.062287%).
26. `Severity` ? string/object; missing 0 (0.0%).
27. `Target_Binary_Abdominal_pain` ? int64-like; missing 0 (0.0%).
28. `Target_Binary_Anaemia` ? int64-like; missing 0 (0.0%).
29. `Target_Binary_Anxiety` ? int64-like; missing 0 (0.0%).
30. `Target_Binary_Arthralgia` ? int64-like; missing 0 (0.0%).
31. `Target_Binary_Asthenia` ? int64-like; missing 0 (0.0%).
32. `Target_Binary_Atrial_fibrillation` ? int64-like; missing 0 (0.0%).
33. `Target_Binary_Back_pain` ? int64-like; missing 0 (0.0%).
34. `Target_Binary_Chest_pain` ? int64-like; missing 0 (0.0%).
35. `Target_Binary_Condition_aggravated` ? int64-like; missing 0 (0.0%).
36. `Target_Binary_Confusional_state` ? int64-like; missing 0 (0.0%).
37. `Target_Binary_Constipation` ? int64-like; missing 0 (0.0%).
38. `Target_Binary_Cough` ? int64-like; missing 0 (0.0%).
39. `Target_Binary_Death` ? int64-like; missing 0 (0.0%).
40. `Target_Binary_Decreased_appetite` ? int64-like; missing 0 (0.0%).
41. `Target_Binary_Dehydration` ? int64-like; missing 0 (0.0%).
42. `Target_Binary_Depression` ? int64-like; missing 0 (0.0%).
43. `Target_Binary_Diarrhoea` ? int64-like; missing 0 (0.0%).
44. `Target_Binary_Dizziness` ? int64-like; missing 0 (0.0%).
45. `Target_Binary_Drug_ineffective` ? int64-like; missing 0 (0.0%).
46. `Target_Binary_Drug_interaction` ? int64-like; missing 0 (0.0%).
47. `Target_Binary_Dyspnoea` ? int64-like; missing 0 (0.0%).
48. `Target_Binary_Fall` ? int64-like; missing 0 (0.0%).
49. `Target_Binary_Fatigue` ? int64-like; missing 0 (0.0%).
50. `Target_Binary_Gait_disturbance` ? int64-like; missing 0 (0.0%).
51. `Target_Binary_General_physical_health_deterioration` ? int64-like; missing 0 (0.0%).
52. `Target_Binary_Haemoglobin_decreased` ? int64-like; missing 0 (0.0%).
53. `Target_Binary_Headache` ? int64-like; missing 0 (0.0%).
54. `Target_Binary_Hypertension` ? int64-like; missing 0 (0.0%).
55. `Target_Binary_Hypoaesthesia` ? int64-like; missing 0 (0.0%).
56. `Target_Binary_Hypotension` ? int64-like; missing 0 (0.0%).
57. `Target_Binary_Insomnia` ? int64-like; missing 0 (0.0%).
58. `Target_Binary_Loss_of_consciousness` ? int64-like; missing 0 (0.0%).
59. `Target_Binary_Malaise` ? int64-like; missing 0 (0.0%).
60. `Target_Binary_Myocardial_infarction` ? int64-like; missing 0 (0.0%).
61. `Target_Binary_Nausea` ? int64-like; missing 0 (0.0%).
62. `Target_Binary_Oedema_peripheral` ? int64-like; missing 0 (0.0%).
63. `Target_Binary_Pain` ? int64-like; missing 0 (0.0%).
64. `Target_Binary_Pain_in_extremity` ? int64-like; missing 0 (0.0%).
65. `Target_Binary_Pneumonia` ? int64-like; missing 0 (0.0%).
66. `Target_Binary_Pruritus` ? int64-like; missing 0 (0.0%).
67. `Target_Binary_Pyrexia` ? int64-like; missing 0 (0.0%).
68. `Target_Binary_Rash` ? int64-like; missing 0 (0.0%).
69. `Target_Binary_Renal_failure` ? int64-like; missing 0 (0.0%).
70. `Target_Binary_Renal_failure_acute` ? int64-like; missing 0 (0.0%).
71. `Target_Binary_Somnolence` ? int64-like; missing 0 (0.0%).
72. `Target_Binary_Tremor` ? int64-like; missing 0 (0.0%).
73. `Target_Binary_Urinary_tract_infection` ? int64-like; missing 0 (0.0%).
74. `Target_Binary_Vomiting` ? int64-like; missing 0 (0.0%).
75. `Target_Binary_Weight_decreased` ? int64-like; missing 0 (0.0%).
76. `Target_Binary_Weight_increased` ? int64-like; missing 0 (0.0%).
77. `Target_PRR_Abdominal_pain` ? float64-like; missing 0 (0.0%).
78. `Target_PRR_Anaemia` ? float64-like; missing 0 (0.0%).
79. `Target_PRR_Anxiety` ? float64-like; missing 0 (0.0%).
80. `Target_PRR_Arthralgia` ? float64-like; missing 0 (0.0%).
81. `Target_PRR_Asthenia` ? float64-like; missing 0 (0.0%).
82. `Target_PRR_Atrial_fibrillation` ? float64-like; missing 0 (0.0%).
83. `Target_PRR_Back_pain` ? float64-like; missing 0 (0.0%).
84. `Target_PRR_Chest_pain` ? float64-like; missing 0 (0.0%).
85. `Target_PRR_Condition_aggravated` ? float64-like; missing 0 (0.0%).
86. `Target_PRR_Confusional_state` ? float64-like; missing 0 (0.0%).
87. `Target_PRR_Constipation` ? float64-like; missing 0 (0.0%).
88. `Target_PRR_Cough` ? float64-like; missing 0 (0.0%).
89. `Target_PRR_Death` ? float64-like; missing 0 (0.0%).
90. `Target_PRR_Decreased_appetite` ? float64-like; missing 0 (0.0%).
91. `Target_PRR_Dehydration` ? float64-like; missing 0 (0.0%).
92. `Target_PRR_Depression` ? float64-like; missing 0 (0.0%).
93. `Target_PRR_Diarrhoea` ? float64-like; missing 0 (0.0%).
94. `Target_PRR_Dizziness` ? float64-like; missing 0 (0.0%).
95. `Target_PRR_Drug_ineffective` ? float64-like; missing 0 (0.0%).
96. `Target_PRR_Drug_interaction` ? float64-like; missing 0 (0.0%).
97. `Target_PRR_Dyspnoea` ? float64-like; missing 0 (0.0%).
98. `Target_PRR_Fall` ? float64-like; missing 0 (0.0%).
99. `Target_PRR_Fatigue` ? float64-like; missing 0 (0.0%).
100. `Target_PRR_Gait_disturbance` ? float64-like; missing 0 (0.0%).
101. `Target_PRR_General_physical_health_deterioration` ? float64-like; missing 0 (0.0%).
102. `Target_PRR_Haemoglobin_decreased` ? float64-like; missing 0 (0.0%).
103. `Target_PRR_Headache` ? float64-like; missing 0 (0.0%).
104. `Target_PRR_Hypertension` ? float64-like; missing 0 (0.0%).
105. `Target_PRR_Hypoaesthesia` ? float64-like; missing 0 (0.0%).
106. `Target_PRR_Hypotension` ? float64-like; missing 0 (0.0%).
107. `Target_PRR_Insomnia` ? float64-like; missing 0 (0.0%).
108. `Target_PRR_Loss_of_consciousness` ? float64-like; missing 0 (0.0%).
109. `Target_PRR_Malaise` ? float64-like; missing 0 (0.0%).
110. `Target_PRR_Myocardial_infarction` ? float64-like; missing 0 (0.0%).
111. `Target_PRR_Nausea` ? float64-like; missing 0 (0.0%).
112. `Target_PRR_Oedema_peripheral` ? float64-like; missing 0 (0.0%).
113. `Target_PRR_Pain` ? float64-like; missing 0 (0.0%).
114. `Target_PRR_Pain_in_extremity` ? float64-like; missing 0 (0.0%).
115. `Target_PRR_Pneumonia` ? float64-like; missing 0 (0.0%).
116. `Target_PRR_Pruritus` ? float64-like; missing 0 (0.0%).
117. `Target_PRR_Pyrexia` ? float64-like; missing 0 (0.0%).
118. `Target_PRR_Rash` ? float64-like; missing 0 (0.0%).
119. `Target_PRR_Renal_failure` ? float64-like; missing 0 (0.0%).
120. `Target_PRR_Renal_failure_acute` ? float64-like; missing 0 (0.0%).
121. `Target_PRR_Somnolence` ? float64-like; missing 0 (0.0%).
122. `Target_PRR_Tremor` ? float64-like; missing 0 (0.0%).
123. `Target_PRR_Urinary_tract_infection` ? float64-like; missing 0 (0.0%).
124. `Target_PRR_Vomiting` ? float64-like; missing 0 (0.0%).
125. `Target_PRR_Weight_decreased` ? float64-like; missing 0 (0.0%).
126. `Target_PRR_Weight_increased` ? float64-like; missing 0 (0.0%).

## Exact column order: `test.csv`

1. `Pair_ID` ? string/object; missing 0 (0.0%).
2. `SMILES_A` ? string/object; missing 0 (0.0%).
3. `SMILES_B` ? string/object; missing 0 (0.0%).
4. `Mechanism_A` ? string/object; missing 0 (0.0%).
5. `Mechanism_B` ? string/object; missing 0 (0.0%).
6. `Metabolism_A` ? string/object; missing 0 (0.0%).
7. `Metabolism_B` ? string/object; missing 0 (0.0%).
8. `Pharmacodynamics_A` ? string/object; missing 0 (0.0%).
9. `Pharmacodynamics_B` ? string/object; missing 0 (0.0%).
10. `Absorption_A` ? string/object; missing 0 (0.0%).
11. `Absorption_B` ? string/object; missing 0 (0.0%).
12. `Half_Life_A` ? string/object; missing 0 (0.0%).
13. `Half_Life_B` ? string/object; missing 0 (0.0%).
14. `Protein_Binding_A` ? string/object; missing 0 (0.0%).
15. `Protein_Binding_B` ? string/object; missing 0 (0.0%).
16. `Elimination_Route_A` ? string/object; missing 0 (0.0%).
17. `Elimination_Route_B` ? string/object; missing 0 (0.0%).
18. `Indication_A` ? string/object; missing 779 (19.602416%).
19. `Indication_B` ? string/object; missing 421 (10.59386%).
20. `Warning_A` ? string/object; missing 1,237 (31.127328%).
21. `Warning_B` ? string/object; missing 421 (10.59386%).
22. `Toxicity_A` ? string/object; missing 0 (0.0%).
23. `Toxicity_B` ? string/object; missing 0 (0.0%).
24. `CYP450_Enzymes_A` ? string/object; missing 2,500 (62.908908%).
25. `CYP450_Enzymes_B` ? string/object; missing 1,886 (47.45848%).

## Exact column order: `sample_submission.csv`

1. `Pair_ID` ? string/object; missing 0 (0.0%).
2. `Severity` ? string/object; missing 0 (0.0%).
3. `Target_Binary_Abdominal_pain` ? int64-like; missing 0 (0.0%).
4. `Target_Binary_Anaemia` ? int64-like; missing 0 (0.0%).
5. `Target_Binary_Anxiety` ? int64-like; missing 0 (0.0%).
6. `Target_Binary_Arthralgia` ? int64-like; missing 0 (0.0%).
7. `Target_Binary_Asthenia` ? int64-like; missing 0 (0.0%).
8. `Target_Binary_Atrial_fibrillation` ? int64-like; missing 0 (0.0%).
9. `Target_Binary_Back_pain` ? int64-like; missing 0 (0.0%).
10. `Target_Binary_Chest_pain` ? int64-like; missing 0 (0.0%).
11. `Target_Binary_Condition_aggravated` ? int64-like; missing 0 (0.0%).
12. `Target_Binary_Confusional_state` ? int64-like; missing 0 (0.0%).
13. `Target_Binary_Constipation` ? int64-like; missing 0 (0.0%).
14. `Target_Binary_Cough` ? int64-like; missing 0 (0.0%).
15. `Target_Binary_Death` ? int64-like; missing 0 (0.0%).
16. `Target_Binary_Decreased_appetite` ? int64-like; missing 0 (0.0%).
17. `Target_Binary_Dehydration` ? int64-like; missing 0 (0.0%).
18. `Target_Binary_Depression` ? int64-like; missing 0 (0.0%).
19. `Target_Binary_Diarrhoea` ? int64-like; missing 0 (0.0%).
20. `Target_Binary_Dizziness` ? int64-like; missing 0 (0.0%).
21. `Target_Binary_Drug_ineffective` ? int64-like; missing 0 (0.0%).
22. `Target_Binary_Drug_interaction` ? int64-like; missing 0 (0.0%).
23. `Target_Binary_Dyspnoea` ? int64-like; missing 0 (0.0%).
24. `Target_Binary_Fall` ? int64-like; missing 0 (0.0%).
25. `Target_Binary_Fatigue` ? int64-like; missing 0 (0.0%).
26. `Target_Binary_Gait_disturbance` ? int64-like; missing 0 (0.0%).
27. `Target_Binary_General_physical_health_deterioration` ? int64-like; missing 0 (0.0%).
28. `Target_Binary_Haemoglobin_decreased` ? int64-like; missing 0 (0.0%).
29. `Target_Binary_Headache` ? int64-like; missing 0 (0.0%).
30. `Target_Binary_Hypertension` ? int64-like; missing 0 (0.0%).
31. `Target_Binary_Hypoaesthesia` ? int64-like; missing 0 (0.0%).
32. `Target_Binary_Hypotension` ? int64-like; missing 0 (0.0%).
33. `Target_Binary_Insomnia` ? int64-like; missing 0 (0.0%).
34. `Target_Binary_Loss_of_consciousness` ? int64-like; missing 0 (0.0%).
35. `Target_Binary_Malaise` ? int64-like; missing 0 (0.0%).
36. `Target_Binary_Myocardial_infarction` ? int64-like; missing 0 (0.0%).
37. `Target_Binary_Nausea` ? int64-like; missing 0 (0.0%).
38. `Target_Binary_Oedema_peripheral` ? int64-like; missing 0 (0.0%).
39. `Target_Binary_Pain` ? int64-like; missing 0 (0.0%).
40. `Target_Binary_Pain_in_extremity` ? int64-like; missing 0 (0.0%).
41. `Target_Binary_Pneumonia` ? int64-like; missing 0 (0.0%).
42. `Target_Binary_Pruritus` ? int64-like; missing 0 (0.0%).
43. `Target_Binary_Pyrexia` ? int64-like; missing 0 (0.0%).
44. `Target_Binary_Rash` ? int64-like; missing 0 (0.0%).
45. `Target_Binary_Renal_failure` ? int64-like; missing 0 (0.0%).
46. `Target_Binary_Renal_failure_acute` ? int64-like; missing 0 (0.0%).
47. `Target_Binary_Somnolence` ? int64-like; missing 0 (0.0%).
48. `Target_Binary_Tremor` ? int64-like; missing 0 (0.0%).
49. `Target_Binary_Urinary_tract_infection` ? int64-like; missing 0 (0.0%).
50. `Target_Binary_Vomiting` ? int64-like; missing 0 (0.0%).
51. `Target_Binary_Weight_decreased` ? int64-like; missing 0 (0.0%).
52. `Target_Binary_Weight_increased` ? int64-like; missing 0 (0.0%).
53. `Target_PRR_Abdominal_pain` ? int64-like; missing 0 (0.0%).
54. `Target_PRR_Anaemia` ? int64-like; missing 0 (0.0%).
55. `Target_PRR_Anxiety` ? int64-like; missing 0 (0.0%).
56. `Target_PRR_Arthralgia` ? int64-like; missing 0 (0.0%).
57. `Target_PRR_Asthenia` ? int64-like; missing 0 (0.0%).
58. `Target_PRR_Atrial_fibrillation` ? int64-like; missing 0 (0.0%).
59. `Target_PRR_Back_pain` ? int64-like; missing 0 (0.0%).
60. `Target_PRR_Chest_pain` ? int64-like; missing 0 (0.0%).
61. `Target_PRR_Condition_aggravated` ? int64-like; missing 0 (0.0%).
62. `Target_PRR_Confusional_state` ? int64-like; missing 0 (0.0%).
63. `Target_PRR_Constipation` ? int64-like; missing 0 (0.0%).
64. `Target_PRR_Cough` ? int64-like; missing 0 (0.0%).
65. `Target_PRR_Death` ? int64-like; missing 0 (0.0%).
66. `Target_PRR_Decreased_appetite` ? int64-like; missing 0 (0.0%).
67. `Target_PRR_Dehydration` ? int64-like; missing 0 (0.0%).
68. `Target_PRR_Depression` ? int64-like; missing 0 (0.0%).
69. `Target_PRR_Diarrhoea` ? int64-like; missing 0 (0.0%).
70. `Target_PRR_Dizziness` ? int64-like; missing 0 (0.0%).
71. `Target_PRR_Drug_ineffective` ? int64-like; missing 0 (0.0%).
72. `Target_PRR_Drug_interaction` ? int64-like; missing 0 (0.0%).
73. `Target_PRR_Dyspnoea` ? int64-like; missing 0 (0.0%).
74. `Target_PRR_Fall` ? int64-like; missing 0 (0.0%).
75. `Target_PRR_Fatigue` ? int64-like; missing 0 (0.0%).
76. `Target_PRR_Gait_disturbance` ? int64-like; missing 0 (0.0%).
77. `Target_PRR_General_physical_health_deterioration` ? int64-like; missing 0 (0.0%).
78. `Target_PRR_Haemoglobin_decreased` ? int64-like; missing 0 (0.0%).
79. `Target_PRR_Headache` ? int64-like; missing 0 (0.0%).
80. `Target_PRR_Hypertension` ? int64-like; missing 0 (0.0%).
81. `Target_PRR_Hypoaesthesia` ? int64-like; missing 0 (0.0%).
82. `Target_PRR_Hypotension` ? int64-like; missing 0 (0.0%).
83. `Target_PRR_Insomnia` ? int64-like; missing 0 (0.0%).
84. `Target_PRR_Loss_of_consciousness` ? int64-like; missing 0 (0.0%).
85. `Target_PRR_Malaise` ? int64-like; missing 0 (0.0%).
86. `Target_PRR_Myocardial_infarction` ? int64-like; missing 0 (0.0%).
87. `Target_PRR_Nausea` ? int64-like; missing 0 (0.0%).
88. `Target_PRR_Oedema_peripheral` ? int64-like; missing 0 (0.0%).
89. `Target_PRR_Pain` ? int64-like; missing 0 (0.0%).
90. `Target_PRR_Pain_in_extremity` ? int64-like; missing 0 (0.0%).
91. `Target_PRR_Pneumonia` ? int64-like; missing 0 (0.0%).
92. `Target_PRR_Pruritus` ? int64-like; missing 0 (0.0%).
93. `Target_PRR_Pyrexia` ? int64-like; missing 0 (0.0%).
94. `Target_PRR_Rash` ? int64-like; missing 0 (0.0%).
95. `Target_PRR_Renal_failure` ? int64-like; missing 0 (0.0%).
96. `Target_PRR_Renal_failure_acute` ? int64-like; missing 0 (0.0%).
97. `Target_PRR_Somnolence` ? int64-like; missing 0 (0.0%).
98. `Target_PRR_Tremor` ? int64-like; missing 0 (0.0%).
99. `Target_PRR_Urinary_tract_infection` ? int64-like; missing 0 (0.0%).
100. `Target_PRR_Vomiting` ? int64-like; missing 0 (0.0%).
101. `Target_PRR_Weight_decreased` ? int64-like; missing 0 (0.0%).
102. `Target_PRR_Weight_increased` ? int64-like; missing 0 (0.0%).

## Quality and overlap details

- Full-row exact duplicates (extra rows): train 0; test 0; sample submission 0.
- Duplicate unordered raw-SMILES pairs (extra rows): train 500; test 135.
- Within-file reversed pair groups: train 32; test 3.
- Exact shared input feature rows across train/test: 0.
- Unique raw SMILES shared between train/test: 780. Reuse of an individual drug is not itself pair leakage.
- Attention items: 12 exact unordered raw-SMILES drug pairs overlap train and test.; 12 train/test pair overlaps appear in reversed orientation.
- Potentially equivalent molecules represented by different SMILES strings are not detected by exact-string overlap checks.
- Submission target values are placeholders and must not be interpreted as held-out labels.

## Additional audit findings

- The train and test input column sets match, but their input column orders differ at 19 positions. Load and align features by column name, never by positional assumption.
- Repeated unordered training pairs: 489 groups (500 extra rows); within-file reversed orientations: 32 groups. Test: 135 groups (135 extra rows), with 3 reversed groups.
- Repeated unordered training pairs with conflicting severity labels: 29; with conflicting full binary/PRR target vectors: 294.
- Across train/test, 12 exact raw-SMILES unordered pairs overlap, all as reversed orientations. This is a potential held-out leakage concern.
- Sample-submission values are placeholders: severity values `{"Moderate": 3974}`, binary columns all zero: True, PRR columns all zero: True. Do not treat them as labels.

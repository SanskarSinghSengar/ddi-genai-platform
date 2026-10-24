# Final DDI baseline comparison

## Audit and protocol

The archived OOF source, completed GATv2-inspired run, and ExtraTrees run were preserved and reused from `comparison_benchmark_20261024_08`. The archived multimodal source was previously verified against dataset SHA-256, Pair_ID order, target values/masks, code provenance, and the same fold vector; run details are in `model_comparison_audit.md`. All scores in this report were recomputed from their saved OOF probabilities by the common evaluator. The new linear and MLP models were trained in the isolated extension run shown below.

Dataset: `15,284` rows from `C:\Users\Sanskar Sengar\ddi-genai-platform\data\raw\train.csv`. Outer evaluation: ddi-pair-fold-v1, seed 42, exact unordered raw-SMILES pair; same rows for all models. Severity order: `Major, Minor, Moderate`. Binary threshold: 0.5. PRR scoring includes only finite, strictly positive observed ground-truth cells; zeros and missing cells are masked. All models use the same row order and targets.

The data contain 10,568 Moderate, 4,086 Major, and 630 Minor examples (Minor is 4.1% of rows). The 50 binary targets are adverse-event targets, not interaction-existence labels. No non-interaction or contraindication examples are fabricated.

## Pooled out-of-fold metrics

| Model | Severity accuracy | Severity macro-F1 | Binary micro-F1 | Binary macro-F1 | Micro AUROC | Micro AUPRC (AP) | PRR masked RMSE | PRR masked MAE | Valid PRR cells |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Archived multimodal molecular GNN + pharmacology text | 0.8218 | 0.7098 | 0.7239 | 0.7213 | 0.9343 | 0.8158 | 4.4635 | 2.1589 | 164,684 |
| Corrected GATv2-inspired adaptation | 0.5866 | 0.4518 | 0.3399 | 0.3101 | 0.6076 | 0.3198 | 4.7465 | 2.3020 | 164,684 |
| Fingerprint/descriptor ExtraTrees | 0.7578 | 0.6859 | 0.5988 | 0.5968 | 0.8653 | 0.6291 | 4.5413 | 2.1682 | 164,684 |
| Fingerprint linear logistic heads | 0.7826 | 0.6799 | 0.7123 | 0.7103 | 0.9336 | 0.8063 | 4.6136 | 2.1175 | 164,684 |
| Fingerprint MLP | 0.8489 | 0.7554 | 0.7444 | 0.7426 | 0.9444 | 0.8356 | 4.4141 | 2.0757 | 164,684 |

Ranking metrics use continuous probabilities. AUROC requires both classes; average precision requires at least one positive. Pooled metrics flatten the full row-by-label binary matrix for micro scores. Per-label AUROC/AUPRC validity is recorded in the machine-readable metrics.

### Severity per-class scores

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Archived multimodal molecular GNN + pharmacology text | Major | 0.7223 | 0.7335 | 0.7279 | 4,086 |
| Archived multimodal molecular GNN + pharmacology text | Minor | 0.5105 | 0.5397 | 0.5247 | 630 |
| Archived multimodal molecular GNN + pharmacology text | Moderate | 0.8810 | 0.8727 | 0.8768 | 10,568 |
| Corrected GATv2-inspired adaptation | Major | 0.5175 | 0.4121 | 0.4589 | 4,086 |
| Corrected GATv2-inspired adaptation | Minor | 0.1133 | 0.5444 | 0.1875 | 630 |
| Corrected GATv2-inspired adaptation | Moderate | 0.7707 | 0.6565 | 0.7090 | 10,568 |
| Fingerprint/descriptor ExtraTrees | Major | 0.5790 | 0.7868 | 0.6671 | 4,086 |
| Fingerprint/descriptor ExtraTrees | Minor | 0.4982 | 0.6762 | 0.5737 | 630 |
| Fingerprint/descriptor ExtraTrees | Moderate | 0.8947 | 0.7514 | 0.8168 | 10,568 |
| Fingerprint linear logistic heads | Major | 0.6650 | 0.8008 | 0.7266 | 4,086 |
| Fingerprint linear logistic heads | Minor | 0.3442 | 0.7556 | 0.4729 | 630 |
| Fingerprint linear logistic heads | Moderate | 0.9145 | 0.7772 | 0.8402 | 10,568 |
| Fingerprint MLP | Major | 0.7542 | 0.8368 | 0.7934 | 4,086 |
| Fingerprint MLP | Minor | 0.4840 | 0.7222 | 0.5796 | 630 |
| Fingerprint MLP | Moderate | 0.9276 | 0.8612 | 0.8932 | 10,568 |

### Severity confusion matrices

Matrices use true rows and predicted columns in the order `Major, Minor, Moderate`.

| Model | Confusion matrix |
|---|---|
| Archived multimodal molecular GNN + pharmacology text | `[[2997,75,1014],[58,340,232],[1094,251,9223]]` |
| Corrected GATv2-inspired adaptation | `[[1684,576,1826],[49,343,238],[1521,2109,6938]]` |
| Fingerprint/descriptor ExtraTrees | `[[3215,78,793],[62,426,142],[2276,351,7941]]` |
| Fingerprint linear logistic heads | `[[3272,154,660],[46,476,108],[1602,753,8213]]` |
| Fingerprint MLP | `[[3419,86,581],[46,455,129],[1068,399,9101]]` |

### Binary per-label metrics

The table reports each target's support, predicted positives at threshold 0.5, precision, recall, F1, AUROC, and average precision for every model. `n/a` denotes insufficient class support for that ranking statistic.

| Model | Target | Positive support | Predicted positives | Precision | Recall | F1 | AUROC | AUPRC (AP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Abdominal_pain | 3,286 | 2,932 | 0.7718 | 0.6887 | 0.7279 | 0.9370 | 0.8200 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Anaemia | 3,686 | 3,363 | 0.7841 | 0.7154 | 0.7482 | 0.9346 | 0.8339 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Anxiety | 3,360 | 2,981 | 0.7840 | 0.6955 | 0.7371 | 0.9378 | 0.8300 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Arthralgia | 3,373 | 2,975 | 0.7835 | 0.6911 | 0.7344 | 0.9361 | 0.8260 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Asthenia | 3,739 | 3,376 | 0.7864 | 0.7101 | 0.7463 | 0.9358 | 0.8424 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Atrial_fibrillation | 2,846 | 2,395 | 0.7491 | 0.6304 | 0.6846 | 0.9318 | 0.7831 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Back_pain | 3,237 | 2,879 | 0.7749 | 0.6892 | 0.7296 | 0.9354 | 0.8199 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Chest_pain | 3,398 | 3,051 | 0.7716 | 0.6928 | 0.7300 | 0.9359 | 0.8271 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Condition_aggravated | 2,807 | 2,457 | 0.7432 | 0.6505 | 0.6938 | 0.9337 | 0.7812 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Confusional_state | 3,101 | 2,663 | 0.7676 | 0.6591 | 0.7092 | 0.9314 | 0.8020 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Constipation | 2,991 | 2,634 | 0.7601 | 0.6693 | 0.7118 | 0.9363 | 0.8055 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Cough | 3,186 | 2,862 | 0.7711 | 0.6927 | 0.7298 | 0.9379 | 0.8189 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Death | 3,307 | 2,932 | 0.7527 | 0.6674 | 0.7075 | 0.9280 | 0.7978 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Decreased_appetite | 3,129 | 2,694 | 0.7736 | 0.6660 | 0.7158 | 0.9326 | 0.8015 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Dehydration | 3,157 | 2,769 | 0.7739 | 0.6788 | 0.7233 | 0.9368 | 0.8141 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Depression | 3,236 | 2,892 | 0.7725 | 0.6904 | 0.7291 | 0.9368 | 0.8197 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Diarrhoea | 3,990 | 3,604 | 0.7952 | 0.7183 | 0.7548 | 0.9331 | 0.8468 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Dizziness | 3,688 | 3,275 | 0.7902 | 0.7017 | 0.7434 | 0.9341 | 0.8354 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Drug_ineffective | 3,412 | 3,049 | 0.7481 | 0.6685 | 0.7061 | 0.9250 | 0.7975 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Drug_interaction | 3,047 | 2,553 | 0.7301 | 0.6117 | 0.6657 | 0.9196 | 0.7588 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Dyspnoea | 4,047 | 3,722 | 0.7990 | 0.7349 | 0.7656 | 0.9373 | 0.8561 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Fall | 3,477 | 3,113 | 0.7825 | 0.7006 | 0.7393 | 0.9376 | 0.8291 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Fatigue | 3,933 | 3,531 | 0.7958 | 0.7145 | 0.7529 | 0.9330 | 0.8453 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Gait_disturbance | 2,898 | 2,481 | 0.7755 | 0.6639 | 0.7154 | 0.9397 | 0.8096 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_General_physical_health_deterioration | 2,848 | 2,482 | 0.7301 | 0.6362 | 0.6799 | 0.9268 | 0.7666 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Haemoglobin_decreased | 2,781 | 2,389 | 0.7451 | 0.6401 | 0.6886 | 0.9355 | 0.7762 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Headache | 3,645 | 3,352 | 0.7676 | 0.7059 | 0.7355 | 0.9322 | 0.8282 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Hypertension | 3,358 | 2,971 | 0.7708 | 0.6820 | 0.7237 | 0.9349 | 0.8186 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Hypoaesthesia | 2,905 | 2,528 | 0.7591 | 0.6606 | 0.7064 | 0.9361 | 0.7977 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Hypotension | 3,250 | 2,906 | 0.7626 | 0.6818 | 0.7199 | 0.9348 | 0.8150 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Insomnia | 3,108 | 2,713 | 0.7748 | 0.6763 | 0.7222 | 0.9359 | 0.8111 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Loss_of_consciousness | 2,814 | 2,386 | 0.7485 | 0.6347 | 0.6869 | 0.9321 | 0.7798 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Malaise | 3,334 | 2,946 | 0.7634 | 0.6746 | 0.7162 | 0.9327 | 0.8086 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Myocardial_infarction | 2,870 | 2,471 | 0.7511 | 0.6467 | 0.6950 | 0.9324 | 0.7882 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Nausea | 4,192 | 3,826 | 0.8024 | 0.7323 | 0.7658 | 0.9331 | 0.8553 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Oedema_peripheral | 3,432 | 3,063 | 0.7862 | 0.7016 | 0.7415 | 0.9382 | 0.8314 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Pain | 3,753 | 3,377 | 0.7936 | 0.7141 | 0.7518 | 0.9370 | 0.8461 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Pain_in_extremity | 3,300 | 2,859 | 0.7817 | 0.6773 | 0.7258 | 0.9369 | 0.8247 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Pneumonia | 3,731 | 3,391 | 0.7785 | 0.7076 | 0.7414 | 0.9324 | 0.8288 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Pruritus | 2,879 | 2,489 | 0.7581 | 0.6554 | 0.7031 | 0.9334 | 0.7909 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Pyrexia | 3,771 | 3,417 | 0.7852 | 0.7115 | 0.7465 | 0.9321 | 0.8321 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Rash | 3,352 | 2,896 | 0.7662 | 0.6620 | 0.7103 | 0.9287 | 0.8025 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Renal_failure | 3,125 | 2,813 | 0.7561 | 0.6806 | 0.7164 | 0.9345 | 0.8061 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Renal_failure_acute | 3,221 | 2,868 | 0.7591 | 0.6759 | 0.7151 | 0.9330 | 0.8050 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Somnolence | 2,788 | 2,427 | 0.7417 | 0.6456 | 0.6903 | 0.9348 | 0.7855 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Tremor | 2,790 | 2,356 | 0.7653 | 0.6462 | 0.7007 | 0.9350 | 0.7935 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Urinary_tract_infection | 2,973 | 2,540 | 0.7654 | 0.6539 | 0.7052 | 0.9354 | 0.7988 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Vomiting | 3,946 | 3,585 | 0.7947 | 0.7220 | 0.7566 | 0.9329 | 0.8448 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Weight_decreased | 3,408 | 3,079 | 0.7655 | 0.6916 | 0.7267 | 0.9319 | 0.8135 |
| Archived multimodal molecular GNN + pharmacology text | Target_Binary_Weight_increased | 2,779 | 2,374 | 0.7502 | 0.6409 | 0.6912 | 0.9353 | 0.7911 |
| Corrected GATv2-inspired adaptation | Target_Binary_Abdominal_pain | 3,286 | 12,078 | 0.2359 | 0.8670 | 0.3709 | 0.5388 | 0.2659 |
| Corrected GATv2-inspired adaptation | Target_Binary_Anaemia | 3,686 | 1,574 | 0.4428 | 0.1891 | 0.2650 | 0.6335 | 0.3830 |
| Corrected GATv2-inspired adaptation | Target_Binary_Anxiety | 3,360 | 1,454 | 0.4360 | 0.1887 | 0.2634 | 0.6598 | 0.3606 |
| Corrected GATv2-inspired adaptation | Target_Binary_Arthralgia | 3,373 | 2,933 | 0.2731 | 0.2375 | 0.2540 | 0.5596 | 0.3093 |
| Corrected GATv2-inspired adaptation | Target_Binary_Asthenia | 3,739 | 1,026 | 0.5351 | 0.1468 | 0.2304 | 0.6279 | 0.3716 |
| Corrected GATv2-inspired adaptation | Target_Binary_Atrial_fibrillation | 2,846 | 11,111 | 0.2115 | 0.8257 | 0.3367 | 0.6042 | 0.3112 |
| Corrected GATv2-inspired adaptation | Target_Binary_Back_pain | 3,237 | 11,709 | 0.2449 | 0.8860 | 0.3838 | 0.6246 | 0.3291 |
| Corrected GATv2-inspired adaptation | Target_Binary_Chest_pain | 3,398 | 11,079 | 0.2476 | 0.8072 | 0.3789 | 0.5599 | 0.2903 |
| Corrected GATv2-inspired adaptation | Target_Binary_Condition_aggravated | 2,807 | 1,565 | 0.3821 | 0.2130 | 0.2736 | 0.6466 | 0.3233 |
| Corrected GATv2-inspired adaptation | Target_Binary_Confusional_state | 3,101 | 6,611 | 0.2685 | 0.5724 | 0.3655 | 0.6425 | 0.3476 |
| Corrected GATv2-inspired adaptation | Target_Binary_Constipation | 2,991 | 12,695 | 0.2160 | 0.9168 | 0.3496 | 0.5499 | 0.2645 |
| Corrected GATv2-inspired adaptation | Target_Binary_Cough | 3,186 | 12,975 | 0.2294 | 0.9344 | 0.3684 | 0.5169 | 0.2613 |
| Corrected GATv2-inspired adaptation | Target_Binary_Death | 3,307 | 8,250 | 0.2915 | 0.7272 | 0.4162 | 0.6725 | 0.3737 |
| Corrected GATv2-inspired adaptation | Target_Binary_Decreased_appetite | 3,129 | 9,597 | 0.2612 | 0.8012 | 0.3940 | 0.6665 | 0.3636 |
| Corrected GATv2-inspired adaptation | Target_Binary_Dehydration | 3,157 | 12,981 | 0.2321 | 0.9544 | 0.3734 | 0.5920 | 0.3257 |
| Corrected GATv2-inspired adaptation | Target_Binary_Depression | 3,236 | 1,111 | 0.5005 | 0.1718 | 0.2558 | 0.6640 | 0.3660 |
| Corrected GATv2-inspired adaptation | Target_Binary_Diarrhoea | 3,990 | 877 | 0.6169 | 0.1356 | 0.2223 | 0.5703 | 0.3628 |
| Corrected GATv2-inspired adaptation | Target_Binary_Dizziness | 3,688 | 1,337 | 0.5131 | 0.1860 | 0.2730 | 0.6605 | 0.4166 |
| Corrected GATv2-inspired adaptation | Target_Binary_Drug_ineffective | 3,412 | 1,235 | 0.4761 | 0.1723 | 0.2531 | 0.6868 | 0.4014 |
| Corrected GATv2-inspired adaptation | Target_Binary_Drug_interaction | 3,047 | 8,250 | 0.2675 | 0.7243 | 0.3907 | 0.6759 | 0.3693 |
| Corrected GATv2-inspired adaptation | Target_Binary_Dyspnoea | 4,047 | 10,017 | 0.2708 | 0.6704 | 0.3858 | 0.4888 | 0.2499 |
| Corrected GATv2-inspired adaptation | Target_Binary_Fall | 3,477 | 3,475 | 0.3154 | 0.3152 | 0.3153 | 0.6303 | 0.3656 |
| Corrected GATv2-inspired adaptation | Target_Binary_Fatigue | 3,933 | 1,061 | 0.5881 | 0.1587 | 0.2499 | 0.6771 | 0.4329 |
| Corrected GATv2-inspired adaptation | Target_Binary_Gait_disturbance | 2,898 | 13,066 | 0.2109 | 0.9510 | 0.3453 | 0.5712 | 0.2881 |
| Corrected GATv2-inspired adaptation | Target_Binary_General_physical_health_deterioration | 2,848 | 1,572 | 0.3085 | 0.1703 | 0.2195 | 0.5800 | 0.2841 |
| Corrected GATv2-inspired adaptation | Target_Binary_Haemoglobin_decreased | 2,781 | 1,034 | 0.4033 | 0.1499 | 0.2186 | 0.6621 | 0.2969 |
| Corrected GATv2-inspired adaptation | Target_Binary_Headache | 3,645 | 12,903 | 0.2597 | 0.9193 | 0.4050 | 0.5700 | 0.3183 |
| Corrected GATv2-inspired adaptation | Target_Binary_Hypertension | 3,358 | 2,583 | 0.3264 | 0.2510 | 0.2838 | 0.5956 | 0.3379 |
| Corrected GATv2-inspired adaptation | Target_Binary_Hypoaesthesia | 2,905 | 907 | 0.5061 | 0.1580 | 0.2408 | 0.6404 | 0.3208 |
| Corrected GATv2-inspired adaptation | Target_Binary_Hypotension | 3,250 | 736 | 0.5611 | 0.1271 | 0.2072 | 0.6566 | 0.3474 |
| Corrected GATv2-inspired adaptation | Target_Binary_Insomnia | 3,108 | 11,139 | 0.2466 | 0.8838 | 0.3856 | 0.6644 | 0.3595 |
| Corrected GATv2-inspired adaptation | Target_Binary_Loss_of_consciousness | 2,814 | 1,072 | 0.4739 | 0.1805 | 0.2615 | 0.6858 | 0.3318 |
| Corrected GATv2-inspired adaptation | Target_Binary_Malaise | 3,334 | 1,760 | 0.3074 | 0.1623 | 0.2124 | 0.5250 | 0.2893 |
| Corrected GATv2-inspired adaptation | Target_Binary_Myocardial_infarction | 2,870 | 12,306 | 0.2049 | 0.8784 | 0.3322 | 0.5331 | 0.2651 |
| Corrected GATv2-inspired adaptation | Target_Binary_Nausea | 4,192 | 3,182 | 0.2982 | 0.2264 | 0.2574 | 0.5583 | 0.3371 |
| Corrected GATv2-inspired adaptation | Target_Binary_Oedema_peripheral | 3,432 | 3,462 | 0.2683 | 0.2707 | 0.2695 | 0.5678 | 0.3283 |
| Corrected GATv2-inspired adaptation | Target_Binary_Pain | 3,753 | 2,406 | 0.4198 | 0.2691 | 0.3280 | 0.6551 | 0.4104 |
| Corrected GATv2-inspired adaptation | Target_Binary_Pain_in_extremity | 3,300 | 10,995 | 0.2642 | 0.8803 | 0.4064 | 0.6858 | 0.3782 |
| Corrected GATv2-inspired adaptation | Target_Binary_Pneumonia | 3,731 | 1,630 | 0.4497 | 0.1965 | 0.2735 | 0.6297 | 0.3844 |
| Corrected GATv2-inspired adaptation | Target_Binary_Pruritus | 2,879 | 9,851 | 0.2342 | 0.8013 | 0.3625 | 0.6385 | 0.3101 |
| Corrected GATv2-inspired adaptation | Target_Binary_Pyrexia | 3,771 | 828 | 0.6087 | 0.1337 | 0.2192 | 0.6657 | 0.4092 |
| Corrected GATv2-inspired adaptation | Target_Binary_Rash | 3,352 | 5,961 | 0.3018 | 0.5367 | 0.3863 | 0.6517 | 0.3619 |
| Corrected GATv2-inspired adaptation | Target_Binary_Renal_failure | 3,125 | 1,036 | 0.5029 | 0.1667 | 0.2504 | 0.6811 | 0.3681 |
| Corrected GATv2-inspired adaptation | Target_Binary_Renal_failure_acute | 3,221 | 11,807 | 0.2356 | 0.8637 | 0.3702 | 0.6083 | 0.3408 |
| Corrected GATv2-inspired adaptation | Target_Binary_Somnolence | 2,788 | 1,089 | 0.4187 | 0.1636 | 0.2352 | 0.6061 | 0.2913 |
| Corrected GATv2-inspired adaptation | Target_Binary_Tremor | 2,790 | 11,687 | 0.1863 | 0.7803 | 0.3008 | 0.4533 | 0.1606 |
| Corrected GATv2-inspired adaptation | Target_Binary_Urinary_tract_infection | 2,973 | 861 | 0.5528 | 0.1601 | 0.2483 | 0.6958 | 0.3808 |
| Corrected GATv2-inspired adaptation | Target_Binary_Vomiting | 3,946 | 12,635 | 0.2793 | 0.8943 | 0.4257 | 0.5313 | 0.3108 |
| Corrected GATv2-inspired adaptation | Target_Binary_Weight_decreased | 3,408 | 5,734 | 0.3333 | 0.5607 | 0.4181 | 0.6799 | 0.3853 |
| Corrected GATv2-inspired adaptation | Target_Binary_Weight_increased | 2,779 | 3,953 | 0.2332 | 0.3318 | 0.2739 | 0.5943 | 0.2866 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Abdominal_pain | 3,286 | 6,159 | 0.4543 | 0.8515 | 0.5925 | 0.8675 | 0.6350 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Anaemia | 3,686 | 6,154 | 0.4990 | 0.8332 | 0.6242 | 0.8642 | 0.6554 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Anxiety | 3,360 | 5,960 | 0.4745 | 0.8417 | 0.6069 | 0.8740 | 0.6561 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Arthralgia | 3,373 | 5,762 | 0.4844 | 0.8275 | 0.6111 | 0.8677 | 0.6434 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Asthenia | 3,739 | 6,374 | 0.4920 | 0.8387 | 0.6202 | 0.8622 | 0.6592 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Atrial_fibrillation | 2,846 | 5,183 | 0.4407 | 0.8025 | 0.5689 | 0.8646 | 0.5823 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Back_pain | 3,237 | 5,813 | 0.4605 | 0.8270 | 0.5916 | 0.8626 | 0.6207 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Chest_pain | 3,398 | 6,198 | 0.4666 | 0.8511 | 0.6028 | 0.8665 | 0.6421 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Condition_aggravated | 2,807 | 5,556 | 0.4177 | 0.8269 | 0.5551 | 0.8655 | 0.5823 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Confusional_state | 3,101 | 5,635 | 0.4472 | 0.8126 | 0.5769 | 0.8634 | 0.6197 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Constipation | 2,991 | 5,433 | 0.4482 | 0.8141 | 0.5781 | 0.8658 | 0.5975 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Cough | 3,186 | 5,764 | 0.4570 | 0.8267 | 0.5886 | 0.8658 | 0.6296 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Death | 3,307 | 5,848 | 0.4612 | 0.8155 | 0.5892 | 0.8584 | 0.6165 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Decreased_appetite | 3,129 | 5,699 | 0.4541 | 0.8271 | 0.5863 | 0.8619 | 0.6064 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Dehydration | 3,157 | 5,587 | 0.4595 | 0.8131 | 0.5871 | 0.8643 | 0.6199 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Depression | 3,236 | 5,749 | 0.4733 | 0.8409 | 0.6057 | 0.8753 | 0.6562 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Diarrhoea | 3,990 | 6,325 | 0.5290 | 0.8386 | 0.6488 | 0.8678 | 0.6816 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Dizziness | 3,688 | 6,094 | 0.5013 | 0.8284 | 0.6246 | 0.8631 | 0.6585 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Drug_ineffective | 3,412 | 6,041 | 0.4643 | 0.8221 | 0.5935 | 0.8598 | 0.6395 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Drug_interaction | 3,047 | 5,465 | 0.4487 | 0.8047 | 0.5761 | 0.8627 | 0.6013 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Dyspnoea | 4,047 | 6,472 | 0.5280 | 0.8443 | 0.6497 | 0.8671 | 0.6907 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Fall | 3,477 | 6,052 | 0.4813 | 0.8378 | 0.6114 | 0.8686 | 0.6528 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Fatigue | 3,933 | 6,275 | 0.5187 | 0.8276 | 0.6377 | 0.8617 | 0.6737 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Gait_disturbance | 2,898 | 5,317 | 0.4397 | 0.8068 | 0.5692 | 0.8672 | 0.6114 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_General_physical_health_deterioration | 2,848 | 5,130 | 0.4370 | 0.7872 | 0.5620 | 0.8602 | 0.5757 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Haemoglobin_decreased | 2,781 | 5,251 | 0.4304 | 0.8127 | 0.5627 | 0.8660 | 0.5693 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Headache | 3,645 | 6,330 | 0.4853 | 0.8428 | 0.6159 | 0.8612 | 0.6509 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Hypertension | 3,358 | 6,021 | 0.4669 | 0.8371 | 0.5994 | 0.8650 | 0.6342 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Hypoaesthesia | 2,905 | 5,460 | 0.4372 | 0.8217 | 0.5707 | 0.8668 | 0.5989 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Hypotension | 3,250 | 5,679 | 0.4724 | 0.8255 | 0.6010 | 0.8653 | 0.6268 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Insomnia | 3,108 | 5,639 | 0.4524 | 0.8208 | 0.5833 | 0.8658 | 0.6196 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Loss_of_consciousness | 2,814 | 5,410 | 0.4298 | 0.8262 | 0.5654 | 0.8678 | 0.5947 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Malaise | 3,334 | 5,801 | 0.4722 | 0.8215 | 0.5997 | 0.8614 | 0.6231 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Myocardial_infarction | 2,870 | 5,468 | 0.4305 | 0.8202 | 0.5646 | 0.8668 | 0.5916 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Nausea | 4,192 | 6,632 | 0.5338 | 0.8445 | 0.6541 | 0.8621 | 0.6887 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Oedema_peripheral | 3,432 | 5,977 | 0.4787 | 0.8336 | 0.6081 | 0.8679 | 0.6473 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Pain | 3,753 | 6,233 | 0.5028 | 0.8351 | 0.6277 | 0.8682 | 0.6717 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Pain_in_extremity | 3,300 | 6,069 | 0.4582 | 0.8427 | 0.5937 | 0.8652 | 0.6369 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Pneumonia | 3,731 | 6,322 | 0.4975 | 0.8429 | 0.6257 | 0.8652 | 0.6624 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Pruritus | 2,879 | 5,490 | 0.4304 | 0.8208 | 0.5647 | 0.8618 | 0.5801 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Pyrexia | 3,771 | 6,098 | 0.5110 | 0.8263 | 0.6315 | 0.8638 | 0.6559 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Rash | 3,352 | 5,905 | 0.4676 | 0.8237 | 0.5965 | 0.8574 | 0.6169 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Renal_failure | 3,125 | 5,950 | 0.4471 | 0.8512 | 0.5862 | 0.8716 | 0.6190 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Renal_failure_acute | 3,221 | 5,452 | 0.4873 | 0.8249 | 0.6127 | 0.8704 | 0.6384 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Somnolence | 2,788 | 5,147 | 0.4373 | 0.8074 | 0.5674 | 0.8686 | 0.6054 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Tremor | 2,790 | 5,364 | 0.4267 | 0.8204 | 0.5614 | 0.8652 | 0.5945 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Urinary_tract_infection | 2,973 | 5,459 | 0.4435 | 0.8143 | 0.5742 | 0.8641 | 0.6066 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Vomiting | 3,946 | 6,301 | 0.5207 | 0.8315 | 0.6404 | 0.8633 | 0.6711 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Weight_decreased | 3,408 | 5,860 | 0.4807 | 0.8266 | 0.6079 | 0.8663 | 0.6412 |
| Fingerprint/descriptor ExtraTrees | Target_Binary_Weight_increased | 2,779 | 5,255 | 0.4341 | 0.8208 | 0.5678 | 0.8710 | 0.6106 |
| Fingerprint linear logistic heads | Target_Binary_Abdominal_pain | 3,286 | 4,759 | 0.6050 | 0.8761 | 0.7157 | 0.9349 | 0.8090 |
| Fingerprint linear logistic heads | Target_Binary_Anaemia | 3,686 | 5,071 | 0.6395 | 0.8798 | 0.7407 | 0.9366 | 0.8302 |
| Fingerprint linear logistic heads | Target_Binary_Anxiety | 3,360 | 4,787 | 0.6215 | 0.8854 | 0.7303 | 0.9409 | 0.8287 |
| Fingerprint linear logistic heads | Target_Binary_Arthralgia | 3,373 | 4,821 | 0.6140 | 0.8776 | 0.7225 | 0.9362 | 0.8185 |
| Fingerprint linear logistic heads | Target_Binary_Asthenia | 3,739 | 5,088 | 0.6439 | 0.8762 | 0.7423 | 0.9344 | 0.8273 |
| Fingerprint linear logistic heads | Target_Binary_Atrial_fibrillation | 2,846 | 4,390 | 0.5656 | 0.8725 | 0.6863 | 0.9337 | 0.7765 |
| Fingerprint linear logistic heads | Target_Binary_Back_pain | 3,237 | 4,719 | 0.6014 | 0.8767 | 0.7134 | 0.9345 | 0.8091 |
| Fingerprint linear logistic heads | Target_Binary_Chest_pain | 3,398 | 4,816 | 0.6165 | 0.8737 | 0.7229 | 0.9349 | 0.8131 |
| Fingerprint linear logistic heads | Target_Binary_Condition_aggravated | 2,807 | 4,414 | 0.5480 | 0.8618 | 0.6700 | 0.9292 | 0.7658 |
| Fingerprint linear logistic heads | Target_Binary_Confusional_state | 3,101 | 4,616 | 0.5854 | 0.8713 | 0.7003 | 0.9326 | 0.7959 |
| Fingerprint linear logistic heads | Target_Binary_Constipation | 2,991 | 4,484 | 0.5818 | 0.8723 | 0.6981 | 0.9349 | 0.7912 |
| Fingerprint linear logistic heads | Target_Binary_Cough | 3,186 | 4,665 | 0.5994 | 0.8776 | 0.7123 | 0.9340 | 0.8000 |
| Fingerprint linear logistic heads | Target_Binary_Death | 3,307 | 4,931 | 0.5863 | 0.8742 | 0.7019 | 0.9284 | 0.7912 |
| Fingerprint linear logistic heads | Target_Binary_Decreased_appetite | 3,129 | 4,688 | 0.5845 | 0.8757 | 0.7010 | 0.9322 | 0.7921 |
| Fingerprint linear logistic heads | Target_Binary_Dehydration | 3,157 | 4,702 | 0.5891 | 0.8774 | 0.7049 | 0.9370 | 0.8081 |
| Fingerprint linear logistic heads | Target_Binary_Depression | 3,236 | 4,605 | 0.6137 | 0.8733 | 0.7208 | 0.9391 | 0.8210 |
| Fingerprint linear logistic heads | Target_Binary_Diarrhoea | 3,990 | 5,398 | 0.6538 | 0.8845 | 0.7518 | 0.9356 | 0.8410 |
| Fingerprint linear logistic heads | Target_Binary_Dizziness | 3,688 | 5,078 | 0.6335 | 0.8723 | 0.7340 | 0.9325 | 0.8259 |
| Fingerprint linear logistic heads | Target_Binary_Drug_ineffective | 3,412 | 4,972 | 0.5949 | 0.8669 | 0.7056 | 0.9267 | 0.7963 |
| Fingerprint linear logistic heads | Target_Binary_Drug_interaction | 3,047 | 4,780 | 0.5525 | 0.8668 | 0.6748 | 0.9243 | 0.7644 |
| Fingerprint linear logistic heads | Target_Binary_Dyspnoea | 4,047 | 5,252 | 0.6767 | 0.8782 | 0.7644 | 0.9390 | 0.8521 |
| Fingerprint linear logistic heads | Target_Binary_Fall | 3,477 | 4,867 | 0.6291 | 0.8806 | 0.7339 | 0.9374 | 0.8245 |
| Fingerprint linear logistic heads | Target_Binary_Fatigue | 3,933 | 5,191 | 0.6602 | 0.8713 | 0.7512 | 0.9351 | 0.8423 |
| Fingerprint linear logistic heads | Target_Binary_Gait_disturbance | 2,898 | 4,576 | 0.5621 | 0.8875 | 0.6883 | 0.9354 | 0.7959 |
| Fingerprint linear logistic heads | Target_Binary_General_physical_health_deterioration | 2,848 | 4,500 | 0.5451 | 0.8613 | 0.6677 | 0.9276 | 0.7647 |
| Fingerprint linear logistic heads | Target_Binary_Haemoglobin_decreased | 2,781 | 4,380 | 0.5516 | 0.8688 | 0.6748 | 0.9315 | 0.7662 |
| Fingerprint linear logistic heads | Target_Binary_Headache | 3,645 | 5,064 | 0.6295 | 0.8746 | 0.7321 | 0.9333 | 0.8235 |
| Fingerprint linear logistic heads | Target_Binary_Hypertension | 3,358 | 5,082 | 0.5884 | 0.8904 | 0.7085 | 0.9335 | 0.8073 |
| Fingerprint linear logistic heads | Target_Binary_Hypoaesthesia | 2,905 | 4,435 | 0.5702 | 0.8706 | 0.6891 | 0.9349 | 0.7873 |
| Fingerprint linear logistic heads | Target_Binary_Hypotension | 3,250 | 4,686 | 0.6018 | 0.8677 | 0.7107 | 0.9327 | 0.7976 |
| Fingerprint linear logistic heads | Target_Binary_Insomnia | 3,108 | 4,568 | 0.5944 | 0.8736 | 0.7074 | 0.9345 | 0.8039 |
| Fingerprint linear logistic heads | Target_Binary_Loss_of_consciousness | 2,814 | 4,521 | 0.5421 | 0.8710 | 0.6683 | 0.9304 | 0.7780 |
| Fingerprint linear logistic heads | Target_Binary_Malaise | 3,334 | 4,813 | 0.5951 | 0.8590 | 0.7031 | 0.9304 | 0.8017 |
| Fingerprint linear logistic heads | Target_Binary_Myocardial_infarction | 2,870 | 4,489 | 0.5547 | 0.8676 | 0.6767 | 0.9303 | 0.7713 |
| Fingerprint linear logistic heads | Target_Binary_Nausea | 4,192 | 5,461 | 0.6755 | 0.8800 | 0.7643 | 0.9347 | 0.8511 |
| Fingerprint linear logistic heads | Target_Binary_Oedema_peripheral | 3,432 | 4,839 | 0.6191 | 0.8730 | 0.7245 | 0.9359 | 0.8196 |
| Fingerprint linear logistic heads | Target_Binary_Pain | 3,753 | 5,059 | 0.6503 | 0.8766 | 0.7467 | 0.9378 | 0.8415 |
| Fingerprint linear logistic heads | Target_Binary_Pain_in_extremity | 3,300 | 4,558 | 0.6259 | 0.8645 | 0.7261 | 0.9356 | 0.8155 |
| Fingerprint linear logistic heads | Target_Binary_Pneumonia | 3,731 | 5,100 | 0.6398 | 0.8746 | 0.7390 | 0.9349 | 0.8271 |
| Fingerprint linear logistic heads | Target_Binary_Pruritus | 2,879 | 4,799 | 0.5343 | 0.8906 | 0.6679 | 0.9313 | 0.7746 |
| Fingerprint linear logistic heads | Target_Binary_Pyrexia | 3,771 | 5,139 | 0.6429 | 0.8762 | 0.7416 | 0.9349 | 0.8298 |
| Fingerprint linear logistic heads | Target_Binary_Rash | 3,352 | 5,012 | 0.5832 | 0.8720 | 0.6989 | 0.9288 | 0.7952 |
| Fingerprint linear logistic heads | Target_Binary_Renal_failure | 3,125 | 4,720 | 0.5797 | 0.8755 | 0.6975 | 0.9345 | 0.7914 |
| Fingerprint linear logistic heads | Target_Binary_Renal_failure_acute | 3,221 | 4,691 | 0.5986 | 0.8718 | 0.7098 | 0.9337 | 0.7945 |
| Fingerprint linear logistic heads | Target_Binary_Somnolence | 2,788 | 4,452 | 0.5445 | 0.8694 | 0.6696 | 0.9300 | 0.7766 |
| Fingerprint linear logistic heads | Target_Binary_Tremor | 2,790 | 4,546 | 0.5429 | 0.8846 | 0.6728 | 0.9328 | 0.7841 |
| Fingerprint linear logistic heads | Target_Binary_Urinary_tract_infection | 2,973 | 4,371 | 0.5822 | 0.8560 | 0.6931 | 0.9332 | 0.7873 |
| Fingerprint linear logistic heads | Target_Binary_Vomiting | 3,946 | 5,259 | 0.6556 | 0.8738 | 0.7492 | 0.9335 | 0.8373 |
| Fingerprint linear logistic heads | Target_Binary_Weight_decreased | 3,408 | 4,965 | 0.6044 | 0.8806 | 0.7168 | 0.9330 | 0.8107 |
| Fingerprint linear logistic heads | Target_Binary_Weight_increased | 2,779 | 4,422 | 0.5457 | 0.8683 | 0.6702 | 0.9325 | 0.7791 |
| Fingerprint MLP | Target_Binary_Abdominal_pain | 3,286 | 4,305 | 0.6690 | 0.8764 | 0.7588 | 0.9492 | 0.8466 |
| Fingerprint MLP | Target_Binary_Anaemia | 3,686 | 4,610 | 0.6931 | 0.8668 | 0.7703 | 0.9449 | 0.8569 |
| Fingerprint MLP | Target_Binary_Anxiety | 3,360 | 4,395 | 0.6744 | 0.8821 | 0.7644 | 0.9500 | 0.8576 |
| Fingerprint MLP | Target_Binary_Arthralgia | 3,373 | 4,448 | 0.6643 | 0.8761 | 0.7557 | 0.9467 | 0.8475 |
| Fingerprint MLP | Target_Binary_Asthenia | 3,739 | 4,700 | 0.6902 | 0.8676 | 0.7688 | 0.9448 | 0.8576 |
| Fingerprint MLP | Target_Binary_Atrial_fibrillation | 2,846 | 4,076 | 0.6018 | 0.8619 | 0.7088 | 0.9425 | 0.7972 |
| Fingerprint MLP | Target_Binary_Back_pain | 3,237 | 4,357 | 0.6488 | 0.8733 | 0.7445 | 0.9463 | 0.8398 |
| Fingerprint MLP | Target_Binary_Chest_pain | 3,398 | 4,415 | 0.6680 | 0.8679 | 0.7549 | 0.9467 | 0.8489 |
| Fingerprint MLP | Target_Binary_Condition_aggravated | 2,807 | 4,169 | 0.5884 | 0.8739 | 0.7033 | 0.9436 | 0.7973 |
| Fingerprint MLP | Target_Binary_Confusional_state | 3,101 | 4,252 | 0.6371 | 0.8736 | 0.7368 | 0.9444 | 0.8245 |
| Fingerprint MLP | Target_Binary_Constipation | 2,991 | 4,177 | 0.6256 | 0.8736 | 0.7291 | 0.9471 | 0.8268 |
| Fingerprint MLP | Target_Binary_Cough | 3,186 | 4,281 | 0.6494 | 0.8726 | 0.7446 | 0.9467 | 0.8355 |
| Fingerprint MLP | Target_Binary_Death | 3,307 | 4,493 | 0.6361 | 0.8642 | 0.7328 | 0.9382 | 0.8139 |
| Fingerprint MLP | Target_Binary_Decreased_appetite | 3,129 | 4,355 | 0.6232 | 0.8674 | 0.7253 | 0.9423 | 0.8198 |
| Fingerprint MLP | Target_Binary_Dehydration | 3,157 | 4,261 | 0.6437 | 0.8689 | 0.7396 | 0.9457 | 0.8277 |
| Fingerprint MLP | Target_Binary_Depression | 3,236 | 4,320 | 0.6576 | 0.8779 | 0.7520 | 0.9483 | 0.8497 |
| Fingerprint MLP | Target_Binary_Diarrhoea | 3,990 | 4,784 | 0.7168 | 0.8594 | 0.7816 | 0.9450 | 0.8671 |
| Fingerprint MLP | Target_Binary_Dizziness | 3,688 | 4,648 | 0.6859 | 0.8644 | 0.7649 | 0.9435 | 0.8543 |
| Fingerprint MLP | Target_Binary_Drug_ineffective | 3,412 | 4,513 | 0.6483 | 0.8576 | 0.7384 | 0.9383 | 0.8263 |
| Fingerprint MLP | Target_Binary_Drug_interaction | 3,047 | 4,382 | 0.5917 | 0.8510 | 0.6981 | 0.9311 | 0.7806 |
| Fingerprint MLP | Target_Binary_Dyspnoea | 4,047 | 4,822 | 0.7290 | 0.8685 | 0.7926 | 0.9481 | 0.8768 |
| Fingerprint MLP | Target_Binary_Fall | 3,477 | 4,481 | 0.6775 | 0.8732 | 0.7630 | 0.9486 | 0.8550 |
| Fingerprint MLP | Target_Binary_Fatigue | 3,933 | 4,776 | 0.7121 | 0.8647 | 0.7810 | 0.9440 | 0.8638 |
| Fingerprint MLP | Target_Binary_Gait_disturbance | 2,898 | 4,077 | 0.6183 | 0.8699 | 0.7229 | 0.9472 | 0.8240 |
| Fingerprint MLP | Target_Binary_General_physical_health_deterioration | 2,848 | 4,230 | 0.5827 | 0.8655 | 0.6965 | 0.9361 | 0.7776 |
| Fingerprint MLP | Target_Binary_Haemoglobin_decreased | 2,781 | 4,168 | 0.5883 | 0.8817 | 0.7057 | 0.9419 | 0.7909 |
| Fingerprint MLP | Target_Binary_Headache | 3,645 | 4,597 | 0.6863 | 0.8656 | 0.7656 | 0.9445 | 0.8549 |
| Fingerprint MLP | Target_Binary_Hypertension | 3,358 | 4,461 | 0.6584 | 0.8746 | 0.7512 | 0.9461 | 0.8419 |
| Fingerprint MLP | Target_Binary_Hypoaesthesia | 2,905 | 4,206 | 0.6072 | 0.8792 | 0.7183 | 0.9450 | 0.8150 |
| Fingerprint MLP | Target_Binary_Hypotension | 3,250 | 4,295 | 0.6568 | 0.8680 | 0.7478 | 0.9452 | 0.8312 |
| Fingerprint MLP | Target_Binary_Insomnia | 3,108 | 4,283 | 0.6327 | 0.8719 | 0.7333 | 0.9461 | 0.8339 |
| Fingerprint MLP | Target_Binary_Loss_of_consciousness | 2,814 | 4,149 | 0.5905 | 0.8706 | 0.7037 | 0.9426 | 0.8004 |
| Fingerprint MLP | Target_Binary_Malaise | 3,334 | 4,434 | 0.6493 | 0.8635 | 0.7412 | 0.9419 | 0.8267 |
| Fingerprint MLP | Target_Binary_Myocardial_infarction | 2,870 | 4,205 | 0.5964 | 0.8739 | 0.7090 | 0.9435 | 0.8043 |
| Fingerprint MLP | Target_Binary_Nausea | 4,192 | 4,920 | 0.7319 | 0.8590 | 0.7904 | 0.9445 | 0.8766 |
| Fingerprint MLP | Target_Binary_Oedema_peripheral | 3,432 | 4,441 | 0.6719 | 0.8695 | 0.7580 | 0.9463 | 0.8442 |
| Fingerprint MLP | Target_Binary_Pain | 3,753 | 4,675 | 0.6990 | 0.8708 | 0.7755 | 0.9469 | 0.8682 |
| Fingerprint MLP | Target_Binary_Pain_in_extremity | 3,300 | 4,398 | 0.6571 | 0.8758 | 0.7508 | 0.9465 | 0.8427 |
| Fingerprint MLP | Target_Binary_Pneumonia | 3,731 | 4,666 | 0.6916 | 0.8649 | 0.7686 | 0.9439 | 0.8505 |
| Fingerprint MLP | Target_Binary_Pruritus | 2,879 | 4,257 | 0.5978 | 0.8840 | 0.7133 | 0.9432 | 0.8062 |
| Fingerprint MLP | Target_Binary_Pyrexia | 3,771 | 4,681 | 0.6949 | 0.8626 | 0.7698 | 0.9437 | 0.8546 |
| Fingerprint MLP | Target_Binary_Rash | 3,352 | 4,516 | 0.6442 | 0.8678 | 0.7395 | 0.9406 | 0.8239 |
| Fingerprint MLP | Target_Binary_Renal_failure | 3,125 | 4,258 | 0.6397 | 0.8717 | 0.7379 | 0.9456 | 0.8241 |
| Fingerprint MLP | Target_Binary_Renal_failure_acute | 3,221 | 4,362 | 0.6449 | 0.8733 | 0.7419 | 0.9438 | 0.8233 |
| Fingerprint MLP | Target_Binary_Somnolence | 2,788 | 4,153 | 0.5875 | 0.8752 | 0.7031 | 0.9430 | 0.8016 |
| Fingerprint MLP | Target_Binary_Tremor | 2,790 | 4,110 | 0.5966 | 0.8789 | 0.7107 | 0.9454 | 0.8141 |
| Fingerprint MLP | Target_Binary_Urinary_tract_infection | 2,973 | 4,145 | 0.6263 | 0.8732 | 0.7294 | 0.9463 | 0.8202 |
| Fingerprint MLP | Target_Binary_Vomiting | 3,946 | 4,807 | 0.7079 | 0.8624 | 0.7776 | 0.9442 | 0.8662 |
| Fingerprint MLP | Target_Binary_Weight_decreased | 3,408 | 4,478 | 0.6581 | 0.8647 | 0.7474 | 0.9441 | 0.8406 |
| Fingerprint MLP | Target_Binary_Weight_increased | 2,779 | 4,140 | 0.5935 | 0.8841 | 0.7102 | 0.9444 | 0.8027 |

### Fold-level OOF results

| Model | Fold | Rows | Severity accuracy | Severity macro-F1 | Binary micro-F1 | Binary macro-F1 | Micro AUROC | Micro AUPRC | PRR RMSE | Valid PRR cells |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Archived multimodal molecular GNN + pharmacology text | 0 | 3,062 | 0.8083 | 0.6978 | 0.7188 | 0.7166 | 0.9281 | 0.8043 | 4.6475 | 33,722 |
| Archived multimodal molecular GNN + pharmacology text | 1 | 2,994 | 0.8086 | 0.6945 | 0.7073 | 0.7046 | 0.9327 | 0.7927 | 4.4213 | 30,650 |
| Archived multimodal molecular GNN + pharmacology text | 2 | 3,061 | 0.8259 | 0.7168 | 0.7400 | 0.7374 | 0.9389 | 0.8350 | 4.3532 | 33,449 |
| Archived multimodal molecular GNN + pharmacology text | 3 | 3,109 | 0.8347 | 0.7131 | 0.7033 | 0.7001 | 0.9323 | 0.8045 | 4.5005 | 33,860 |
| Archived multimodal molecular GNN + pharmacology text | 4 | 3,058 | 0.8309 | 0.7257 | 0.7480 | 0.7455 | 0.9430 | 0.8459 | 4.3823 | 33,003 |
| Corrected GATv2-inspired adaptation | 0 | 3,062 | 0.7518 | 0.6571 | 0.6268 | 0.6227 | 0.8751 | 0.6055 | 4.8383 | 33,722 |
| Corrected GATv2-inspired adaptation | 1 | 2,994 | 0.5888 | 0.3924 | 0.2744 | 0.1889 | 0.5110 | 0.1994 | 4.7179 | 30,650 |
| Corrected GATv2-inspired adaptation | 2 | 3,061 | 0.5943 | 0.4660 | 0.2873 | 0.2111 | 0.5121 | 0.2143 | 4.6397 | 33,449 |
| Corrected GATv2-inspired adaptation | 3 | 3,109 | 0.4339 | 0.2971 | 0.2895 | 0.1929 | 0.5004 | 0.2103 | 4.8305 | 33,860 |
| Corrected GATv2-inspired adaptation | 4 | 3,058 | 0.5664 | 0.4297 | 0.2870 | 0.2066 | 0.5068 | 0.2097 | 4.6983 | 33,003 |
| Fingerprint/descriptor ExtraTrees | 0 | 3,062 | 0.7502 | 0.6916 | 0.5964 | 0.5943 | 0.8664 | 0.6358 | 4.7148 | 33,722 |
| Fingerprint/descriptor ExtraTrees | 1 | 2,994 | 0.7695 | 0.6920 | 0.5912 | 0.5892 | 0.8674 | 0.6204 | 4.5221 | 30,650 |
| Fingerprint/descriptor ExtraTrees | 2 | 3,061 | 0.7628 | 0.6905 | 0.6042 | 0.6022 | 0.8672 | 0.6305 | 4.4190 | 33,449 |
| Fingerprint/descriptor ExtraTrees | 3 | 3,109 | 0.7408 | 0.6579 | 0.5924 | 0.5904 | 0.8535 | 0.6021 | 4.6017 | 33,860 |
| Fingerprint/descriptor ExtraTrees | 4 | 3,058 | 0.7662 | 0.6935 | 0.6098 | 0.6080 | 0.8729 | 0.6619 | 4.4370 | 33,003 |
| Fingerprint linear logistic heads | 0 | 3,062 | 0.7946 | 0.7020 | 0.7070 | 0.7051 | 0.9332 | 0.8063 | 4.6148 | 33,722 |
| Fingerprint linear logistic heads | 1 | 2,994 | 0.7969 | 0.6780 | 0.7111 | 0.7091 | 0.9365 | 0.8034 | 4.3929 | 30,650 |
| Fingerprint linear logistic heads | 2 | 3,061 | 0.7599 | 0.6614 | 0.7037 | 0.7017 | 0.9360 | 0.8172 | 4.3243 | 33,449 |
| Fingerprint linear logistic heads | 3 | 3,109 | 0.7845 | 0.6816 | 0.7077 | 0.7058 | 0.9274 | 0.7954 | 5.2834 | 33,860 |
| Fingerprint linear logistic heads | 4 | 3,058 | 0.7773 | 0.6761 | 0.7334 | 0.7316 | 0.9371 | 0.8157 | 4.3521 | 33,003 |
| Fingerprint MLP | 0 | 3,062 | 0.8227 | 0.7425 | 0.7414 | 0.7395 | 0.9461 | 0.8421 | 4.5801 | 33,722 |
| Fingerprint MLP | 1 | 2,994 | 0.8617 | 0.7548 | 0.7468 | 0.7449 | 0.9486 | 0.8402 | 4.3296 | 30,650 |
| Fingerprint MLP | 2 | 3,061 | 0.8216 | 0.7354 | 0.7405 | 0.7388 | 0.9432 | 0.8320 | 4.3375 | 33,449 |
| Fingerprint MLP | 3 | 3,109 | 0.8627 | 0.7594 | 0.7370 | 0.7351 | 0.9392 | 0.8222 | 4.4935 | 33,860 |
| Fingerprint MLP | 4 | 3,058 | 0.8761 | 0.7882 | 0.7573 | 0.7554 | 0.9469 | 0.8458 | 4.3125 | 33,003 |

### PRR per-target masked errors

Each row uses that target's finite, positive observations only. The valid count is independent of the model because all models share the target mask.

| Model | PRR target | Valid positive cells | Masked RMSE | Masked MAE |
|---|---|---:|---:|---:|
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Abdominal_pain | 3,286 | 4.6592 | 2.2875 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Anaemia | 3,686 | 5.8953 | 3.4952 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Anxiety | 3,360 | 4.2608 | 2.2553 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Arthralgia | 3,373 | 2.9793 | 1.6055 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Asthenia | 3,739 | 5.2372 | 2.4326 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Atrial_fibrillation | 2,846 | 9.2715 | 4.5774 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Back_pain | 3,237 | 5.2009 | 2.6602 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Chest_pain | 3,398 | 3.5651 | 2.0084 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Condition_aggravated | 2,807 | 3.8606 | 2.0812 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Confusional_state | 3,101 | 4.2525 | 2.1942 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Constipation | 2,991 | 6.2674 | 3.3658 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Cough | 3,186 | 4.6864 | 2.5663 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Death | 3,307 | 1.1719 | 0.6995 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Decreased_appetite | 3,129 | 5.0983 | 2.7703 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Dehydration | 3,157 | 6.5717 | 3.5172 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Depression | 3,236 | 3.7632 | 1.9265 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Diarrhoea | 3,990 | 2.9063 | 1.6633 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Dizziness | 3,688 | 2.5563 | 1.5497 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Drug_ineffective | 3,412 | 1.1008 | 0.6674 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Drug_interaction | 3,047 | 7.6640 | 3.8858 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Dyspnoea | 4,047 | 1.7029 | 1.0913 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Fall | 3,477 | 3.7809 | 1.9240 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Fatigue | 3,933 | 1.9528 | 1.2090 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Gait_disturbance | 2,898 | 3.2809 | 1.8131 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_General_physical_health_deterioration | 2,848 | 4.3126 | 2.5207 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Haemoglobin_decreased | 2,781 | 5.4518 | 2.8677 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Headache | 3,645 | 2.1927 | 1.1907 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Hypertension | 3,358 | 5.6176 | 3.1697 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Hypoaesthesia | 2,905 | 4.0920 | 2.2132 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Hypotension | 3,250 | 4.5650 | 2.4246 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Insomnia | 3,108 | 3.0786 | 1.5695 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Loss_of_consciousness | 2,814 | 3.7089 | 1.9024 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Malaise | 3,334 | 2.7406 | 1.2925 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Myocardial_infarction | 2,870 | 3.7805 | 1.9469 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Nausea | 4,192 | 1.7465 | 1.0432 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Oedema_peripheral | 3,432 | 3.9799 | 2.3749 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Pain | 3,753 | 2.5834 | 1.4506 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Pain_in_extremity | 3,300 | 3.0662 | 1.6351 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Pneumonia | 3,731 | 4.1384 | 2.3165 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Pruritus | 2,879 | 2.8037 | 1.3831 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Pyrexia | 3,771 | 4.3353 | 2.1770 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Rash | 3,352 | 1.7611 | 1.0492 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Renal_failure | 3,125 | 7.8733 | 3.1942 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Renal_failure_acute | 3,221 | 8.0955 | 3.9940 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Somnolence | 2,788 | 4.1144 | 2.2325 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Tremor | 2,790 | 4.3590 | 2.3619 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Urinary_tract_infection | 2,973 | 5.9342 | 3.1684 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Vomiting | 3,946 | 3.6888 | 1.7325 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Weight_decreased | 3,408 | 4.5116 | 2.0584 |
| Archived multimodal molecular GNN + pharmacology text | Target_PRR_Weight_increased | 2,779 | 5.2709 | 2.3650 |
| Corrected GATv2-inspired adaptation | Target_PRR_Abdominal_pain | 3,286 | 4.8016 | 2.4196 |
| Corrected GATv2-inspired adaptation | Target_PRR_Anaemia | 3,686 | 6.4060 | 3.8482 |
| Corrected GATv2-inspired adaptation | Target_PRR_Anxiety | 3,360 | 4.6460 | 2.5714 |
| Corrected GATv2-inspired adaptation | Target_PRR_Arthralgia | 3,373 | 3.1631 | 1.7010 |
| Corrected GATv2-inspired adaptation | Target_PRR_Asthenia | 3,739 | 5.5806 | 2.5640 |
| Corrected GATv2-inspired adaptation | Target_PRR_Atrial_fibrillation | 2,846 | 9.7039 | 4.8611 |
| Corrected GATv2-inspired adaptation | Target_PRR_Back_pain | 3,237 | 5.6465 | 2.9002 |
| Corrected GATv2-inspired adaptation | Target_PRR_Chest_pain | 3,398 | 3.8198 | 2.1633 |
| Corrected GATv2-inspired adaptation | Target_PRR_Condition_aggravated | 2,807 | 4.0605 | 2.1207 |
| Corrected GATv2-inspired adaptation | Target_PRR_Confusional_state | 3,101 | 4.3857 | 2.2506 |
| Corrected GATv2-inspired adaptation | Target_PRR_Constipation | 2,991 | 6.8690 | 3.6143 |
| Corrected GATv2-inspired adaptation | Target_PRR_Cough | 3,186 | 5.0223 | 2.7194 |
| Corrected GATv2-inspired adaptation | Target_PRR_Death | 3,307 | 1.2516 | 0.7249 |
| Corrected GATv2-inspired adaptation | Target_PRR_Decreased_appetite | 3,129 | 5.4161 | 2.9483 |
| Corrected GATv2-inspired adaptation | Target_PRR_Dehydration | 3,157 | 7.0064 | 3.7035 |
| Corrected GATv2-inspired adaptation | Target_PRR_Depression | 3,236 | 4.1056 | 2.1918 |
| Corrected GATv2-inspired adaptation | Target_PRR_Diarrhoea | 3,990 | 3.0365 | 1.7825 |
| Corrected GATv2-inspired adaptation | Target_PRR_Dizziness | 3,688 | 2.7802 | 1.7377 |
| Corrected GATv2-inspired adaptation | Target_PRR_Drug_ineffective | 3,412 | 1.1783 | 0.6813 |
| Corrected GATv2-inspired adaptation | Target_PRR_Drug_interaction | 3,047 | 8.4086 | 4.1115 |
| Corrected GATv2-inspired adaptation | Target_PRR_Dyspnoea | 4,047 | 1.7882 | 1.1516 |
| Corrected GATv2-inspired adaptation | Target_PRR_Fall | 3,477 | 4.0190 | 2.0384 |
| Corrected GATv2-inspired adaptation | Target_PRR_Fatigue | 3,933 | 2.0600 | 1.2986 |
| Corrected GATv2-inspired adaptation | Target_PRR_Gait_disturbance | 2,898 | 3.5187 | 1.9145 |
| Corrected GATv2-inspired adaptation | Target_PRR_General_physical_health_deterioration | 2,848 | 4.5728 | 2.6738 |
| Corrected GATv2-inspired adaptation | Target_PRR_Haemoglobin_decreased | 2,781 | 5.8287 | 3.0966 |
| Corrected GATv2-inspired adaptation | Target_PRR_Headache | 3,645 | 2.3103 | 1.3018 |
| Corrected GATv2-inspired adaptation | Target_PRR_Hypertension | 3,358 | 6.0909 | 3.3459 |
| Corrected GATv2-inspired adaptation | Target_PRR_Hypoaesthesia | 2,905 | 4.5075 | 2.4457 |
| Corrected GATv2-inspired adaptation | Target_PRR_Hypotension | 3,250 | 4.8028 | 2.5179 |
| Corrected GATv2-inspired adaptation | Target_PRR_Insomnia | 3,108 | 3.2452 | 1.7349 |
| Corrected GATv2-inspired adaptation | Target_PRR_Loss_of_consciousness | 2,814 | 3.8794 | 1.9992 |
| Corrected GATv2-inspired adaptation | Target_PRR_Malaise | 3,334 | 2.9093 | 1.3184 |
| Corrected GATv2-inspired adaptation | Target_PRR_Myocardial_infarction | 2,870 | 4.1127 | 2.0581 |
| Corrected GATv2-inspired adaptation | Target_PRR_Nausea | 4,192 | 1.8605 | 1.1274 |
| Corrected GATv2-inspired adaptation | Target_PRR_Oedema_peripheral | 3,432 | 4.2265 | 2.5776 |
| Corrected GATv2-inspired adaptation | Target_PRR_Pain | 3,753 | 2.8009 | 1.6567 |
| Corrected GATv2-inspired adaptation | Target_PRR_Pain_in_extremity | 3,300 | 3.2814 | 1.7431 |
| Corrected GATv2-inspired adaptation | Target_PRR_Pneumonia | 3,731 | 4.3412 | 2.4455 |
| Corrected GATv2-inspired adaptation | Target_PRR_Pruritus | 2,879 | 2.9414 | 1.4118 |
| Corrected GATv2-inspired adaptation | Target_PRR_Pyrexia | 3,771 | 4.5663 | 2.2848 |
| Corrected GATv2-inspired adaptation | Target_PRR_Rash | 3,352 | 1.8630 | 1.0867 |
| Corrected GATv2-inspired adaptation | Target_PRR_Renal_failure | 3,125 | 8.1383 | 3.4311 |
| Corrected GATv2-inspired adaptation | Target_PRR_Renal_failure_acute | 3,221 | 8.4236 | 4.0989 |
| Corrected GATv2-inspired adaptation | Target_PRR_Somnolence | 2,788 | 4.4557 | 2.3150 |
| Corrected GATv2-inspired adaptation | Target_PRR_Tremor | 2,790 | 4.6895 | 2.5057 |
| Corrected GATv2-inspired adaptation | Target_PRR_Urinary_tract_infection | 2,973 | 6.1685 | 3.3681 |
| Corrected GATv2-inspired adaptation | Target_PRR_Vomiting | 3,946 | 3.8289 | 1.8520 |
| Corrected GATv2-inspired adaptation | Target_PRR_Weight_decreased | 3,408 | 4.7370 | 2.1193 |
| Corrected GATv2-inspired adaptation | Target_PRR_Weight_increased | 2,779 | 5.6529 | 2.5595 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Abdominal_pain | 3,286 | 4.6916 | 2.2438 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Anaemia | 3,686 | 5.7202 | 3.4532 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Anxiety | 3,360 | 4.3289 | 2.2695 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Arthralgia | 3,373 | 3.0467 | 1.5887 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Asthenia | 3,739 | 5.4167 | 2.5269 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Atrial_fibrillation | 2,846 | 9.0044 | 4.3983 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Back_pain | 3,237 | 5.3140 | 2.7394 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Chest_pain | 3,398 | 3.5667 | 2.0155 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Condition_aggravated | 2,807 | 3.9996 | 2.0763 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Confusional_state | 3,101 | 4.2782 | 2.2175 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Constipation | 2,991 | 6.4521 | 3.3703 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Cough | 3,186 | 4.9069 | 2.6646 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Death | 3,307 | 1.1571 | 0.6612 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Decreased_appetite | 3,129 | 5.3295 | 2.8873 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Dehydration | 3,157 | 6.7379 | 3.5444 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Depression | 3,236 | 3.8605 | 1.9369 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Diarrhoea | 3,990 | 2.7697 | 1.6036 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Dizziness | 3,688 | 2.6464 | 1.5736 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Drug_ineffective | 3,412 | 1.1428 | 0.6481 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Drug_interaction | 3,047 | 7.7548 | 3.8456 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Dyspnoea | 4,047 | 1.6548 | 1.0449 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Fall | 3,477 | 3.8737 | 1.9404 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Fatigue | 3,933 | 1.9528 | 1.2029 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Gait_disturbance | 2,898 | 3.3428 | 1.8274 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_General_physical_health_deterioration | 2,848 | 4.4703 | 2.5708 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Haemoglobin_decreased | 2,781 | 5.4840 | 2.9076 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Headache | 3,645 | 2.2347 | 1.1948 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Hypertension | 3,358 | 5.8637 | 3.2572 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Hypoaesthesia | 2,905 | 4.3187 | 2.3411 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Hypotension | 3,250 | 4.7647 | 2.4914 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Insomnia | 3,108 | 3.0947 | 1.5424 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Loss_of_consciousness | 2,814 | 3.8621 | 1.9747 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Malaise | 3,334 | 2.8575 | 1.3092 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Myocardial_infarction | 2,870 | 4.0474 | 1.9401 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Nausea | 4,192 | 1.7412 | 1.0226 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Oedema_peripheral | 3,432 | 4.0980 | 2.3744 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Pain | 3,753 | 2.6021 | 1.4402 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Pain_in_extremity | 3,300 | 3.1710 | 1.6713 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Pneumonia | 3,731 | 4.2102 | 2.3349 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Pruritus | 2,879 | 2.8466 | 1.3265 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Pyrexia | 3,771 | 4.4126 | 2.1329 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Rash | 3,352 | 1.7317 | 1.0187 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Renal_failure | 3,125 | 7.8813 | 3.2060 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Renal_failure_acute | 3,221 | 8.1845 | 3.9542 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Somnolence | 2,788 | 4.3268 | 2.2498 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Tremor | 2,790 | 4.5494 | 2.3702 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Urinary_tract_infection | 2,973 | 6.0472 | 3.2653 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Vomiting | 3,946 | 3.7609 | 1.7435 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Weight_decreased | 3,408 | 4.6525 | 2.1056 |
| Fingerprint/descriptor ExtraTrees | Target_PRR_Weight_increased | 2,779 | 5.4771 | 2.3676 |
| Fingerprint linear logistic heads | Target_PRR_Abdominal_pain | 3,286 | 4.6857 | 2.2104 |
| Fingerprint linear logistic heads | Target_PRR_Anaemia | 3,686 | 5.7322 | 3.4464 |
| Fingerprint linear logistic heads | Target_PRR_Anxiety | 3,360 | 4.1903 | 2.1645 |
| Fingerprint linear logistic heads | Target_PRR_Arthralgia | 3,373 | 2.9823 | 1.5265 |
| Fingerprint linear logistic heads | Target_PRR_Asthenia | 3,739 | 5.2419 | 2.4626 |
| Fingerprint linear logistic heads | Target_PRR_Atrial_fibrillation | 2,846 | 8.8576 | 4.3812 |
| Fingerprint linear logistic heads | Target_PRR_Back_pain | 3,237 | 5.1768 | 2.7461 |
| Fingerprint linear logistic heads | Target_PRR_Chest_pain | 3,398 | 3.5537 | 1.9922 |
| Fingerprint linear logistic heads | Target_PRR_Condition_aggravated | 2,807 | 3.9003 | 2.0046 |
| Fingerprint linear logistic heads | Target_PRR_Confusional_state | 3,101 | 4.2398 | 2.2047 |
| Fingerprint linear logistic heads | Target_PRR_Constipation | 2,991 | 6.1268 | 3.2825 |
| Fingerprint linear logistic heads | Target_PRR_Cough | 3,186 | 4.7099 | 2.5463 |
| Fingerprint linear logistic heads | Target_PRR_Death | 3,307 | 1.0967 | 0.6247 |
| Fingerprint linear logistic heads | Target_PRR_Decreased_appetite | 3,129 | 5.1037 | 2.7226 |
| Fingerprint linear logistic heads | Target_PRR_Dehydration | 3,157 | 6.6800 | 3.4983 |
| Fingerprint linear logistic heads | Target_PRR_Depression | 3,236 | 3.7354 | 1.8469 |
| Fingerprint linear logistic heads | Target_PRR_Diarrhoea | 3,990 | 2.6828 | 1.5533 |
| Fingerprint linear logistic heads | Target_PRR_Dizziness | 3,688 | 2.5781 | 1.5170 |
| Fingerprint linear logistic heads | Target_PRR_Drug_ineffective | 3,412 | 1.0925 | 0.6030 |
| Fingerprint linear logistic heads | Target_PRR_Drug_interaction | 3,047 | 7.4529 | 3.6981 |
| Fingerprint linear logistic heads | Target_PRR_Dyspnoea | 4,047 | 1.5741 | 0.9820 |
| Fingerprint linear logistic heads | Target_PRR_Fall | 3,477 | 3.7793 | 1.8644 |
| Fingerprint linear logistic heads | Target_PRR_Fatigue | 3,933 | 1.9093 | 1.1652 |
| Fingerprint linear logistic heads | Target_PRR_Gait_disturbance | 2,898 | 3.2744 | 1.7817 |
| Fingerprint linear logistic heads | Target_PRR_General_physical_health_deterioration | 2,848 | 4.4664 | 2.5290 |
| Fingerprint linear logistic heads | Target_PRR_Haemoglobin_decreased | 2,781 | 5.3253 | 2.8842 |
| Fingerprint linear logistic heads | Target_PRR_Headache | 3,645 | 2.1793 | 1.1623 |
| Fingerprint linear logistic heads | Target_PRR_Hypertension | 3,358 | 5.7166 | 3.1551 |
| Fingerprint linear logistic heads | Target_PRR_Hypoaesthesia | 2,905 | 4.0735 | 2.2082 |
| Fingerprint linear logistic heads | Target_PRR_Hypotension | 3,250 | 4.5489 | 2.3855 |
| Fingerprint linear logistic heads | Target_PRR_Insomnia | 3,108 | 3.0292 | 1.5171 |
| Fingerprint linear logistic heads | Target_PRR_Loss_of_consciousness | 2,814 | 3.7811 | 1.9345 |
| Fingerprint linear logistic heads | Target_PRR_Malaise | 3,334 | 2.8204 | 1.2876 |
| Fingerprint linear logistic heads | Target_PRR_Myocardial_infarction | 2,870 | 3.8977 | 1.8398 |
| Fingerprint linear logistic heads | Target_PRR_Nausea | 4,192 | 1.6917 | 0.9990 |
| Fingerprint linear logistic heads | Target_PRR_Oedema_peripheral | 3,432 | 3.9620 | 2.3203 |
| Fingerprint linear logistic heads | Target_PRR_Pain | 3,753 | 2.4684 | 1.3676 |
| Fingerprint linear logistic heads | Target_PRR_Pain_in_extremity | 3,300 | 3.0640 | 1.6390 |
| Fingerprint linear logistic heads | Target_PRR_Pneumonia | 3,731 | 4.1674 | 2.3096 |
| Fingerprint linear logistic heads | Target_PRR_Pruritus | 2,879 | 2.8173 | 1.3118 |
| Fingerprint linear logistic heads | Target_PRR_Pyrexia | 3,771 | 4.3149 | 2.1009 |
| Fingerprint linear logistic heads | Target_PRR_Rash | 3,352 | 1.6732 | 0.9877 |
| Fingerprint linear logistic heads | Target_PRR_Renal_failure | 3,125 | 12.0011 | 3.3321 |
| Fingerprint linear logistic heads | Target_PRR_Renal_failure_acute | 3,221 | 8.0482 | 3.9409 |
| Fingerprint linear logistic heads | Target_PRR_Somnolence | 2,788 | 4.1966 | 2.1504 |
| Fingerprint linear logistic heads | Target_PRR_Tremor | 2,790 | 4.4482 | 2.2911 |
| Fingerprint linear logistic heads | Target_PRR_Urinary_tract_infection | 2,973 | 6.0801 | 3.2710 |
| Fingerprint linear logistic heads | Target_PRR_Vomiting | 3,946 | 3.6943 | 1.7263 |
| Fingerprint linear logistic heads | Target_PRR_Weight_decreased | 3,408 | 4.6032 | 2.0270 |
| Fingerprint linear logistic heads | Target_PRR_Weight_increased | 2,779 | 5.3615 | 2.3230 |
| Fingerprint MLP | Target_PRR_Abdominal_pain | 3,286 | 4.6150 | 2.1532 |
| Fingerprint MLP | Target_PRR_Anaemia | 3,686 | 5.8578 | 3.4306 |
| Fingerprint MLP | Target_PRR_Anxiety | 3,360 | 4.1983 | 2.1073 |
| Fingerprint MLP | Target_PRR_Arthralgia | 3,373 | 2.9579 | 1.5320 |
| Fingerprint MLP | Target_PRR_Asthenia | 3,739 | 5.1949 | 2.3505 |
| Fingerprint MLP | Target_PRR_Atrial_fibrillation | 2,846 | 8.8990 | 4.3136 |
| Fingerprint MLP | Target_PRR_Back_pain | 3,237 | 5.0880 | 2.5694 |
| Fingerprint MLP | Target_PRR_Chest_pain | 3,398 | 3.4842 | 1.9075 |
| Fingerprint MLP | Target_PRR_Condition_aggravated | 2,807 | 3.8438 | 1.9815 |
| Fingerprint MLP | Target_PRR_Confusional_state | 3,101 | 4.2192 | 2.1675 |
| Fingerprint MLP | Target_PRR_Constipation | 2,991 | 6.1988 | 3.2509 |
| Fingerprint MLP | Target_PRR_Cough | 3,186 | 4.6373 | 2.5009 |
| Fingerprint MLP | Target_PRR_Death | 3,307 | 1.1641 | 0.6477 |
| Fingerprint MLP | Target_PRR_Decreased_appetite | 3,129 | 5.0755 | 2.6745 |
| Fingerprint MLP | Target_PRR_Dehydration | 3,157 | 6.5003 | 3.3655 |
| Fingerprint MLP | Target_PRR_Depression | 3,236 | 3.7188 | 1.8353 |
| Fingerprint MLP | Target_PRR_Diarrhoea | 3,990 | 2.7732 | 1.5564 |
| Fingerprint MLP | Target_PRR_Dizziness | 3,688 | 2.4974 | 1.5011 |
| Fingerprint MLP | Target_PRR_Drug_ineffective | 3,412 | 1.0642 | 0.6036 |
| Fingerprint MLP | Target_PRR_Drug_interaction | 3,047 | 7.6567 | 3.7805 |
| Fingerprint MLP | Target_PRR_Dyspnoea | 4,047 | 1.6531 | 1.0301 |
| Fingerprint MLP | Target_PRR_Fall | 3,477 | 3.7067 | 1.8401 |
| Fingerprint MLP | Target_PRR_Fatigue | 3,933 | 1.8921 | 1.1602 |
| Fingerprint MLP | Target_PRR_Gait_disturbance | 2,898 | 3.2577 | 1.7792 |
| Fingerprint MLP | Target_PRR_General_physical_health_deterioration | 2,848 | 4.3331 | 2.4780 |
| Fingerprint MLP | Target_PRR_Haemoglobin_decreased | 2,781 | 5.4427 | 2.8456 |
| Fingerprint MLP | Target_PRR_Headache | 3,645 | 2.1617 | 1.1396 |
| Fingerprint MLP | Target_PRR_Hypertension | 3,358 | 5.5322 | 3.0190 |
| Fingerprint MLP | Target_PRR_Hypoaesthesia | 2,905 | 4.0407 | 2.1688 |
| Fingerprint MLP | Target_PRR_Hypotension | 3,250 | 4.5215 | 2.3132 |
| Fingerprint MLP | Target_PRR_Insomnia | 3,108 | 3.0193 | 1.4929 |
| Fingerprint MLP | Target_PRR_Loss_of_consciousness | 2,814 | 3.7015 | 1.8488 |
| Fingerprint MLP | Target_PRR_Malaise | 3,334 | 2.7307 | 1.2620 |
| Fingerprint MLP | Target_PRR_Myocardial_infarction | 2,870 | 3.7682 | 1.7996 |
| Fingerprint MLP | Target_PRR_Nausea | 4,192 | 1.7031 | 0.9894 |
| Fingerprint MLP | Target_PRR_Oedema_peripheral | 3,432 | 3.8659 | 2.2625 |
| Fingerprint MLP | Target_PRR_Pain | 3,753 | 2.5259 | 1.3883 |
| Fingerprint MLP | Target_PRR_Pain_in_extremity | 3,300 | 3.0211 | 1.5762 |
| Fingerprint MLP | Target_PRR_Pneumonia | 3,731 | 4.1185 | 2.2724 |
| Fingerprint MLP | Target_PRR_Pruritus | 2,879 | 2.7840 | 1.2940 |
| Fingerprint MLP | Target_PRR_Pyrexia | 3,771 | 4.2823 | 2.0452 |
| Fingerprint MLP | Target_PRR_Rash | 3,352 | 1.6902 | 0.9919 |
| Fingerprint MLP | Target_PRR_Renal_failure | 3,125 | 7.8521 | 3.1127 |
| Fingerprint MLP | Target_PRR_Renal_failure_acute | 3,221 | 8.0956 | 3.8853 |
| Fingerprint MLP | Target_PRR_Somnolence | 2,788 | 4.0757 | 2.1319 |
| Fingerprint MLP | Target_PRR_Tremor | 2,790 | 4.3878 | 2.2853 |
| Fingerprint MLP | Target_PRR_Urinary_tract_infection | 2,973 | 5.8814 | 3.0998 |
| Fingerprint MLP | Target_PRR_Vomiting | 3,946 | 3.6474 | 1.6736 |
| Fingerprint MLP | Target_PRR_Weight_decreased | 3,408 | 4.5282 | 1.9886 |
| Fingerprint MLP | Target_PRR_Weight_increased | 2,779 | 5.2326 | 2.2745 |

### Fold spread and paired comparisons

Fold means, sample SDs, and descriptive paired differences are in `comparison_metrics.json`. Paired t intervals use only five fold values; folds are not independent replications, so intervals are descriptive and do not establish significance.

| Contrast | Metric | Mean paired difference | Descriptive 95% interval |
|---|---|---:|---:|
| multimodal_gnn_text_minus_gatv2_corrected | severity_macro_f1 | +0.2611 | +0.0904 to +0.4318 |
| multimodal_gnn_text_minus_gatv2_corrected | binary_micro_f1 | +0.3705 | +0.1758 to +0.5651 |
| multimodal_gnn_text_minus_gatv2_corrected | binary_micro_auroc | +0.3539 | +0.1450 to +0.5629 |
| multimodal_gnn_text_minus_gatv2_corrected | binary_micro_auprc | +0.5286 | +0.2986 to +0.7586 |
| multimodal_gnn_text_minus_gatv2_corrected | prr_masked_rmse | -0.2840 | -0.3520 to -0.2159 |
| multimodal_gnn_text_minus_classical_extratrees | severity_macro_f1 | +0.0245 | -0.0020 to +0.0510 |
| multimodal_gnn_text_minus_classical_extratrees | binary_micro_f1 | +0.1247 | +0.1098 to +0.1396 |
| multimodal_gnn_text_minus_classical_extratrees | binary_micro_auroc | +0.0695 | +0.0615 to +0.0776 |
| multimodal_gnn_text_minus_classical_extratrees | binary_micro_auprc | +0.1863 | +0.1656 to +0.2070 |
| multimodal_gnn_text_minus_classical_extratrees | prr_masked_rmse | -0.0780 | -0.1047 to -0.0512 |
| multimodal_gnn_text_minus_fingerprint_logistic | severity_macro_f1 | +0.0298 | -0.0006 to +0.0601 |
| multimodal_gnn_text_minus_fingerprint_logistic | binary_micro_f1 | +0.0109 | -0.0098 to +0.0316 |
| multimodal_gnn_text_minus_fingerprint_logistic | binary_micro_auroc | +0.0010 | -0.0053 to +0.0072 |
| multimodal_gnn_text_minus_fingerprint_logistic | binary_micro_auprc | +0.0088 | -0.0111 to +0.0288 |
| multimodal_gnn_text_minus_fingerprint_logistic | prr_masked_rmse | -0.1325 | -0.5840 to +0.3189 |
| multimodal_gnn_text_minus_fingerprint_mlp | severity_macro_f1 | -0.0465 | -0.0682 to -0.0247 |
| multimodal_gnn_text_minus_fingerprint_mlp | binary_micro_f1 | -0.0211 | -0.0414 to -0.0008 |
| multimodal_gnn_text_minus_fingerprint_mlp | binary_micro_auroc | -0.0098 | -0.0180 to -0.0015 |
| multimodal_gnn_text_minus_fingerprint_mlp | binary_micro_auprc | -0.0200 | -0.0478 to +0.0078 |
| multimodal_gnn_text_minus_fingerprint_mlp | prr_masked_rmse | +0.0503 | +0.0044 to +0.0962 |
| gatv2_corrected_minus_classical_extratrees | severity_macro_f1 | -0.2366 | -0.3902 to -0.0831 |
| gatv2_corrected_minus_classical_extratrees | binary_micro_f1 | -0.2458 | -0.4377 to -0.0538 |
| gatv2_corrected_minus_classical_extratrees | binary_micro_auroc | -0.2844 | -0.4880 to -0.0809 |
| gatv2_corrected_minus_classical_extratrees | binary_micro_auprc | -0.3423 | -0.5604 to -0.1241 |
| gatv2_corrected_minus_classical_extratrees | prr_masked_rmse | +0.2060 | +0.1418 to +0.2702 |
| gatv2_corrected_minus_fingerprint_logistic | severity_macro_f1 | -0.2314 | -0.3868 to -0.0759 |
| gatv2_corrected_minus_fingerprint_logistic | binary_micro_f1 | -0.3595 | -0.5541 to -0.1650 |
| gatv2_corrected_minus_fingerprint_logistic | binary_micro_auroc | -0.3530 | -0.5576 to -0.1483 |
| gatv2_corrected_minus_fingerprint_logistic | binary_micro_auprc | -0.5198 | -0.7414 to -0.2982 |
| gatv2_corrected_minus_fingerprint_logistic | prr_masked_rmse | +0.1514 | -0.2721 to +0.5749 |
| gatv2_corrected_minus_fingerprint_mlp | severity_macro_f1 | -0.3076 | -0.4836 to -0.1316 |
| gatv2_corrected_minus_fingerprint_mlp | binary_micro_f1 | -0.3916 | -0.5843 to -0.1988 |
| gatv2_corrected_minus_fingerprint_mlp | binary_micro_auroc | -0.3637 | -0.5669 to -0.1605 |
| gatv2_corrected_minus_fingerprint_mlp | binary_micro_auprc | -0.5486 | -0.7657 to -0.3315 |
| gatv2_corrected_minus_fingerprint_mlp | prr_masked_rmse | +0.3343 | +0.2651 to +0.4034 |
| classical_extratrees_minus_fingerprint_logistic | severity_macro_f1 | +0.0053 | -0.0216 to +0.0322 |
| classical_extratrees_minus_fingerprint_logistic | binary_micro_f1 | -0.1138 | -0.1254 to -0.1021 |
| classical_extratrees_minus_fingerprint_logistic | binary_micro_auroc | -0.0686 | -0.0730 to -0.0641 |
| classical_extratrees_minus_fingerprint_logistic | binary_micro_auprc | -0.1775 | -0.1969 to -0.1581 |
| classical_extratrees_minus_fingerprint_logistic | prr_masked_rmse | -0.0546 | -0.4903 to +0.3812 |
| classical_extratrees_minus_fingerprint_mlp | severity_macro_f1 | -0.0709 | -0.1029 to -0.0390 |
| classical_extratrees_minus_fingerprint_mlp | binary_micro_f1 | -0.1458 | -0.1544 to -0.1372 |
| classical_extratrees_minus_fingerprint_mlp | binary_micro_auroc | -0.0793 | -0.0850 to -0.0736 |
| classical_extratrees_minus_fingerprint_mlp | binary_micro_auprc | -0.2063 | -0.2249 to -0.1877 |
| classical_extratrees_minus_fingerprint_mlp | prr_masked_rmse | +0.1283 | +0.0772 to +0.1794 |
| fingerprint_logistic_minus_fingerprint_mlp | severity_macro_f1 | -0.0762 | -0.1077 to -0.0447 |
| fingerprint_logistic_minus_fingerprint_mlp | binary_micro_f1 | -0.0320 | -0.0387 to -0.0253 |
| fingerprint_logistic_minus_fingerprint_mlp | binary_micro_auroc | -0.0107 | -0.0136 to -0.0079 |
| fingerprint_logistic_minus_fingerprint_mlp | binary_micro_auprc | -0.0288 | -0.0398 to -0.0178 |
| fingerprint_logistic_minus_fingerprint_mlp | prr_masked_rmse | +0.1829 | -0.2399 to +0.6056 |

## Feature ablation

The saved classical severity-only feature ablations compare Morgan, MACCS, physicochemical descriptors, and combined fingerprints. They are not modality ablations and do not establish causal feature importance.

| ExtraTrees feature subset | Accuracy | Macro-F1 |
|---|---:|---:|
| morgan | 0.7489 | 0.6696 |
| maccs | 0.7126 | 0.6346 |
| physchem | 0.6156 | 0.4964 |
| fingerprints | 0.7573 | 0.6856 |

## Runtime and model settings

| Model | Fold | Training seconds | Selected epoch | Peak GPU allocation |
|---|---:|---:|---:|---:|
| Archived multimodal molecular GNN + pharmacology text | 0 | not recorded | 27 | n/a |
| Archived multimodal molecular GNN + pharmacology text | 1 | not recorded | 25 | n/a |
| Archived multimodal molecular GNN + pharmacology text | 2 | not recorded | 22 | n/a |
| Archived multimodal molecular GNN + pharmacology text | 3 | not recorded | 19 | n/a |
| Archived multimodal molecular GNN + pharmacology text | 4 | not recorded | 22 | n/a |
| Corrected GATv2-inspired adaptation | 0 | 6.09 | 50 | 209.4 MiB allocator peak |
| Corrected GATv2-inspired adaptation | 1 | 1.13 | 8 | 211.5 MiB allocator peak |
| Corrected GATv2-inspired adaptation | 2 | 1.26 | 9 | 210.8 MiB allocator peak |
| Corrected GATv2-inspired adaptation | 3 | 0.95 | 6 | 209.5 MiB allocator peak |
| Corrected GATv2-inspired adaptation | 4 | 1.04 | 7 | 213.3 MiB allocator peak |
| Fingerprint/descriptor ExtraTrees | 0 | 384.59 | n/a | n/a |
| Fingerprint/descriptor ExtraTrees | 1 | 389.59 | n/a | n/a |
| Fingerprint/descriptor ExtraTrees | 2 | 456.06 | n/a | n/a |
| Fingerprint/descriptor ExtraTrees | 3 | 355.61 | n/a | n/a |
| Fingerprint/descriptor ExtraTrees | 4 | 366.28 | n/a | n/a |
| Fingerprint linear logistic heads | 0 | 29.24 | 14 | 670.9 MiB allocator peak |
| Fingerprint linear logistic heads | 1 | 25.56 | 12 | 676.6 MiB allocator peak |
| Fingerprint linear logistic heads | 2 | 26.04 | 14 | 671.3 MiB allocator peak |
| Fingerprint linear logistic heads | 3 | 24.91 | 14 | 668.5 MiB allocator peak |
| Fingerprint linear logistic heads | 4 | 23.89 | 13 | 672.3 MiB allocator peak |
| Fingerprint MLP | 0 | 18.89 | 6 | 707.2 MiB allocator peak |
| Fingerprint MLP | 1 | 28.24 | 9 | 711.0 MiB allocator peak |
| Fingerprint MLP | 2 | 21.14 | 7 | 706.3 MiB allocator peak |
| Fingerprint MLP | 3 | 20.92 | 7 | 703.2 MiB allocator peak |
| Fingerprint MLP | 4 | 22.29 | 8 | 706.9 MiB allocator peak |

New linear and MLP fits together took 241.14 seconds across five folds. Device: cuda; GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU; Python 3.11.16; PyTorch 2.11.0+cu130; scikit-learn 1.9.1. CUDA values are PyTorch allocator peaks, not total board memory. Existing multimodal elapsed time was not recorded.

## Models omitted and limitations

- XGBoost and LightGBM were unavailable in the existing environment; no dependency was installed.
- Graph-only and text-only ablations were skipped. The current multimodal encoder concatenates both modality embeddings through a shared projection. Setting one input to zero would still retain its learned branch and would not be a faithful modality removal. Implementing an isolated modality-specific architecture and training pipeline is needed before making such ablation claims.
- Random Forest was omitted because ExtraTrees already supplies a closely related tree-ensemble baseline.
- Exploratory additional-baseline runs `additional_baselines_20261024_01`, `_02`, and `_03` exited before producing a complete fold; no diagnostic traceback was captured, so no scores are taken from them. The completed `_04` development run is preserved but excluded from primary results because its random seeds were not explicit. The final reported new results come from deterministic `_05`.
- The GATv2 model is a documented adaptation, not an exact reproduction of the paper.
- The Minor severity class is sparse; per-class metrics should be read with support. PRR metrics cover positive observed targets only. No valid interaction-existence task is available without labeled non-interaction pairs.
- The new linear and MLP models use the existing fingerprint/descriptor feature store; they do not include pharmacology text or molecular message passing.

## Recommendation

On these fixed folds, the fingerprint MLP has the highest measured pooled severity accuracy/macro-F1, binary micro/macro F1 and ranking metrics, and the lowest positive-mask PRR RMSE among the five evaluated model entries. Compared with the archived multimodal model, its pooled severity macro-F1 is higher by 0.0456, binary micro-F1 is higher by 0.0205, and masked PRR RMSE is lower by 0.0494. The linear fingerprint model scores below the archived model on severity macro-F1 (0.6799 vs 0.7098), binary micro-F1 (0.7123 vs 0.7239), and PRR RMSE (4.6136 vs 4.4635), although its masked PRR MAE is lower (2.1175 vs 2.1589). These are observed benchmark differences, not significance claims; verify with another prespecified evaluation or external dataset before treating them as generalizable. The MLP is the strongest candidate from this comparison for all three measured task families, while the multimodal model remains the reference for the platform's graph+pharmacology architecture.

## Reproduction and artifacts

- Additional model run: `research_baselines/final_comparison/runs/additional_baselines_20261024_05/` (fold checkpoints, inner-best checkpoints, epoch histories/selections, OOF predictions, logs, manifest, `config_snapshot.json`).
- Final evaluation: `research_baselines/final_comparison/runs/comparison_extension_20261024_04/comparison_metrics.json` and `research_baselines/final_comparison/runs/comparison_extension_20261024_04/evaluation.log` (pooled and fold metrics, all 50 binary per-label metrics per model, all 50 PRR target valid counts/errors, paired comparisons, and classical feature ablations).
- Prior verified source runs: `runs/comparison_benchmark_20261024_08/` and its staged source model directories.
- Reproduction commands and fit details: `README.md` and `docs/baseline_methodology.md`.

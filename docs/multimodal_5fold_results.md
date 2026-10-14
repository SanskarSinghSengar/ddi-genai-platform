# Multimodal Multi-Task DDI Model — 5-Fold Results

## 1. Experiment Overview

This experiment evaluates the multimodal multi-task Drug–Drug Interaction (DDI) prediction architecture using grouped 5-fold cross-validation.

The model combines:

1. Molecular structure information from SMILES.
2. Pharmacological information from indication, warning, and CYP450 fields.
3. Symmetric drug-pair representation.
4. Multi-task prediction of:
   - DDI severity
   - 50 binary side-effect targets
   - 50 PRR regression targets

The purpose of this experiment is to establish a reliable predictive baseline before adding explainability, retrieval-augmented generation (RAG), and the GenAI explanation layer.

---

## 2. Dataset

Training dataset:

- 15,284 drug-pair rows
- 126 columns
- 3 severity classes present in the training data:
  - Major
  - Moderate
  - Minor
- Contraindication exists in the official task definition but has no training examples and was therefore not synthesized or artificially introduced.

Multi-task targets:

- 1 severity target
- 50 binary side-effect targets
- 50 PRR continuous targets

No external data was used.

---

## 3. Validation Strategy

A grouped 5-fold cross-validation strategy was used.

The grouping key is the canonical unordered raw-SMILES drug pair:

```text
canonical_pair(A, B) = canonical_pair(B, A)
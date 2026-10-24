# Paper versus implementation

## Paper inspection

The repository did not contain the paper PDF, supplement, or source code. The publisher record available during preparation gives the title, authors, DOI `10.1109/ISEAE69422.2026.11544474`, and an abstract describing multi-view molecular/physicochemical representations, feature attention, a multi-layer GATv2 drug graph encoder, and binary interaction detection plus interaction-type prediction. A web search for the exact title/DOI and source-code terms did not identify an official code repository or downloadable benchmark. The implementation is therefore not a reproduction of undocumented layer dimensions, losses, dataset preprocessing, split, or hyperparameters.

The user's paper synopsis additionally identifies Morgan fingerprints, MACCS keys, physicochemical descriptors, and binary interaction/type outputs. The feature types inform the view design below. Exact paper-specific output mapping and architecture details could not be verified without the full text.

## Adaptation decisions

- Deterministic RDKit Morgan radius-2 fingerprints, 2048 bits; MACCS keys; 11 listed physicochemical descriptors.
- Each feature view is projected to a shared width and fused with learned softmax feature attention.
- A compact GATv2-style graph encoder uses drug nodes and undirected edges from the **training fold's input pair list only**. Edges carry no target labels. Validation pairs do not create edges. This transductive graph construction is an explicit adaptation and is not asserted to be the paper's exact graph construction.
- The pair head uses `[hA+hB, abs(hA-hB), hA*hB]`, making predictions symmetric to drug order.
- Heads predict the observed severity classes, 50 provided binary adverse-event targets, and 50 PRR targets. Severity labels are not renamed as interaction types. The binary targets are not interaction-existence labels.
- The dataset contains no labeled non-interaction examples, so binary interaction-existence evaluation is not supported. The supplied binary targets remain valid only as their named adverse-event labels.
- PRR loss and evaluation use entries with positive ground-truth PRR only, matching the repository's project protocol. Descriptor scaling is fitted on training-fold drugs only; molecular fingerprints/descriptors are deterministic per SMILES.
- Validation uses the repository's deterministic SHA-256 `ddi-pair-fold-v1` rule on unordered raw SMILES pairs, five folds, seed 42. This avoids exact ordered/reversed pair leakage. It does not guarantee scaffold or drug-identity separation.
- The available data are the project's Deep-Pharma competition CSVs, not a verified copy of the paper benchmark. Scores must not be compared as if datasets/splits matched.

## Validation boundary

Preparation reads only `data/raw/train.csv`; it does not inspect test labels or generate features from test rows. Training and evaluation consume cached training rows only. The official competition test is outside this baseline.

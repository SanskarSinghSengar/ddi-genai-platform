# Transition plan: small GPU molecular baseline

## Purpose and scope

The character TF-IDF baseline is computationally impractical on the target laptop: its optimized fold 0 used 36,033 pair-feature columns and about 1.41 GiB of CSR storage, while severity fitting alone remained active for about four minutes. This plan replaces that baseline direction with a compact, SMILES-derived molecular graph model that uses the existing PyTorch/CUDA environment.

This document is a plan only. It does not install RDKit, parse the dataset, create graph caches or processed data, train a model, or access the official test targets. The eventual full platform remains multimodal and multi-task; this first molecular model is a deliberately narrow graph-only benchmark.

## 1. Dependency: RDKit

Add RDKit as the only new dependency needed for this phase. PyTorch, NumPy, and the project device utility already exist in `ddi_ai`. RDKit is required to parse and sanitize each SMILES and expose atom, bond, aromaticity, charge, hydrogen, hybridization, chirality, and ring information from which to construct a molecular graph. Character processing of a SMILES string cannot reliably recover those chemical relationships.

When installation is separately authorized, first confirm the RDKit build supports Python 3.11 on this Windows Conda environment; record the exact package/build and `rdBase.rdkitVersion`. Do not add PyTorch Geometric for the baseline: implement batching and message passing with PyTorch tensors and standard scatter-free dense adjacency operations. This avoids another compiled dependency and gives direct control over RTX 3050 memory.

## 2. SMILES-to-graph conversion

For each raw SMILES, call RDKit parsing with sanitization enabled. Convert a valid molecule into:

- atom feature rows, with categorical features for atomic number, degree, formal charge, total hydrogen count, hybridization, chirality, aromaticity, and ring membership;
- bond connectivity and bond features for single/double/triple/aromatic type, conjugation, ring membership, and stereochemistry when available;
- one directed neighbor relation in each direction for every bond.

Embed categorical atom and bond values in the network rather than constructing large one-hot vectors. Reserve an unknown category only for explicitly supported RDKit values; do not silently replace a failed SMILES parse with an empty molecule. Record parse failures with `Pair_ID`, side (`A` or `B`), raw SMILES, and RDKit diagnostic. Do not drop a row or invent a graph: if any training SMILES is invalid, stop before fitting and require an explicit data-quality decision.

Memoize conversions in memory by exact SMILES string during one run, since the same drug appears in many pairs. Cache identity must include an input hash and RDKit version if a persistent cache is introduced later. The validation split remains based on the approved exact raw SMILES key; RDKit canonicalization must not change pair-fold assignment.

## 3. Graph batching and maximum size

Use padded, size-bucketed graph batches with a dynamically selected atom width. The initial configurable guard is `max_atoms_per_molecule = 256`; do not truncate atoms or bonds. Before training, inventory valid molecules' atom counts. If any molecule exceeds the configured guard, raise the guard or implement a documented memory-safe path and rerun the graph-size check. Do not silently omit or trim that molecule.

Represent a batch as atom-category tensors, bond-type adjacency channels, and an atom mask. Pad only to the largest molecule in a size bucket, not to a global maximum. Keep adjacency sparse on CPU during batching and move only the current padded minibatch to the selected device. For 8 DDI pairs, there are at most 16 molecule graphs; at a 256-atom padded width, four float32 bond-adjacency channels occupy about 16 MiB. Activations and optimizer state are also small at hidden width 64, but actual CUDA peak allocation must be measured.

The row and pair count is controlled by both pair batch size and padded-atom cost. Use deterministic atom-count buckets and enforce a configurable per-batch padded-atom-slot budget. A molecule above the per-molecule cap is an explicit preflight error, never a truncated input.

## 4. Lightweight GNN architecture

Use one shared drug graph encoder for both drugs:

1. Sum learned embeddings for the atom's categorical features and project to width 64.
2. Apply two bond-aware message-passing layers. Each layer transforms neighboring atom states separately by bond type, aggregates through dense typed adjacency matrix products, applies GELU, LayerNorm, a residual connection, and dropout 0.1.
3. Apply masked global mean pooling and masked global max pooling, concatenate them, and project to a 128-dimensional drug embedding.

This two-layer, width-64 encoder is smaller than the eventual three-layer, width-128 model described in the master specification. It is large enough to learn local atom and bond environments while keeping pair batches practical on a 6 GB card. Keep layer count, hidden width, dropout, and atom cap configurable. The first experiment is graph-only: no pharmacology text, Morgan branch, descriptors, pretrained embeddings, RAG, or LLM.

Dense, typed adjacency products are selected here to keep implementation simple and deterministic, and to avoid CUDA scatter-add atomics. Enforce PyTorch deterministic algorithms for the chosen operations and fail visibly if the selected CUDA/PyTorch build cannot provide them; do not silently turn determinism off.

## 5. Symmetric pair representation

Run both drugs through the same encoder with shared parameters to obtain `hA` and `hB`. Construct the master-spec symmetric features:

```text
sum      = hA + hB
abs_diff = abs(hA - hB)
product  = hA * hB
min      = elementwise_min(hA, hB)
max      = elementwise_max(hA, hB)
```

Concatenate those five vectors (640 values at the proposed 128-dimensional embedding), then project through a small `Linear(640, 128) -> GELU -> Dropout -> LayerNorm` pair layer. Do not concatenate `[hA, hB]` as an ordered pair. Add a test that swapping the pair gives the same fused representation and predictions within a configured floating-point tolerance.

## 6. First prediction head and later multi-task extension

Implement **severity classification first**. It exercises graph parsing, batching, the shared molecular encoder, symmetric fusion, and GPU training end to end without the per-target loops that made the TF-IDF baseline impractical. The head emits logits for the severity classes discovered in the training partition and uses weighted cross-entropy with class weights derived only from the current training folds.

Keep the encoder and symmetric pair trunk reusable. Once this single-head baseline is stable, add the 50 side-effect logits and the 50 PRR outputs as separate heads over the same pair representation. The later side-effect head will use `BCEWithLogitsLoss` and report micro-F1; the PRR head will use a positive output transform and a loss masked to `y_true > 0`. Do not implement those heads in this immediate phase.

## 7. Batch-size and optimization strategy

Start with `batch_size_pairs = 8`, `gradient_accumulation_steps = 4` (effective 32 pairs per optimizer update), AdamW, learning rate `2e-4`, weight decay `1e-4`, gradient clipping at 1.0, and up to 30 epochs with early stopping on validation severity macro-F1 (patience 5). These are initial configurable settings, not fixed scientific conclusions.

Use deterministic shuffling from seed 42 within/among atom-count buckets. Begin with zero data-loader worker processes on Windows; the graph cache can serve repeated SMILES within the main process. If memory is high, lower pair batch size while increasing accumulation to preserve the effective pair count. Validation uses `model.eval()` and `torch.inference_mode()` in small batches.

## 8. Mixed precision

On CUDA, use PyTorch autocast with float16 and `GradScaler` for the encoder and pair trunk. Cast severity logits to float32 before cross-entropy and metric calculations. Keep graph indices, categorical atom/bond identifiers, class targets, and masks in integer/boolean types. Use full float32 for CPU runs and as a configurable CUDA fallback if a numerical issue occurs. Record whether AMP was enabled, the autocast type, and scaler settings. Do not enable AMP for the CPU path.

## 9. CPU/CUDA device selection

Use the existing centralized `resolve_device` utility and CLI semantics:

- `--device auto`: CUDA when available, otherwise CPU;
- `--device cuda`: use CUDA or raise the utility's clear unavailable-device error;
- `--device cpu`: run on CPU.

Move the model and each minibatch through this single selected device. Do not scatter `.cuda()` calls through the graph conversion, dataset, or model code. RDKit parsing and initial graph construction stay on CPU; only the current graph batch is transferred to CUDA. The baseline does not use a second GPU library.

## 10. Validation remains unchanged

Retain the approved `ddi-pair-fold-v1` deterministic five-fold assignment exactly:

- derive the group from `tuple(sorted((SMILES_A.strip(), SMILES_B.strip())))` using the approved seed-42 SHA-256 rule;
- keep every repeated pair, reversal, and conflicting-label observation in its single assigned fold;
- for the first fixed development run, train on folds 1-4 and validate on fold 0;
- fit any learned class weights and model parameters using folds 1-4 only;
- keep official test data and its hidden targets out of graph/model selection.

Graph conversion is a stateless input transform; it does not change the pair key or create a new split. The 489 repeated unordered groups and their unresolved label conflicts remain as supplied. Preserve rows and Pair_IDs; do not vote, average, or relabel. The 12 train/test pair overlaps remain in the official test file and are not used during this internal validation.

## 11. Absent Contraindication class

Training contains `Major`, `Minor`, and `Moderate`, and zero `Contraindication` examples. Derive the actual class-to-index mapping from the training partition; do not hard-code three or four classes. The initial head can predict only classes with training support. Do not synthesize Contraindication examples or claim performance for that class. Report the missing class and its zero support. Report observed-class macro-F1 separately from any competition scorer convention that includes an absent fourth class. Resolve the official absent-class scoring convention before any final submission; this baseline creates no submission.

## 12. Metrics

For the immediate severity model, report:

- row-weighted severity macro-F1 as the primary validation metric;
- per-class precision, recall, F1, and support, with `zero_division=0`;
- confusion matrix and balanced accuracy as diagnostics;
- pair-balanced macro-F1 as a diagnostic, using the approved inverse-pair-row weights;
- validation class mapping and support, including explicit zero support for Contraindication.

When the multi-task heads are added later, preserve the agreed metric definitions: side-effect micro-F1 at the documented threshold (0.5 as the untuned reference, with threshold tuning based on training-only grouped out-of-fold predictions if pursued), and masked PRR RMSE/MAE only where `y_true > 0`, plus inverse RMSE only when confirmed to reproduce the competition rule. Keep row-weighted scores primary and pair-balanced results diagnostic. Do not tune on the official test set.

## 13. GPU and system-memory safeguards

Treat 6 GB as installed VRAM, not all available model memory. Query free/total CUDA memory before fitting and log current/peak allocated and reserved bytes at each epoch and validation stage. Set a configurable peak allocated-memory guard at 5.0 GiB; if warm-up or a batch approaches it, stop and retry with a smaller pair batch and proportionally more gradient accumulation. If batch size one still exceeds the guard, abort clearly rather than loop or continue toward OOM. On CUDA OOM, release the failed batch, clear cached allocator blocks, record the exception, and follow the same one-step batch-size backoff policy.

Keep only the active minibatch's dense adjacency and activations on the GPU. Do not move all molecular graphs, predictions, or the whole dataset to CUDA. Do not cache embeddings for all pairs on GPU. Record system RAM working-set snapshots alongside CUDA allocated/reserved/peak usage. Gradient checkpointing remains off for this small first model and can be enabled if profiling justifies its compute tradeoff.

## 14. Reproducibility and implementation gates

Every run records:

- seed 42 for Python, NumPy, PyTorch CPU/CUDA, sampler, and workers if later enabled;
- deterministic-algorithm settings and relevant CUDA environment settings established before CUDA initialization;
- Python, PyTorch, CUDA runtime, driver/GPU name, and RDKit versions;
- git commit and config hash, timestamp, exact dataset path/hash, discovered schema, feature/model configuration, and class mapping;
- split algorithm/version/seed, Pair_ID-to-fold manifest, train/validation row and pair-group counts, and pair-key disjointness;
- graph parser failures and atom-count distribution, with no silent row removal;
- batch size, gradient accumulation, AMP settings, epoch and stage timing, peak system/GPU memory, checkpoint-selection metric, and all reported metrics.

The implementation phase should begin only after RDKit installation is separately authorized. Its first validation work should be unit tests for SMILES parsing and invalid-SMILES reporting, atom/bond feature bounds, batch padding/masks, deterministic graph batching, pair-swap symmetry, and CPU/CUDA forward smoke tests. Then run a tiny synthetic one-epoch smoke test, followed by the authorized fold-0 severity-only experiment. Do not launch all five folds until fold 0 demonstrates practical runtime, memory use, and stable metrics.

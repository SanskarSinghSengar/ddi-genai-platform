# Feature-Attentive GATv2-inspired DDI baseline

An isolated research adaptation for the repository's competition training CSV. It is **not an exact reproduction**: the paper PDF/supplement, official source, and verified paper benchmark were unavailable. See `docs/paper_vs_implementation.md` before interpreting results.

## Tasks and limits

The implementation predicts the three severity classes present in training, the 50 named binary adverse-event targets, and 50 PRR targets. Severity is not treated as interaction type, and no binary target is interpreted as interaction existence. There are no labeled non-interaction examples, so interaction-existence evaluation is unavailable. The model uses an undirected training-fold pair graph built without labels, feature-attentive fusion of Morgan/MACCS/descriptors, compact GATv2-style layers, and symmetric pair fusion. Fold and output details are in the paper comparison document.

## Environment

Use the already provisioned `ddi_ai` conda environment when it contains PyTorch, CUDA, RDKit, NumPy, scikit-learn, and PyYAML. PyG is not required. The requirements file is a separate-environment reference; do not install it into the production application environment without reviewing the PyTorch/CUDA build compatibility. All outputs below remain under this directory by default.

Run commands from the repository root in Windows CMD:

```cmd
conda activate ddi_ai
python research_baselines\feature_attentive_gatv2\scripts\check_environment.py
```

RDKit must parse `CCO`; environment check exits nonzero if core checks fail. Do not proceed to feature preparation until this succeeds.

## Prepare and validate data

```cmd
python research_baselines\feature_attentive_gatv2\scripts\prepare_data.py
```

This validates header uniqueness, required fields, target values, RDKit SMILES parsing, derives target names and severity mapping, and writes deterministic chemistry features. It reads only `data/raw/train.csv`. It refuses to overwrite a non-empty prepared-data folder.

Validate the cached array shapes, finite feature values, target values, severity mapping, and grouped fold counts before training:

```cmd
python research_baselines\feature_attentive_gatv2\scripts\validate_prepared.py
```

## Smoke test (only when you choose to run it)

```cmd
if not exist research_baselines\feature_attentive_gatv2\runs mkdir research_baselines\feature_attentive_gatv2\runs
python research_baselines\feature_attentive_gatv2\scripts\train.py --epochs 1 --max-rows 500 --output-dir runs\smoke_20261024 > research_baselines\feature_attentive_gatv2\runs\smoke_20261024.log 2>&1
```

Inspect `research_baselines\feature_attentive_gatv2\runs\smoke_20261024.log` and `research_baselines\feature_attentive_gatv2\runs\smoke_20261024\run_manifest.json`. A subset smoke test is only a pipeline check; it is not a metric estimate. Use a fresh output path for each run.

## Full grouped five-fold training

```cmd
if not exist research_baselines\feature_attentive_gatv2\runs mkdir research_baselines\feature_attentive_gatv2\runs
python research_baselines\feature_attentive_gatv2\scripts\train.py --output-dir runs\gatv2_grouped5_seed42 > research_baselines\feature_attentive_gatv2\runs\gatv2_grouped5_seed42.log 2>&1
```

The process runs independently in the terminal. Each outer fold reserves a target-blind, unordered-pair-grouped inner split for early stopping; its outer fold is used only for final predictions. Each fold writes `latest.pt` (resumable state), `best.pt`, `scaler.json`, and validation predictions under `research_baselines\feature_attentive_gatv2\runs\gatv2_grouped5_seed42\fold_N\`. A manifest records fold row counts, selected epochs, duration, seed, and device. Resume an interrupted run with the same command and `--resume`; use the same config and arguments. Resume only matching incomplete output.

Conservative defaults: two 64-wide GATv2-style layers, two heads, full-graph/full-fold forward in FP32, 30 epoch maximum, early-stop patience 5, AdamW, seed 42, device auto. Use `--device cpu` or `--device cuda` to override. `--max-rows` is for smoke testing only. No runtime estimate is provided because this implementation has not been benchmarked.

The objective computes severity class weights and binary positive weights from each fold's inner-fit labels only. Positive PRR targets are transformed with `log1p`, standardized using inner-fit positive entries only, and inverse-transformed with `expm1` for saved predictions. This prevents the raw PRR scale from dominating the summed multi-task loss and keeps predicted PRR non-negative. Binary probabilities use positive-weighted BCE and should not be interpreted as calibrated probabilities. `--fold N` runs one outer fold for a controlled pilot; its evaluation is partial and is not a five-fold estimate.

## Evaluate saved fold predictions

```cmd
python research_baselines\feature_attentive_gatv2\scripts\evaluate.py --run-dir runs\gatv2_grouped5_seed42
```

Writes `research_baselines\feature_attentive_gatv2\runs\gatv2_grouped5_seed42\evaluation.json`, including severity accuracy/macro-F1/per-class metrics/confusion matrix, binary micro-F1 and per-label metrics at fixed threshold 0.5, and PRR positive-truth masked RMSE/MAE.

For a smoke run or a deliberate subset, add `--allow-partial`; full-run evaluation otherwise refuses incomplete row/fold coverage.

## Tests

```cmd
python -m unittest discover -s research_baselines\feature_attentive_gatv2\tests -v
```

Do not treat the grouped validation score as comparable to the paper's result or a different benchmark/split.

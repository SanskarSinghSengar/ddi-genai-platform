# Fold-0 classical baseline performance review

## Scope and run status

The configured fold-0 run was allowed to run for more than one hour and had an observed working set of about 6.2 GiB without completing. The process was stopped after confirming it was the `ddi_ai` Python process used for this run. It did not produce metrics or a completed model artifact; the baseline artifact directory contains only `.gitkeep` and empty stdout/stderr log files. The optimized implementation has not been run on the real dataset.

The pair-grouped five-fold validation design is retained. The performance settings below have now been implemented; no validation, dataset, target, or metric definitions were changed.

## 1. Prior run bottleneck

The dominant cost is fitting many independent linear estimators against a very large, unusually dense-for-text sparse feature matrix. The models are fitted sequentially. Reusing the same feature matrix avoids repeating TF-IDF vectorization for every target, but it does not avoid each estimator repeatedly scanning the matrix during optimization.

The prior configuration requested up to 1,000 iterations for each logistic regression. The 50 side-effect classifiers used `liblinear`; each PRR model also created a masked row subset of the large sparse matrix and fit a separate Ridge regressor. There was no progress log inside those target loops, so a long pause after feature creation did not show which individual target was being fitted.

## 2. Previous TF-IDF dimensionality and matrix size

Observed fold-0 feature-build output:

| Measurement | Training | Validation |
|---|---:|---:|
| Rows | 12,222 | 3,062 |
| Pair feature columns | 150,033 | 150,033 |
| Nonzero entries | 275,126,831 | 69,073,780 |

The shared character TF-IDF vocabulary has 50,000 dimensions. Pair fusion concatenates three transforms—sum, absolute difference, and elementwise product—plus 33 missingness features (three transforms for each of 11 pharmacology fields): `3 × 50,000 + 33 = 150,033` columns. The matrices contain about 22,500 nonzero values per row on average, substantial work for every model fit.

With float32 values and likely int32 CSR indices, the two logged matrices alone require approximately 2.56 GiB (about 2.05 GiB training and 0.51 GiB validation), excluding row pointers and Python/model overhead. The 6.2 GiB process working set is therefore plausible once temporary side matrices, feature-construction buffers, target-specific row slices, and estimator workspaces are included. This is an estimate from the logged shape and nonzero counts, not a memory-profiler measurement.

## 3. Previous estimator configuration

From `configs/baseline.toml` and the estimator definitions:

| Task | Count | Current estimator settings |
|---|---:|---|
| Severity | 1 | `LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42)` |
| Binary side effects | 50 | One `LogisticRegression(C=1.0, solver="liblinear", max_iter=1000, class_weight="balanced", random_state=42)` per target that varies in training; constant-target labels use a fallback. |
| PRR | 50 | One `Ridge(alpha=1.0)` per target, trained on that target's positive rows. It has no explicitly configured `max_iter`; the sparse solver is selected by `solver="auto"`. |

Thus the run can involve 101 estimator fits (one severity, up to 50 binary, and 50 PRR), with lower counts only when a target takes a fallback. Training is sequential. Binary targets are processed individually rather than through one shared multi-output estimator. PRR targets also require separate fits because each target has its own positive-value mask.

## 4. Why this can exceed an hour

The most likely explanation is the combination of:

1. **Large sparse workload:** each linear optimization sees up to 12,222 rows and 150,033 columns, with 275 million nonzeros in the training matrix.
2. **High iteration ceiling:** each of the 51 logistic fits can make as many as 1,000 iterations. The configuration does not expose or set a convergence tolerance.
3. **Repeated optimization:** the same matrix is reused, but every binary classifier optimizes separate coefficients and repeatedly reads its rows/features. If all 50 labels vary, this is 50 full classifier fits in addition to severity.
4. **Repeated PRR slices and fits:** each target constructs a positive-row subset from the sparse matrix and fits Ridge independently. These subsets are not precomputed or shared, and the solver iteration limit is not controlled here.
5. **Feature construction is itself costly:** before model fitting, the implementation transforms both drug sides for both partitions and constructs the symmetric sums, differences, and products. The observed feature-build result already contains hundreds of millions of nonzeros.

The matrix is built once and passed to the models, so TF-IDF vectorization is not repeated for each target. The avoidable repeated work is primarily optimization over the same high-dimensional representation, along with per-target PRR row slicing—not repeated vocabulary fitting. The observed runtime does not identify exactly which estimator was active when the process was stopped, so attributing the whole delay to one solver would be speculative.

## 5. Optimized configuration now implemented

Keep the same raw inputs, pair symmetry, target definitions, and deterministic pair-grouped fold assignment. Reduce feature work and bound iterative optimization:

| Setting | Previous | Implemented default |
|---|---:|---:|
| Character n-gram range | 2–5 | 2–4 |
| TF-IDF vocabulary cap | 50,000 | 12,000 |
| Minimum document frequency | 2 | 3 |
| Pair feature dimension upper bound | 150,033 | 36,033 |
| Logistic solver | severity `lbfgs`, binary `liblinear` | `saga` for severity and binary labels |
| Logistic `max_iter` | 1,000 | 150 |
| Logistic tolerance | library default | `1e-3` |
| Logistic regularization | `C=1.0` | configurable `C=1.0` |
| Ridge solver/limit | `auto`, no explicit limit | sparse `lsqr`, `max_iter=100`, `tol=1e-3` |
| Ridge regularization | `alpha=1.0` | configurable `alpha=1.0` |

The implemented defaults keep `C=1.0`, `alpha=1.0`, class weighting, and seed 42. `configs/baseline.toml` exposes the vocabulary size, n-gram range, logistic and Ridge iteration/tolerance settings, and both regularization strengths. The solver choice remains `saga` for logistic regression and `lsqr` for Ridge. Scikit-learn convergence warnings remain visible, and model logs include iteration counts and fit durations for each target. The experiment runner also records stage durations, process memory snapshots where the platform API is available, CSR storage bytes, dimensions, and nonzero counts.

The current feature builder already shares one vocabulary and one final pair matrix across model fits; that reuse is preserved. Drug A and B are transformed together with the same fitted vocabulary in one call for each partition. Target labels are retained. If `saga` with the reduced feature matrix remains too slow, a separate measured option is `SGDClassifier(loss="log_loss")` for binary labels; it optimizes a logistic loss with sparse updates but must be reported as a different estimator and compared for convergence and validation quality before replacing the LogisticRegression reference.

## 6. Expected memory and runtime change

Reducing the shared vocabulary from 50,000 to 12,000 cuts the pair-feature dimension upper bound from 150,033 to 36,033 (about 4.2 times fewer columns). If nonzero density scaled similarly, the two CSR matrices would fall from about 2.56 GiB to roughly 0.6 GiB; actual nonzeros and peak RSS must be measured because the n-gram range and `min_df` also change density. A materially lower process peak than 6.2 GiB is expected, with room for estimator buffers on a 16 GB laptop.

The lower feature count, sparse-oriented logistic solver, and approximately 6.7 times smaller iteration ceiling should reduce fitting work substantially. This is an expected reduction, not a measured memory or runtime result: the real-data experiment has not been rerun. Convergence and sparse density vary by target, so actual peak memory, per-stage timing, warnings, and validation quality must be inspected when a run is authorized.

## 7. GPU relevance

GPU acceleration is not relevant to the current baseline implementation. `TfidfVectorizer`, SciPy sparse operations, scikit-learn `LogisticRegression`, and `Ridge` execute on CPU; they do not transfer this work to the RTX 3050. The long runtime is not evidence that CUDA is malfunctioning. A GPU would help only after deliberately changing to GPU-supported feature and estimator implementations, which would add implementation and reproducibility considerations. For this sparse classical baseline, controlling feature size and CPU optimization is the appropriate first step.

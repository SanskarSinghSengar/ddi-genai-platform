"""Generate IEEE-style figures from the verified grouped five-fold OOF run.

All inputs are read-only. Outputs are limited to this script's directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / "research_baselines/final_comparison/runs"
COMPARE = RUNS / "comparison_extension_20261024_04"
TRAIN_CSV = ROOT / "data/raw/train.csv"
MANIFEST = COMPARE / "run_manifest.json"
METRICS = COMPARE / "comparison_metrics.json"
MODELS = [
    ("classical_extratrees", "ExtraTrees", "#555B66"),
    ("fingerprint_logistic", "Fingerprint Logistic Regression", "#4477AA"),
    ("fingerprint_mlp", "Fingerprint MLP", "#228833"),
    ("gatv2_corrected", "GATv2-inspired adaptation", "#CC6677"),
    ("multimodal_gnn_text", "Molecular GNN + Pharmacology (P1)", "#AA4499"),
]
CLASS_NAMES = ["Major", "Minor", "Moderate"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#D9DDE3",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.8,
    "axes.axisbelow": True,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def save_figure(fig, number: str, stem: str):
    fig.savefig(OUT / f"{number}_{stem}.pdf", bbox_inches="tight", metadata={"Title": stem})
    fig.savefig(OUT / f"{number}_{stem}.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def main():
    if OUT.exists() and any(OUT.glob("*.pdf")):
        raise RuntimeError(f"Refusing to overwrite existing figure PDFs in {OUT}")
    manifest = read_json(MANIFEST)
    metrics = read_json(METRICS)
    if manifest.get("status") != "completed" or manifest.get("outer_folds") != 5:
        raise ValueError("Selected comparison run is not a completed five-fold run")
    if manifest.get("dataset_sha256") != hashlib.sha256(TRAIN_CSV.read_bytes()).hexdigest():
        raise ValueError("Training CSV hash does not match the comparison manifest")

    # OOF source arrays. R1 is intentionally not loaded: its prediction file is
    # the same archived P1 OOF artifact and is not a separate model.
    additional = RUNS / "additional_baselines_20261024_05"
    classical_dir = RUNS / "classical_extratrees_benchmark_20261024_08"
    gat_dir = RUNS / "gatv2_corrected_grouped5_seed42_benchmark_20261024_08"
    p1_dir = RUNS / "existing_multimodal_20261020_01"
    npz = lambda p: np.load(p, allow_pickle=False)
    p1 = npz(p1_dir / "oof_predictions.npz")
    mlp = npz(additional / "fingerprint_mlp_oof.npz")
    logistic = npz(additional / "fingerprint_logistic_oof.npz")
    et = npz(classical_dir / "oof_predictions.npz")
    p1_fold = p1["fold"]
    n = len(p1_fold)
    expected_rows = np.arange(n)
    if n != manifest.get("rows", 15284):
        raise ValueError("P1 OOF row count does not match the run manifest")

    # Confirm row identity and fold alignment in the data and each OOF source.
    with TRAIN_CSV.open("r", newline="", encoding="utf-8") as f:
        train = list(csv.DictReader(f))
    pair_ids = np.asarray([r["Pair_ID"] for r in train])
    if not np.array_equal(pair_ids, p1["pair_ids"].astype(str)):
        raise ValueError("P1 Pair_ID order differs from train.csv")
    aligned = {"classical_extratrees": et, "fingerprint_logistic": logistic, "fingerprint_mlp": mlp}
    for name, z in aligned.items():
        if not np.array_equal(z["row_index"], expected_rows) or not np.array_equal(z["fold"], p1_fold):
            raise ValueError(f"{name} OOF indices/folds do not match P1")

    gat = {"severity_prob": np.full((n, 3), np.nan, np.float32),
           "binary_prob": np.full((n, 50), np.nan, np.float32),
           "prr_pred": np.full((n, 50), np.nan, np.float32)}
    for fold in range(5):
        z = npz(gat_dir / f"fold_{fold}" / "validation_predictions.npz")
        ids = z["row_index"]
        if len(ids) != int((p1_fold == fold).sum()) or not np.array_equal(p1_fold[ids], np.full(len(ids), fold)):
            raise ValueError(f"GATv2 fold {fold} rows do not match the common split")
        for key in gat:
            gat[key][ids] = z[key]
    if not all(np.isfinite(v).all() for v in gat.values()):
        raise ValueError("GATv2 OOF predictions are incomplete or non-finite")

    model_probs = {
        "classical_extratrees": et["severity_prob"],
        "fingerprint_logistic": logistic["severity_prob"],
        "fingerprint_mlp": mlp["severity_prob"],
        "gatv2_corrected": gat["severity_prob"],
    }
    # P1 stores probabilities in a different class-column order; remap by name.
    p1_classes = p1["severity_class_names"].astype(str).tolist()
    p1_map = {name: i for i, name in enumerate(p1_classes)}
    model_probs["multimodal_gnn_text"] = p1["severity_probabilities"][:, [p1_map[x] for x in CLASS_NAMES]]
    if not np.array_equal(p1["fold"], p1_fold):
        raise ValueError("P1 fold vector mismatch")

    labels = np.asarray([r["Severity"] for r in train], dtype=str)
    if set(labels) != set(CLASS_NAMES):
        raise ValueError(f"Unexpected severity label set: {set(labels)}")
    p1_target_labels = p1["severity_class_names"].astype(str)[p1["severity_target"]]
    if not np.array_equal(labels, p1_target_labels):
        raise ValueError("P1 OOF severity targets do not match train.csv label order")
    labels_numeric = np.asarray([CLASS_NAMES.index(x) for x in labels])
    counts = np.bincount(labels_numeric, minlength=3)
    supports = {name: int(counts[i]) for i, name in enumerate(CLASS_NAMES)}

    # Verify every saved pooled severity confusion matrix from actual OOF arrays.
    confusions = {}
    for key, _, _ in MODELS:
        pred = model_probs[key].argmax(axis=1)
        cm = np.zeros((3, 3), dtype=np.int64)
        np.add.at(cm, (labels_numeric, pred), 1)
        saved = np.asarray(metrics["models"][key]["pooled_oof"]["severity"]
                           ["confusion_matrix_true_rows_predicted_columns"], dtype=np.int64)
        if not np.array_equal(cm, saved):
            raise ValueError(f"Recomputed OOF confusion matrix differs from saved metrics for {key}")
        confusions[key] = cm

    # PRR label values and mask must agree with the original training table and OOF archive.
    prr_cols = p1["prr_target_columns"].astype(str).tolist()
    prr_actual = np.asarray([[float(row[c] or 0.0) for c in prr_cols] for row in train], dtype=np.float32)
    prr_mask = np.isfinite(prr_actual) & (prr_actual > 0)
    if not np.array_equal(prr_actual, p1["prr_targets"]) or not np.array_equal(prr_mask, p1["prr_mask"]):
        raise ValueError("PRR labels/mask in OOF archive differ from train.csv")
    mlp_prr = mlp["prr_pred"]
    actual_values = prr_actual[prr_mask].astype(np.float64)
    predicted_values = mlp_prr[prr_mask].astype(np.float64)
    residual_values = predicted_values - actual_values
    mlp_prr_metrics = metrics["models"]["fingerprint_mlp"]["pooled_oof"]["prr"]
    computed_rmse = float(np.sqrt(np.mean(residual_values ** 2)))
    computed_mae = float(np.mean(np.abs(residual_values)))
    if len(actual_values) != mlp_prr_metrics["valid_positive_entries"]:
        raise ValueError("MLP PRR evaluated target count differs from saved metrics")
    if not np.isclose(computed_rmse, mlp_prr_metrics["masked_rmse"], rtol=1e-5) or not np.isclose(computed_mae, mlp_prr_metrics["masked_mae"], rtol=1e-5):
        raise ValueError("MLP PRR metrics recomputed from predictions do not match saved metrics")

    # 1. Training severity distribution.
    dist_rows = []
    for i, name in enumerate(CLASS_NAMES):
        dist_rows.append([name, int(counts[i]), float(counts[i] / n), n])
    write_csv(OUT / "01_severity_class_distribution.csv",
              ["severity_class", "count", "fraction_of_training_rows", "training_rows"], dist_rows)
    fig, ax = plt.subplots(figsize=(3.45, 2.55), constrained_layout=True)
    colors = ["#4477AA", "#CC6677", "#228833"]
    bars = ax.bar(CLASS_NAMES, counts, color=colors, edgecolor="white", linewidth=0.7)
    ax.set_ylabel("Training rows")
    ax.set_title("Severity class distribution")
    ax.set_ylim(0, max(counts) * 1.18)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*.018,
                f"{count:,} ({count/n:.1%})", ha="center", va="bottom", fontsize=7)
    ax.text(.01, -.24, "All training rows; same rows appear once in seed-42 grouped 5-fold OOF.",
            transform=ax.transAxes, fontsize=6.5, va="top")
    save_figure(fig, "01", "training_severity_distribution")

    # 2–3. MLP confusion matrices; labels in figures are actual rows / predicted columns.
    mlp_cm = confusions["fingerprint_mlp"]
    normalized = mlp_cm / mlp_cm.sum(axis=1, keepdims=True)
    write_csv(OUT / "02_03_fingerprint_mlp_confusion_matrices.csv",
              ["matrix", "actual_class", "predicted_class", "value", "actual_support"],
              [[kind, CLASS_NAMES[i], CLASS_NAMES[k], float(matrix[i, k]), int(mlp_cm[i].sum())]
               for kind, matrix in (("raw_count", mlp_cm), ("row_normalized", normalized))
               for i in range(3) for k in range(3)])
    tick_labels = [f"{name}\n(n={supports[name]:,})" for name in CLASS_NAMES]
    for number, stem, matrix, fmt, vmin, vmax, cbar_label in [
        ("02", "fingerprint_mlp_confusion_raw", mlp_cm, "d", 0, int(mlp_cm.max()), "Rows"),
        ("03", "fingerprint_mlp_confusion_normalized", normalized, ".2f", 0, 1, "Fraction of actual class"),
    ]:
        fig, ax = plt.subplots(figsize=(3.5, 3.05), constrained_layout=True)
        im = ax.imshow(matrix, cmap="Blues", vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_xticks(range(3), tick_labels)
        ax.set_yticks(range(3), tick_labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Fingerprint MLP confusion matrix\nSeed-42 grouped five-fold OOF")
        mid = (vmax + vmin) / 2
        for i in range(3):
            for k in range(3):
                val = matrix[i, k]
                ax.text(k, i, format(int(val) if fmt == "d" else float(val), fmt),
                        ha="center", va="center", fontsize=7,
                        color="white" if val > mid else "#1A1A1A")
        cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
        cb.set_label(cbar_label)
        save_figure(fig, number, stem)

    # Save common metric data and plots 4–7.
    metric_rows = []
    for key, label, color in MODELS:
        pooled = metrics["models"][key]["pooled_oof"]
        sev, binary = pooled["severity"], pooled["binary"]
        metric_rows.append({"key": key, "label": label, "color": color,
                            "severity_macro_f1": float(sev["macro_f1"]),
                            "severity_accuracy": float(sev["accuracy"]),
                            "side_effect_micro_precision": float(binary["micro_precision"]),
                            "side_effect_micro_recall": float(binary["micro_recall"]),
                            "side_effect_micro_f1": float(binary["micro_f1"]),
                            "side_effect_macro_f1": float(binary["macro_f1"])})
    write_csv(OUT / "04_07_pooled_model_comparison.csv",
              list(metric_rows[0].keys())[:-1] + ["side_effect_macro_f1"],
              [[r[k] for k in list(metric_rows[0].keys())[:-1] + ["side_effect_macro_f1"]] for r in metric_rows])
    x = np.arange(len(MODELS))
    model_labels = [m[1] for m in MODELS]
    model_colors = [m[2] for m in MODELS]
    short_labels = ["ExtraTrees", "Fingerprint\nLogistic", "Fingerprint\nMLP", "GATv2-inspired", "GNN + Pharm.\n(P1)"]

    for number, stem, field, ylabel, title in [
        ("04", "severity_macro_f1_comparison", "severity_macro_f1", "Severity macro-F1", "Severity macro-F1 by model"),
        ("05", "severity_accuracy_comparison", "severity_accuracy", "Severity accuracy", "Severity accuracy by model"),
        ("07", "side_effect_macro_f1_comparison", "side_effect_macro_f1", "Side-effect macro-F1", "Side-effect macro-F1 by model"),
    ]:
        vals = [r[field] for r in metric_rows]
        fig, ax = plt.subplots(figsize=(6.9, 2.7), constrained_layout=True)
        bars = ax.bar(x, vals, color=model_colors, edgecolor="white", linewidth=.6)
        ax.set_xticks(x, short_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title + " — common grouped five-fold OOF")
        ax.set_ylim(0, min(1.0, max(vals) * 1.20))
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, val+.012, f"{val:.4f}", ha="center", fontsize=7)
        ax.grid(axis="x", visible=False)
        save_figure(fig, number, stem)

    fig, ax = plt.subplots(figsize=(6.9, 2.8), constrained_layout=True)
    width = .24
    series = [("side_effect_micro_precision", "Micro-precision", "#4477AA"),
              ("side_effect_micro_recall", "Micro-recall", "#EE6677"),
              ("side_effect_micro_f1", "Micro-F1", "#228833")]
    for i, (field, label, color) in enumerate(series):
        vals = [r[field] for r in metric_rows]
        bars = ax.bar(x + (i-1)*width, vals, width, label=label, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+.012, f"{v:.3f}", ha="center", fontsize=6.5, rotation=0)
    ax.set_xticks(x, short_labels)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_title("Side-effect prediction at probability threshold 0.5 — common OOF")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0), frameon=False)
    ax.grid(axis="x", visible=False)
    save_figure(fig, "06", "side_effect_micro_metrics_comparison")

    # 8–9. Fingerprint MLP PRR OOF targets and predictions on saved positive mask.
    point_rows = []
    for row, target in zip(*np.nonzero(prr_mask)):
        point_rows.append([int(row), pair_ids[row], int(p1_fold[row]), prr_cols[target],
                           float(prr_actual[row, target]), float(mlp_prr[row, target]),
                           float(mlp_prr[row, target] - prr_actual[row, target])])
    prr_csv = OUT / "08_09_fingerprint_mlp_prr_oof_points.csv"
    write_csv(prr_csv, ["row_index", "Pair_ID", "fold", "PRR_target", "actual_PRR",
                        "predicted_PRR", "residual_predicted_minus_actual"], point_rows)
    fig, ax = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)
    ax.scatter(actual_values, predicted_values, s=3, alpha=.12, color="#4477AA",
               linewidths=0, rasterized=True)
    upper = max(float(actual_values.max()), float(predicted_values.max()))
    ax.plot([0, upper], [0, upper], linestyle="--", color="#AA4499", linewidth=1,
            label="y = x reference")
    ax.set_xlim(left=0, right=upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("Actual PRR")
    ax.set_ylabel("Predicted PRR")
    ax.set_title(f"Fingerprint MLP PRR OOF\nPositive observed targets (n={len(actual_values):,})")
    ax.legend(frameon=False, loc="upper left")
    save_figure(fig, "08", "fingerprint_mlp_prr_actual_vs_predicted")

    fig, ax = plt.subplots(figsize=(3.5, 2.65), constrained_layout=True)
    ax.hist(residual_values, bins=60, color="#4477AA", edgecolor="white", linewidth=.35)
    ax.axvline(0, color="#AA4499", linestyle="--", linewidth=1, label="Zero residual")
    ax.set_xlabel("Residual (predicted PRR − actual PRR)")
    ax.set_ylabel("Observed cells")
    ax.set_title(f"Fingerprint MLP PRR residuals\nPositive observed OOF targets (n={len(residual_values):,})")
    ax.legend(frameon=False)
    save_figure(fig, "09", "fingerprint_mlp_prr_residual_distribution")

    # 10. Per-fold stability: preserve each fold value and show mean ± sample SD.
    stability_rows = []
    stability_fields = [("severity_macro_f1", "Severity macro-F1", False),
                        ("binary_micro_f1", "Side-effect micro-F1", False),
                        ("prr_masked_rmse", "Masked PRR RMSE", True)]
    for key, label, color in MODELS:
        for fold_entry in metrics["models"][key]["folds"]:
            for field, metric_label, _ in stability_fields:
                stability_rows.append([key, label, color, int(fold_entry["fold"]), metric_label,
                                       float(fold_entry[field])])
    write_csv(OUT / "10_five_fold_stability.csv",
              ["model_key", "model", "color", "fold", "metric", "value"], stability_rows)
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.75), constrained_layout=True)
    for ax, (field, ylabel, lower_is_better) in zip(axes, stability_fields):
        for idx, (key, label, color) in enumerate(MODELS):
            values = np.asarray([r[field] for r in metrics["models"][key]["folds"]], dtype=float)
            jitter = np.linspace(-.11, .11, 5)
            ax.scatter(np.full(5, idx)+jitter, values, s=16, color=color, alpha=.78, zorder=3)
            mean, sd = float(values.mean()), float(values.std(ddof=1))
            ax.errorbar(idx, mean, yerr=sd, fmt="D", color="#111111", ecolor="#111111",
                        capsize=2.5, markersize=3.5, linewidth=.85, zorder=4)
        ax.set_xticks(range(5), ["ET", "Logit", "MLP", "GATv2", "P1"], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
    axes[0].set_title("Higher is better")
    axes[1].set_title("Higher is better")
    axes[2].set_title("Lower is better")
    fig.suptitle("Five-fold values and mean ± sample SD\n(seed-42 grouped pair OOF)")
    save_figure(fig, "10", "five_fold_stability_comparison")

    # 11. Genuine saved ExtraTrees feature-block ablation (severity only).
    ablations = metrics["classical_severity_feature_ablations"]
    ablation_order = [("morgan", "Morgan"), ("maccs", "MACCS"),
                      ("physchem", "Physicochemical"), ("fingerprints", "Morgan + MACCS")]
    ablation_rows = [[key, label, float(ablations[key]["pooled_severity"]["accuracy"]),
                      float(ablations[key]["pooled_severity"]["macro_f1"])]
                     for key, label in ablation_order]
    write_csv(OUT / "11_extratrees_feature_ablation.csv",
              ["feature_subset_key", "feature_subset", "severity_accuracy", "severity_macro_f1"],
              ablation_rows)
    fig, ax = plt.subplots(figsize=(4.5, 2.75), constrained_layout=True)
    xx = np.arange(len(ablation_rows))
    width = .34
    accs = [r[2] for r in ablation_rows]
    f1s = [r[3] for r in ablation_rows]
    bars1 = ax.bar(xx-width/2, accs, width, label="Accuracy", color="#4477AA")
    bars2 = ax.bar(xx+width/2, f1s, width, label="Macro-F1", color="#228833")
    ax.set_xticks(xx, [r[1] for r in ablation_rows], rotation=15, ha="right")
    ax.set_ylabel("Severity score")
    ax.set_ylim(0, 1)
    ax.set_title("ExtraTrees severity feature-subset ablation\nGrouped five-fold OOF")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="x", visible=False)
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.015,
                    f"{bar.get_height():.3f}", ha="center", fontsize=6.5)
    save_figure(fig, "11", "extratrees_feature_subset_ablation")

    # Plain-language README and line-by-line provenance.
    readme = """# DDI paper figures\n\n"""
    descriptions = [
        ("01", "Training severity distribution", "Counts and percentages from all 15,284 labeled training rows. The same rows each occur once in the grouped five-fold OOF evaluation."),
        ("02", "Fingerprint MLP raw confusion matrix", "Raw OOF counts. Rows are Actual; columns are Predicted. Class support is shown on the axes."),
        ("03", "Fingerprint MLP normalized confusion matrix", "Each actual-class row is divided by its observed support; this shows within-class recall distribution."),
        ("04", "Severity macro-F1 comparison", "Pooled OOF macro-F1 across the five matched models."),
        ("05", "Severity accuracy comparison", "Pooled OOF accuracy across the five matched models."),
        ("06", "Side-effect micro metrics", "Pooled micro-precision, micro-recall, and micro-F1 over the 50 adverse-event labels at threshold 0.5."),
        ("07", "Side-effect macro-F1 comparison", "Pooled macro-F1 across labels as recorded by the evaluator."),
        ("08", "Fingerprint MLP PRR actual versus predicted", "OOF prediction against finite positive observed PRR targets only; dashed line is y=x. Values use original PRR units."),
        ("09", "Fingerprint MLP PRR residual distribution", "Residual is predicted minus actual PRR over the same positive observed OOF cells."),
        ("10", "Five-fold stability", "Points show each saved fold value; black diamonds and error bars show the five-fold mean and sample SD. PRR RMSE is lower-is-better."),
        ("11", "ExtraTrees feature-subset ablation", "Saved severity-only feature-block results. This is not a graph/text/pharmacology modality ablation."),
    ]
    for num, name, desc in descriptions:
        readme += f"## Figure {num}: {name}\n\n{desc}\n\n"
    readme += "## Protocol and interpretation\n\n"
    readme += ("All model comparisons use the completed seed-42, five-fold `ddi-pair-fold-v1` split, grouped by unordered raw-SMILES pair, and 15,284 training rows. "
               "OOF means each row is predicted by a model that did not train on that row. No official test results are included. The P1 archived OOF artifact is included once; duplicate R1 is not counted. "
               "These figures do not establish unseen-drug or scaffold generalization, statistical significance, clinical probability, or clinical utility.\n\n")
    readme += "## Data files\n\nEach CSV records the plotted numerical values. `08_09_fingerprint_mlp_prr_oof_points.csv` is shared by Figures 8 and 9. See `figure_provenance.md` for exact source paths, array keys, saved metric fields, and transformations.\n"
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    provenance = f"""# Figure provenance report

## Selected comparison

- Run manifest: `{MANIFEST.relative_to(ROOT).as_posix()}`
- Comparison metrics: `{METRICS.relative_to(ROOT).as_posix()}`
- Dataset: `{TRAIN_CSV.relative_to(ROOT).as_posix()}`; SHA-256 `{manifest['dataset_sha256']}`
- Protocol: seed {manifest['seed']}, {manifest['outer_folds']}-fold grouped OOF; `{metrics['outer_split']}`
- All OOF predictions were checked for row and fold alignment. The five pooled severity confusion matrices were recomputed from actual aligned probability arrays and verified against saved metrics.
- Duplicate archived R1 was excluded; P1 is loaded once from `runs/existing_multimodal_20261020_01/oof_predictions.npz`.

## Source artifacts and plotted values

| Figure | Source artifact(s) and fields | CSV / transformation |
|---|---|---|
| 01 | `data/raw/train.csv`: `Severity`; P1 OOF archive `severity_target`, `severity_class_names` cross-check | `01_severity_class_distribution.csv`; count and fraction of all labeled training rows, classes ordered Major/Minor/Moderate |
| 02–03 | `runs/additional_baselines_20261024_05/fingerprint_mlp_oof.npz`: `severity_prob`; P1 archive: `severity_target`, `severity_class_names`; `comparison_metrics.json`: `models.fingerprint_mlp.pooled_oof.severity.confusion_matrix_true_rows_predicted_columns` | `02_03_fingerprint_mlp_confusion_matrices.csv`; argmax prediction, classes remapped by name to Major/Minor/Moderate; normalized rows divide each actual row by its support |
| 04 | `comparison_metrics.json`: each model's `pooled_oof.severity.macro_f1` | `04_07_pooled_model_comparison.csv`; values pooled over all OOF rows |
| 05 | `comparison_metrics.json`: each model's `pooled_oof.severity.accuracy` | `04_07_pooled_model_comparison.csv`; values pooled over all OOF rows |
| 06 | `comparison_metrics.json`: each model's `pooled_oof.binary.micro_precision`, `micro_recall`, `micro_f1`, `threshold` | `04_07_pooled_model_comparison.csv`; threshold is 0.5; adverse-event labels are not interaction-existence labels |
| 07 | `comparison_metrics.json`: each model's `pooled_oof.binary.macro_f1` | `04_07_pooled_model_comparison.csv`; evaluator's saved pooled macro-F1 |
| 08–09 | MLP `fingerprint_mlp_oof.npz`: `prr_pred`; P1 OOF archive `prr_targets`, `prr_mask`, `pair_ids`, `fold`, `prr_target_columns`; raw train CSV PRR columns cross-checked to archive | `08_09_fingerprint_mlp_prr_oof_points.csv`; only finite positive observed target cells, 164,684 values; residual = prediction − actual; MLP predictions are inverse-transformed to original PRR scale in `train_additional_baselines.py` (`torch.expm1(c * rs + rm)`) |
| 10 | `comparison_metrics.json`: each model's `folds[*].severity_macro_f1`, `binary_micro_f1`, `prr_masked_rmse` | `10_five_fold_stability.csv`; points are exact fold values; mean and sample SD are computed from the five saved fold values |
| 11 | `comparison_metrics.json`: `classical_severity_feature_ablations[*].pooled_severity.accuracy`, `macro_f1` | `11_extratrees_feature_ablation.csv`; genuine saved ExtraTrees severity-only feature-subset comparison |

## Alignment and metric checks

- Train CSV `Pair_ID` order exactly matches P1 OOF `pair_ids`.
- MLP, logistic, ExtraTrees row indices and fold arrays match the P1 grouped fold vector. GATv2 validation predictions cover the correct rows for each of five folds.
- P1 archived PRR targets and mask exactly match raw train CSV values and the finite-positive rule.
- The recomputed MLP PRR RMSE/MAE and valid-target count match `comparison_metrics.json` within floating-point tolerance.
- Confusion matrices in Figures 2–3 are recomputed from OOF probabilities and checked against the saved pooled matrix for each model (the MLP matrix is plotted).
- No test CSV, test labels, checkpoint-generated predictions, or reconstructed metrics are used.
"""
    (OUT / "figure_provenance.md").write_text(provenance, encoding="utf-8")
    captions = [
        ("01_training_severity_distribution", "Severity class distribution across the 15,284 labeled training rows used in the seed-42 grouped five-fold out-of-fold evaluation."),
        ("02_fingerprint_mlp_confusion_raw", "Raw-count confusion matrix for the fingerprint MLP using grouped five-fold OOF predictions. Rows denote actual class and columns predicted class; class support is shown on the axes."),
        ("03_fingerprint_mlp_confusion_normalized", "Row-normalized confusion matrix for the fingerprint MLP using grouped five-fold OOF predictions. Each row is normalized by actual-class support."),
        ("04_severity_macro_f1_comparison", "Pooled severity macro-F1 for five models on the same seed-42 grouped five-fold OOF rows."),
        ("05_severity_accuracy_comparison", "Pooled severity accuracy for five models on the same seed-42 grouped five-fold OOF rows."),
        ("06_side_effect_micro_metrics_comparison", "Pooled micro-precision, micro-recall, and micro-F1 for the 50 adverse-event targets at a fixed probability threshold of 0.5."),
        ("07_side_effect_macro_f1_comparison", "Pooled side-effect macro-F1 across the 50 adverse-event targets for five models on common grouped five-fold OOF rows."),
        ("08_fingerprint_mlp_prr_actual_vs_predicted", "Fingerprint MLP out-of-fold predictions versus actual PRR for the 164,684 finite positive observed targets. The dashed line indicates equality; values are on the original PRR scale."),
        ("09_fingerprint_mlp_prr_residual_distribution", "Distribution of fingerprint MLP PRR residuals (predicted minus actual) for the same finite positive observed OOF targets shown in Fig. 8."),
        ("10_five_fold_stability_comparison", "Per-fold severity macro-F1, side-effect micro-F1, and masked PRR RMSE. Points show individual folds; diamonds and error bars show mean and sample standard deviation across five folds."),
        ("11_extratrees_feature_subset_ablation", "Saved ExtraTrees severity-only feature-subset ablation on the common grouped five-fold OOF split. This comparison is not a modality ablation."),
    ]
    tex = "% Generated from verified grouped five-fold OOF artifacts.\n"
    for stem, caption in captions:
        label = stem.replace("_", ":")
        tex += ("\\begin{figure}[t]\n\\centering\n"
                f"\\includegraphics[width=0.97\\columnwidth]{{figures/{stem}.pdf}}\n"
                f"\\caption{{{caption}}}\n\\label{{fig:{label}}}\n\\end{{figure}}\n\n")
    (OUT / "figure_captions.tex").write_text(tex, encoding="utf-8")
    print(json.dumps({"output": str(OUT), "figures": 11, "pdf_png_pairs": 22,
                      "prr_observations": int(len(actual_values)), "severity_support": supports,
                      "mlp_prr_rmse_recomputed": computed_rmse,
                      "mlp_prr_mae_recomputed": computed_mae}, indent=2))


if __name__ == "__main__":
    main()

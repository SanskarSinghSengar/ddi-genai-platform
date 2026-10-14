from __future__ import annotations

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = PROJECT_ROOT / "artifacts" / "training"


def find_fold_file(fold: int) -> Path:
    """
    Find the validation-metrics JSON for a fold.

    Folds 1-4 use:
        multitask_foldX_best_validation_metrics.json

    Fold 0 was generated before the evaluator filename change and uses:
        multitask_fold0_validation_metrics.json
    """

    standard_path = (
        TRAINING_DIR
        / f"multitask_fold{fold}_best_validation_metrics.json"
    )

    if standard_path.exists():
        return standard_path

    legacy_path = (
        TRAINING_DIR
        / f"multitask_fold{fold}_validation_metrics.json"
    )

    if legacy_path.exists():
        return legacy_path

    raise FileNotFoundError(
        f"Missing Fold {fold} evaluation file.\n"
        f"Checked:\n"
        f"  {standard_path}\n"
        f"  {legacy_path}"
    )


def summary(values: np.ndarray) -> dict[str, float]:
    """Return mean, sample standard deviation, min, and max."""

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def main() -> None:
    fold_results = []

    print("Loading 5-fold multimodal evaluation results...")
    print()

    for fold in range(5):
        path = find_fold_file(fold)

        result = json.loads(
            path.read_text(encoding="utf-8")
        )

        actual_fold = int(result["validation_fold"])

        if actual_fold != fold:
            raise ValueError(
                f"Expected Fold {fold}, but file {path.name} "
                f"contains validation_fold={actual_fold}"
            )

        fold_results.append(result)

        print(
            f"Fold {fold}: "
            f"{path.name} "
            f"({result['validation_rows']} validation rows)"
        )

    print()
    print("All 5 folds loaded successfully.")
    print()

    # ---------------------------------------------------------
    # Extract metrics
    # ---------------------------------------------------------

    severity_macro_f1 = np.array(
        [
            result["severity"]["macro_f1"]
            for result in fold_results
        ],
        dtype=float,
    )

    severity_accuracy = np.array(
        [
            result["severity"]["accuracy"]
            for result in fold_results
        ],
        dtype=float,
    )

    major_f1 = np.array(
        [
            result["severity"]["major_f1"]
            for result in fold_results
        ],
        dtype=float,
    )

    moderate_f1 = np.array(
        [
            result["severity"]["moderate_f1"]
            for result in fold_results
        ],
        dtype=float,
    )

    minor_f1 = np.array(
        [
            result["severity"]["minor_f1"]
            for result in fold_results
        ],
        dtype=float,
    )

    binary_micro_f1 = np.array(
        [
            result["binary_side_effects"]["micro_f1"]
            for result in fold_results
        ],
        dtype=float,
    )

    prr_rmse = np.array(
        [
            result["prr"]["masked_rmse"]
            for result in fold_results
        ],
        dtype=float,
    )

    inverse_prr_rmse = np.array(
        [
            result["prr"]["inverse_masked_rmse"]
            for result in fold_results
        ],
        dtype=float,
    )

    competition_score = np.array(
        [
            result["competition_style_score"]
            for result in fold_results
        ],
        dtype=float,
    )

    # ---------------------------------------------------------
    # Build summary
    # ---------------------------------------------------------

    summary_data = {
        "experiment": "multimodal_multitask_5fold",

        "n_folds": 5,

        "validation_strategy": {
            "type": "grouped_5_fold_cross_validation",
            "grouping": "canonical_unordered_raw_smiles_pair",
            "seed": 42,
            "n_splits": 5,
        },

        "folds": [
            {
                "fold": int(result["validation_fold"]),
                "validation_rows": int(
                    result["validation_rows"]
                ),

                "severity": {
                    "accuracy": float(
                        result["severity"]["accuracy"]
                    ),
                    "macro_f1": float(
                        result["severity"]["macro_f1"]
                    ),
                    "major_f1": float(
                        result["severity"]["major_f1"]
                    ),
                    "moderate_f1": float(
                        result["severity"]["moderate_f1"]
                    ),
                    "minor_f1": float(
                        result["severity"]["minor_f1"]
                    ),
                },

                "binary_side_effects": {
                    "micro_f1": float(
                        result["binary_side_effects"]["micro_f1"]
                    ),
                    "threshold": float(
                        result["binary_side_effects"]["threshold"]
                    ),
                    "valid_target_entries": int(
                        result["binary_side_effects"][
                            "valid_target_entries"
                        ]
                    ),
                },

                "prr": {
                    "masked_rmse": float(
                        result["prr"]["masked_rmse"]
                    ),
                    "inverse_masked_rmse": float(
                        result["prr"]["inverse_masked_rmse"]
                    ),
                    "valid_positive_target_entries": int(
                        result["prr"][
                            "valid_positive_target_entries"
                        ]
                    ),
                },

                "competition_style_score": float(
                    result["competition_style_score"]
                ),
            }
            for result in fold_results
        ],

        "aggregate": {
            "severity_accuracy": summary(
                severity_accuracy
            ),

            "severity_macro_f1": summary(
                severity_macro_f1
            ),

            "major_f1": summary(
                major_f1
            ),

            "moderate_f1": summary(
                moderate_f1
            ),

            "minor_f1": summary(
                minor_f1
            ),

            "binary_micro_f1": summary(
                binary_micro_f1
            ),

            "prr_masked_rmse": summary(
                prr_rmse
            ),

            "inverse_masked_rmse": summary(
                inverse_prr_rmse
            ),

            "competition_style_score": summary(
                competition_score
            ),
        },
    }

    # ---------------------------------------------------------
    # Save summary
    # ---------------------------------------------------------

    output_path = (
        TRAINING_DIR
        / "multitask_5fold_summary.json"
    )

    output_path.write_text(
        json.dumps(
            summary_data,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # Print concise research summary
    # ---------------------------------------------------------

    print("========================================")
    print("MULTIMODAL 5-FOLD SUMMARY")
    print("========================================")
    print()

    print(
        f"Severity Macro F1 : "
        f"{np.mean(severity_macro_f1):.4f} "
        f"+/- {np.std(severity_macro_f1, ddof=1):.4f}"
    )

    print(
        f"Severity Accuracy : "
        f"{np.mean(severity_accuracy):.4f} "
        f"+/- {np.std(severity_accuracy, ddof=1):.4f}"
    )

    print(
        f"Major F1          : "
        f"{np.mean(major_f1):.4f} "
        f"+/- {np.std(major_f1, ddof=1):.4f}"
    )

    print(
        f"Moderate F1       : "
        f"{np.mean(moderate_f1):.4f} "
        f"+/- {np.std(moderate_f1, ddof=1):.4f}"
    )

    print(
        f"Minor F1          : "
        f"{np.mean(minor_f1):.4f} "
        f"+/- {np.std(minor_f1, ddof=1):.4f}"
    )

    print(
        f"Binary Micro F1   : "
        f"{np.mean(binary_micro_f1):.4f} "
        f"+/- {np.std(binary_micro_f1, ddof=1):.4f}"
    )

    print(
        f"PRR RMSE          : "
        f"{np.mean(prr_rmse):.4f} "
        f"+/- {np.std(prr_rmse, ddof=1):.4f}"
    )

    print(
        f"Inverse PRR RMSE  : "
        f"{np.mean(inverse_prr_rmse):.4f} "
        f"+/- {np.std(inverse_prr_rmse, ddof=1):.4f}"
    )

    print(
        f"Competition Score : "
        f"{np.mean(competition_score):.4f} "
        f"+/- {np.std(competition_score, ddof=1):.4f}"
    )

    print()
    print("========================================")
    print(f"Saved: {output_path}")
    print("========================================")


if __name__ == "__main__":
    main()
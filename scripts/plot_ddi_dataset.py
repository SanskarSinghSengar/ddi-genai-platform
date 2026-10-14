#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DDI dataset plots.")
    parser.add_argument("--train", required=True, help="Path to train.csv")
    parser.add_argument("--out_dir", default="artifacts/plots")
    args = parser.parse_args()

    train_path = Path(args.train)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(train_path)

    # 1. Severity distribution
    if "Severity" in df.columns:
        counts = df["Severity"].value_counts(dropna=False)
        ax = counts.plot(kind="bar", figsize=(8, 5))
        ax.set_title("DDI Severity Distribution")
        ax.set_xlabel("Severity")
        ax.set_ylabel("Number of rows")
        plt.tight_layout()
        plt.savefig(out_dir / "severity_distribution.png", dpi=300)
        plt.close()

        # 2. Side-effect target prevalence
    # Horizontal + sorted makes all 50 targets readable.

    binary_cols = sorted(
        c for c in df.columns if c.startswith("Target_Binary_")
    )

    if binary_cols:
        prevalence = (
            df[binary_cols]
            .mean(numeric_only=True)
            .sort_values()
            * 100
        )

        labels = [
            c.replace("Target_Binary_", "").replace("_", " ")
            for c in prevalence.index
        ]

        fig, ax = plt.subplots(figsize=(11, 13))

        bars = ax.barh(
            labels,
            prevalence.values,
        )

        ax.set_title(
            "Side-Effect Target Prevalence",
            fontsize=18,
            pad=15,
        )

        ax.set_xlabel(
            "Positive interactions (%)",
            fontsize=11,
        )

        ax.set_ylabel(
            "Side effect",
            fontsize=11,
        )

        ax.set_xlim(
            0,
            max(30, prevalence.max() + 4),
        )

        ax.grid(
            axis="x",
            alpha=0.25,
        )

        ax.set_axisbelow(True)

        # Percentage labels
        for bar, value in zip(
            bars,
            prevalence.values,
        ):
            ax.text(
                value + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                fontsize=8,
            )

        # Cleaner presentation
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()

        plt.savefig(
            out_dir / "binary_target_prevalence.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        # 3. PRR distribution
    # PRR contains a very large concentration at/near zero.
    # For visualization, show the positive PRR values separately.

    prr_cols = sorted(
        c for c in df.columns if c.startswith("Target_PRR_")
    )

    if prr_cols:
        values = df[prr_cols].stack().dropna()

        zero_or_negative = (values <= 0).sum()
        positive_values = values[values > 0]

        zero_pct = 100 * zero_or_negative / len(values)

        # Log transform positive PRR values for readability
        log_values = positive_values.map(
            lambda x: __import__("math").log1p(x)
        )

        ax = log_values.plot(
            kind="hist",
            bins=40,
            figsize=(9, 5),
        )

        ax.set_title(
            f"Positive PRR Distribution (log1p) — {zero_pct:.1f}% at/under 0"
        )
        ax.set_xlabel("log(1 + PRR)")
        ax.set_ylabel("Frequency")

        plt.tight_layout()

        plt.savefig(
            out_dir / "prr_distribution.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

    # 4. Pharmacology missingness
    pharma_cols = [
        c for c in [
            "Indication_A", "Warning_A", "CYP450_Enzymes_A",
            "Indication_B", "Warning_B", "CYP450_Enzymes_B"
        ] if c in df.columns]

    if pharma_cols:
        missing_pct = df[pharma_cols].isna().mean().sort_values(
            ascending=False
        ) * 100
        ax = missing_pct.plot(kind="bar", figsize=(10, 5))
        ax.set_title("Pharmacology Field Missingness")
        ax.set_xlabel("Field")
        ax.set_ylabel("Missing (%)")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(out_dir / "pharmacology_missingness.png", dpi=300)
        plt.close()

    print(f"Plots written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

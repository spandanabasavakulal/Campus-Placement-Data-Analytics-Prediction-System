"""Exploratory Data Analysis (EDA) computations and static chart generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    NUMERICAL_FEATURES,
    POSITIVE_CLASS,
    TARGET_COLUMN,
    detect_outliers_iqr,
    load_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDA_OUTPUT_DIR = PROJECT_ROOT / "assets" / "eda"

sns.set_theme(style="whitegrid", palette="muted")


def compute_categorical_placement_rates(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute placement counts and placement rate (%) for every categorical feature."""
    results: dict[str, pd.DataFrame] = {}
    for col in CATEGORICAL_FEATURES:
        grouped = (
            df.groupby(col, observed=False)[TARGET_COLUMN]
            .agg(
                total="count",
                placed=lambda s: int((s == POSITIVE_CLASS).sum()),
                not_placed=lambda s: int((s != POSITIVE_CLASS).sum()),
            )
            .reset_index()
        )
        grouped["placement_rate_pct"] = (grouped["placed"] / grouped["total"] * 100).round(2)
        results[col] = grouped.sort_values("placement_rate_pct", ascending=False).reset_index(drop=True)
    return results


def compute_numerical_by_status(df: pd.DataFrame) -> pd.DataFrame:
    """Compare mean, median, std, min, and max of numerical features by placement status."""
    rows = []
    for col in NUMERICAL_FEATURES:
        for status_val in ["Placed", "Not Placed"]:
            subset = df.loc[df[TARGET_COLUMN] == status_val, col]
            rows.append(
                {
                    "feature": col,
                    "label": FEATURE_LABELS.get(col, col),
                    "status": status_val,
                    "mean": round(float(subset.mean()), 2),
                    "median": round(float(subset.median()), 2),
                    "std": round(float(subset.std()), 2),
                    "min": round(float(subset.min()), 2),
                    "max": round(float(subset.max()), 2),
                }
            )
    return pd.DataFrame(rows)


def compute_salary_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Analyse salary distribution and outliers strictly among placed students."""
    placed = df[df[TARGET_COLUMN] == POSITIVE_CLASS].copy()
    salaries = placed["salary"].dropna()

    q1 = float(salaries.quantile(0.25))
    q3 = float(salaries.quantile(0.75))
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    outliers = placed[placed["salary"] > upper_bound].sort_values("salary", ascending=False)

    salary_corr = (
        placed[NUMERICAL_FEATURES + ["salary"]]
        .corr(numeric_only=True)["salary"]
        .drop("salary")
        .sort_values(ascending=False)
        .round(3)
        .to_dict()
    )

    by_spec = (
        placed.groupby("specialisation")["salary"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(2)
    )
    by_workex = (
        placed.groupby("workex")["salary"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(2)
    )
    by_gender = (
        placed.groupby("gender")["salary"]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(2)
    )

    return {
        "count": int(len(salaries)),
        "mean": round(float(salaries.mean()), 2),
        "median": round(float(salaries.median()), 2),
        "std": round(float(salaries.std()), 2),
        "skewness": round(float(salaries.skew()), 3),
        "upper_outlier_threshold": round(upper_bound, 2),
        "outlier_count": int(len(outliers)),
        "outliers_df": outliers[
            ["sl_no", "gender", "ssc_p", "hsc_p", "degree_p", "workex", "specialisation", "mba_p", "salary"]
        ]
        if "sl_no" in outliers.columns
        else outliers,
        "salary_correlations": salary_corr,
        "by_specialisation": by_spec,
        "by_workex": by_workex,
        "by_gender": by_gender,
    }


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for numerical features plus binary placement indicator."""
    corr_df = df[NUMERICAL_FEATURES].copy()
    corr_df["is_placed"] = (df[TARGET_COLUMN] == POSITIVE_CLASS).astype(int)
    return corr_df.corr().round(3)


def save_eda_charts(df: pd.DataFrame, output_dir: Path | None = None) -> list[Path]:
    """Generate and save core Seaborn/Matplotlib EDA figures for documentation and reporting."""
    out_dir = output_dir or EDA_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Placement Status Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df[TARGET_COLUMN].value_counts()
    colors = ["#0F766E", "#DC2626"]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.5)
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2,
            f"{int(h)} ({h / len(df) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("Placement Status Distribution (n = 215)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, max(counts.values) * 1.18)
    p1 = out_dir / "01_placement_distribution.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Academic Percentages by Placement Status
    melted = df.melt(
        id_vars=[TARGET_COLUMN],
        value_vars=NUMERICAL_FEATURES,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].map(FEATURE_LABELS)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(
        data=melted,
        x="Metric",
        y="Score",
        hue=TARGET_COLUMN,
        palette={"Placed": "#0F766E", "Not Placed": "#DC2626"},
        ax=ax,
    )
    ax.set_title("Academic & Employability Scores by Placement Status", fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Percentage / Score")
    plt.xticks(rotation=15, ha="right")
    p2 = out_dir / "02_academic_scores_by_status.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Work Experience, Specialization, and Gender vs Placement
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, col, title in zip(
        axes,
        ["workex", "specialisation", "gender"],
        ["Work Experience", "MBA Specialization", "Gender"],
    ):
        ct = pd.crosstab(df[col], df[TARGET_COLUMN], normalize="index") * 100
        ct[["Placed", "Not Placed"]].plot(
            kind="bar",
            stacked=True,
            color=["#0F766E", "#DC2626"],
            ax=ax,
            rot=0,
        )
        ax.set_title(f"Placement Rate by {title}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("")
        ax.legend(title="Status", loc="lower right")
    p3 = out_dir / "03_categorical_placement_rates.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Salary Distribution & Outliers (Placed Students Only)
    placed_sal = df.loc[df[TARGET_COLUMN] == POSITIVE_CLASS, "salary"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(placed_sal / 1000, bins=20, kde=True, color="#0284C7", ax=axes[0])
    axes[0].set_title("Salary Distribution (Placed Students, n=148)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Salary (INR Thousands / Year)")
    axes[0].set_ylabel("Student Count")

    sns.boxplot(x=placed_sal / 1000, color="#0284C7", ax=axes[1])
    axes[1].set_title("Salary Outliers (IQR Method)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Salary (INR Thousands / Year)")
    p4 = out_dir / "04_salary_distribution_outliers.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Correlation Heatmap
    corr = compute_correlation_matrix(df)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Feature & Placement Correlation Matrix", fontsize=12, fontweight="bold")
    p5 = out_dir / "05_correlation_heatmap.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved_paths.append(p5)

    return saved_paths


if __name__ == "__main__":
    data = load_dataset()
    print("=== NUMERICAL FEATURES BY PLACEMENT STATUS ===")
    print(compute_numerical_by_status(data).to_string(index=False))

    print("\n=== CATEGORICAL PLACEMENT RATES ===")
    for feat, table in compute_categorical_placement_rates(data).items():
        print(f"\n-- {feat} --")
        print(table.to_string(index=False))

    sal_info = compute_salary_analysis(data)
    print("\n=== SALARY ANALYSIS (PLACED ONLY) ===")
    print(
        f"Count: {sal_info['count']}, Mean: {sal_info['mean']:,.2f}, "
        f"Median: {sal_info['median']:,.2f}, Std: {sal_info['std']:,.2f}, "
        f"Skewness: {sal_info['skewness']}"
    )
    print(
        f"Upper IQR Threshold: {sal_info['upper_outlier_threshold']:,.2f}, "
        f"Outliers: {sal_info['outlier_count']}"
    )
    print("Correlations with Salary:", sal_info["salary_correlations"])

    print("\n=== CORRELATION WITH PLACEMENT (is_placed) ===")
    corr_mat = compute_correlation_matrix(data)
    print(corr_mat["is_placed"].sort_values(ascending=False))

    charts = save_eda_charts(data)
    print(f"\nSaved {len(charts)} EDA charts to {EDA_OUTPUT_DIR}")

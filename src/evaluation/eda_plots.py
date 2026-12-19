"""EDA visualization generator for VinoSense AI."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.dataset_audit import EXPECTED_FEATURES, TARGET_COLUMN, load_wine_csv
from src.data.eda_analysis import analyze_duplicates, analyze_outliers_iqr

sns.set_theme(style="whitegrid", context="notebook")
RED_COLOR = "#8B1E3F"
WHITE_COLOR = "#D4A373"


def plot_quality_distribution(df: pd.DataFrame, title: str, color: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    bars = ax.bar(counts.index.astype(str), counts.values, color=color, edgecolor="black", alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(counts.values) * 0.015, f"{int(h)}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Quality Score")
    ax.set_ylabel("Number of Samples")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_red_vs_white_quality(red_df: pd.DataFrame, white_df: pd.DataFrame, out_path: Path) -> None:
    red_pct = red_df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100
    white_pct = white_df[TARGET_COLUMN].value_counts(normalize=True).sort_index() * 100
    comp = pd.DataFrame({"Red Wine (%)": red_pct, "White Wine (%)": white_pct}).fillna(0)

    fig, ax = plt.subplots(figsize=(9, 5))
    comp.plot(kind="bar", ax=ax, color=[RED_COLOR, WHITE_COLOR], edgecolor="black", alpha=0.85)
    ax.set_title("Red vs. White Wine Quality Distribution (%)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Quality Score")
    ax.set_ylabel("Percentage of Samples (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Wine Type")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_feature_distributions(red_df: pd.DataFrame, white_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(4, 3, figsize=(15, 14))
    axes = axes.flatten()
    for idx, col in enumerate(EXPECTED_FEATURES):
        ax = axes[idx]
        sns.histplot(red_df[col], ax=ax, color=RED_COLOR, label="Red", kde=True, stat="density", alpha=0.45)
        sns.histplot(white_df[col], ax=ax, color=WHITE_COLOR, label="White", kde=True, stat="density", alpha=0.45)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        if idx == 0:
            ax.legend()
    axes[-1].axis("off")
    fig.suptitle("Physicochemical Feature Distributions: Red vs. White Wine", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_boxplots(red_df: pd.DataFrame, white_df: pd.DataFrame, out_path: Path) -> None:
    combined = pd.concat(
        [red_df.assign(wine_type="Red"), white_df.assign(wine_type="White")],
        ignore_index=True,
    )
    fig, axes = plt.subplots(4, 3, figsize=(15, 14))
    axes = axes.flatten()
    for idx, col in enumerate(EXPECTED_FEATURES):
        ax = axes[idx]
        sns.boxplot(data=combined, x="wine_type", y=col, hue="wine_type", palette={"Red": RED_COLOR, "White": WHITE_COLOR}, legend=False, ax=ax)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
    axes[-1].axis("off")
    fig.suptitle("Feature Box Plots & Outliers: Red vs. White Wine", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, title: str, out_path: Path) -> None:
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5, ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_features_vs_quality(red_df: pd.DataFrame, white_df: pd.DataFrame, out_path: Path) -> None:
    key_features = ["alcohol", "volatile acidity", "sulphates", "density", "residual sugar", "fixed acidity"]
    combined = pd.concat(
        [red_df.assign(wine_type="Red"), white_df.assign(wine_type="White")],
        ignore_index=True,
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()
    for idx, col in enumerate(key_features):
        ax = axes[idx]
        sns.boxplot(data=combined, x=TARGET_COLUMN, y=col, hue="wine_type", palette={"Red": RED_COLOR, "White": WHITE_COLOR}, ax=ax)
        ax.set_title(f"{col} vs. Quality", fontsize=11, fontweight="bold")
        if idx != 0:
            ax.get_legend().remove()
    fig.suptitle("Key Physicochemical Features vs. Wine Quality", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_duplicate_analysis(red_df: pd.DataFrame, white_df: pd.DataFrame, out_path: Path) -> None:
    red_dup = analyze_duplicates(red_df, "Red")
    white_dup = analyze_duplicates(white_df, "White")
    labels = ["Red Wine", "White Wine"]
    unique_counts = [
        red_dup["total_rows"] - red_dup["exact_duplicate_rows"],
        white_dup["total_rows"] - white_dup["exact_duplicate_rows"],
    ]
    dup_counts = [red_dup["exact_duplicate_rows"], white_dup["exact_duplicate_rows"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, unique_counts, label="Unique Rows", color="#457B9D", edgecolor="black")
    ax.bar(labels, dup_counts, bottom=unique_counts, label="Exact Duplicate Rows", color="#E63946", edgecolor="black")
    ax.set_title("Duplicate vs. Unique Records by Wine Type", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Rows")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_outlier_analysis(red_df: pd.DataFrame, white_df: pd.DataFrame, out_path: Path) -> None:
    red_out = analyze_outliers_iqr(red_df, "Red")["features"]
    white_out = analyze_outliers_iqr(white_df, "White")["features"]
    df_out = pd.DataFrame({
        "Red Wine (%)": {k: v["outlier_percentage"] for k, v in red_out.items()},
        "White Wine (%)": {k: v["outlier_percentage"] for k, v in white_out.items()},
    })

    fig, ax = plt.subplots(figsize=(11, 6))
    df_out.plot(kind="barh", ax=ax, color=[RED_COLOR, WHITE_COLOR], edgecolor="black", alpha=0.85)
    ax.set_title("IQR Outlier Percentage by Feature", fontsize=13, fontweight="bold")
    ax.set_xlabel("Outlier Percentage (%)")
    ax.legend(title="Wine Type")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_all_eda_plots(raw_dir: Path, out_dir: Path) -> list[Path]:
    """Generate all Phase 3 EDA visualizations and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    red_df = load_wine_csv(raw_dir / "winequality-red.csv")
    white_df = load_wine_csv(raw_dir / "winequality-white.csv")

    outputs = [
        out_dir / "red_quality_distribution.png",
        out_dir / "white_quality_distribution.png",
        out_dir / "red_vs_white_quality_comparison.png",
        out_dir / "feature_distributions_red_vs_white.png",
        out_dir / "feature_boxplots_red_vs_white.png",
        out_dir / "red_correlation_heatmap.png",
        out_dir / "white_correlation_heatmap.png",
        out_dir / "feature_vs_quality_comparison.png",
        out_dir / "duplicate_analysis.png",
        out_dir / "outlier_analysis.png",
    ]

    plot_quality_distribution(red_df, "Red Wine Quality Distribution", RED_COLOR, outputs[0])
    plot_quality_distribution(white_df, "White Wine Quality Distribution", WHITE_COLOR, outputs[1])
    plot_red_vs_white_quality(red_df, white_df, outputs[2])
    plot_feature_distributions(red_df, white_df, outputs[3])
    plot_feature_boxplots(red_df, white_df, outputs[4])
    plot_correlation_heatmap(red_df, "Red Wine Feature Correlation Heatmap", outputs[5])
    plot_correlation_heatmap(white_df, "White Wine Feature Correlation Heatmap", outputs[6])
    plot_features_vs_quality(red_df, white_df, outputs[7])
    plot_duplicate_analysis(red_df, white_df, outputs[8])
    plot_outlier_analysis(red_df, white_df, outputs[9])

    return outputs


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    generated = generate_all_eda_plots(
        project_root / "data" / "raw",
        project_root / "visualizations" / "eda",
    )
    print(f"Generated {len(generated)} EDA charts.")

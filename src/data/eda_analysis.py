"""Exploratory Data Analysis (EDA) module for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset_audit import EXPECTED_FEATURES, TARGET_COLUMN, load_wine_csv


def compute_dataset_overview(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Compute shape, memory usage, dtypes, and descriptive statistics."""
    desc = df.describe().to_dict()
    skewness = {col: float(df[col].skew()) for col in EXPECTED_FEATURES}
    return {
        "name": name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "descriptive_stats": desc,
        "skewness": skewness,
    }


def analyze_quality_distribution(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Analyze target quality distribution and summary statistics."""
    q = df[TARGET_COLUMN]
    counts = {str(k): int(v) for k, v in q.value_counts().sort_index().items()}
    pcts = {
        str(k): round(float(v / len(q) * 100), 2)
        for k, v in q.value_counts().sort_index().items()
    }
    return {
        "name": name,
        "mean": round(float(q.mean()), 4),
        "median": float(q.median()),
        "std": round(float(q.std()), 4),
        "min": int(q.min()),
        "max": int(q.max()),
        "counts": counts,
        "percentages": pcts,
    }


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix for all numeric columns."""
    return df.corr(numeric_only=True)


def analyze_duplicates(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Investigate exact duplicate rows without modifying the dataset."""
    total_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    dup_pct = round(float(exact_dups / total_rows * 100), 2)

    # Check if identical feature vectors ever have conflicting quality labels
    feature_dups = df[df.duplicated(subset=EXPECTED_FEATURES, keep=False)]
    conflicting_groups = 0
    if not feature_dups.empty:
        grouped = feature_dups.groupby(EXPECTED_FEATURES)[TARGET_COLUMN].nunique()
        conflicting_groups = int((grouped > 1).sum())

    return {
        "name": name,
        "total_rows": total_rows,
        "exact_duplicate_rows": exact_dups,
        "duplicate_percentage": dup_pct,
        "conflicting_feature_groups": conflicting_groups,
    }


def analyze_outliers_iqr(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Identify potential outliers using the 1.5 * IQR rule."""
    results: dict[str, Any] = {}
    for col in EXPECTED_FEATURES:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        count = int(mask.sum())
        results[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outlier_count": count,
            "outlier_percentage": round(float(count / len(df) * 100), 2),
        }
    return {"name": name, "features": results}


def run_eda_pipeline(raw_dir: Path, summary_dir: Path) -> dict[str, Any]:
    """Run full Phase 3 EDA and save structured JSON/CSV summaries."""
    summary_dir.mkdir(parents=True, exist_ok=True)

    red_df = load_wine_csv(raw_dir / "winequality-red.csv")
    white_df = load_wine_csv(raw_dir / "winequality-white.csv")

    red_corr = compute_correlation_matrix(red_df)
    white_corr = compute_correlation_matrix(white_df)

    red_corr.to_csv(summary_dir / "red_correlation_matrix.csv")
    white_corr.to_csv(summary_dir / "white_correlation_matrix.csv")

    eda_summary: dict[str, Any] = {
        "overview": {
            "red": compute_dataset_overview(red_df, "red_wine"),
            "white": compute_dataset_overview(white_df, "white_wine"),
        },
        "quality_analysis": {
            "red": analyze_quality_distribution(red_df, "red_wine"),
            "white": analyze_quality_distribution(white_df, "white_wine"),
        },
        "duplicates": {
            "red": analyze_duplicates(red_df, "red_wine"),
            "white": analyze_duplicates(white_df, "white_wine"),
        },
        "outliers_iqr": {
            "red": analyze_outliers_iqr(red_df, "red_wine"),
            "white": analyze_outliers_iqr(white_df, "white_wine"),
        },
        "top_quality_correlations": {
            "red": {
                k: round(float(v), 4)
                for k, v in red_corr[TARGET_COLUMN]
                .drop(TARGET_COLUMN)
                .sort_values(key=np.abs, ascending=False)
                .items()
            },
            "white": {
                k: round(float(v), 4)
                for k, v in white_corr[TARGET_COLUMN]
                .drop(TARGET_COLUMN)
                .sort_values(key=np.abs, ascending=False)
                .items()
            },
        },
    }

    with (summary_dir / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return eda_summary


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    summary = run_eda_pipeline(
        project_root / "data" / "raw",
        project_root / "reports" / "eda_summaries",
    )
    print(json.dumps(summary["quality_analysis"], indent=2))
    print(json.dumps(summary["duplicates"], indent=2))

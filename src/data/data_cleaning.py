"""Data cleaning and preprocessing preparation for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset_audit import EXPECTED_FEATURES, TARGET_COLUMN, load_wine_csv


def validate_schema_and_values(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Validate column types, missing/infinite values, and physical/target bounds."""
    missing_total = int(df.isna().sum().sum())
    numeric_df = df.select_dtypes(include=[np.number])
    inf_total = int(np.isinf(numeric_df.to_numpy()).sum())

    # Check for impossible negative values in physicochemical features
    negative_counts = {
        col: int((df[col] < 0).sum())
        for col in EXPECTED_FEATURES
        if (df[col] < 0).any()
    }

    q_min = int(df[TARGET_COLUMN].min())
    q_max = int(df[TARGET_COLUMN].max())
    valid_target_range = (0 <= q_min) and (q_max <= 10)
    target_is_int = pd.api.types.is_integer_dtype(df[TARGET_COLUMN])

    if missing_total > 0 or inf_total > 0 or negative_counts or not valid_target_range or not target_is_int:
        raise ValueError(
            f"Validation failed for {name}: missing={missing_total}, inf={inf_total}, "
            f"negatives={negative_counts}, valid_target={valid_target_range}, target_int={target_is_int}"
        )

    return {
        "name": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": missing_total,
        "infinite_values": inf_total,
        "negative_feature_values": negative_counts,
        "target_min": q_min,
        "target_max": q_max,
        "target_dtype": str(df[TARGET_COLUMN].dtype),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
    }


def clean_single_dataset(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean a copy of a wine dataset by removing exact full-row duplicates."""
    cleaned = df.copy()
    raw_rows = int(len(cleaned))
    exact_dups = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned_rows = int(len(cleaned))

    # Ensure target remains int64
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype("int64")

    summary = {
        "name": name,
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_dups,
        "duplicate_percentage": round(float(exact_dups / raw_rows * 100), 2),
        "cleaned_rows": cleaned_rows,
        "outliers_removed": 0,
        "missing_values_after_cleaning": int(cleaned.isna().sum().sum()),
    }
    return cleaned, summary


def build_combined_dataset(
    red_df: pd.DataFrame, white_df: pd.DataFrame
) -> pd.DataFrame:
    """Combine red and white datasets with a wine_type column."""
    red_copy = red_df.copy()
    white_copy = white_df.copy()
    red_copy["wine_type"] = "red"
    white_copy["wine_type"] = "white"
    return pd.concat([red_copy, white_copy], ignore_index=True)


def run_cleaning_pipeline(
    raw_dir: Path,
    processed_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:
    """Execute Phase 4 cleaning pipeline and save processed datasets and metadata."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    red_raw = load_wine_csv(raw_dir / "winequality-red.csv")
    white_raw = load_wine_csv(raw_dir / "winequality-white.csv")

    red_val = validate_schema_and_values(red_raw, "red_wine_raw")
    white_val = validate_schema_and_values(white_raw, "white_wine_raw")

    red_clean, red_clean_summary = clean_single_dataset(red_raw, "red_wine")
    white_clean, white_clean_summary = clean_single_dataset(white_raw, "white_wine")

    combined_clean = build_combined_dataset(red_clean, white_clean)
    combined_retained = build_combined_dataset(red_raw, white_raw)

    red_out = processed_dir / "winequality_red_cleaned.csv"
    white_out = processed_dir / "winequality_white_cleaned.csv"
    combined_out = processed_dir / "winequality_combined_cleaned.csv"
    retained_out = processed_dir / "winequality_combined_retained_duplicates.csv"

    red_clean.to_csv(red_out, index=False)
    white_clean.to_csv(white_out, index=False)
    combined_clean.to_csv(combined_out, index=False)
    combined_retained.to_csv(retained_out, index=False)

    row_comparison = pd.DataFrame([
        {
            "dataset": "red_wine",
            "raw_rows": red_clean_summary["raw_rows"],
            "duplicates_removed": red_clean_summary["exact_duplicates_removed"],
            "cleaned_rows": red_clean_summary["cleaned_rows"],
        },
        {
            "dataset": "white_wine",
            "raw_rows": white_clean_summary["raw_rows"],
            "duplicates_removed": white_clean_summary["exact_duplicates_removed"],
            "cleaned_rows": white_clean_summary["cleaned_rows"],
        },
        {
            "dataset": "combined_cleaned",
            "raw_rows": red_clean_summary["raw_rows"] + white_clean_summary["raw_rows"],
            "duplicates_removed": red_clean_summary["exact_duplicates_removed"] + white_clean_summary["exact_duplicates_removed"],
            "cleaned_rows": int(len(combined_clean)),
        },
        {
            "dataset": "combined_retained_duplicates",
            "raw_rows": int(len(combined_retained)),
            "duplicates_removed": 0,
            "cleaned_rows": int(len(combined_retained)),
        },
    ])
    row_comparison.to_csv(report_dir / "row_count_comparison.csv", index=False)

    cleaning_summary = {
        "red_wine": red_clean_summary,
        "white_wine": white_clean_summary,
        "combined_cleaned_rows": int(len(combined_clean)),
        "combined_retained_duplicates_rows": int(len(combined_retained)),
        "duplicate_policy": "Exact full-row duplicates removed in primary cleaned datasets to prevent train/test data leakage; retained-duplicates comparison dataset preserved.",
        "outlier_policy": "All statistical outliers retained as valid physicochemical observations.",
    }
    with (report_dir / "cleaning_summary.json").open("w", encoding="utf-8") as f:
        json.dump(cleaning_summary, f, indent=2)

    data_quality_report = {
        "raw_validation": {"red_wine": red_val, "white_wine": white_val},
        "processed_files": {
            "red_cleaned": str(red_out),
            "white_cleaned": str(white_out),
            "combined_cleaned": str(combined_out),
            "combined_retained_duplicates": str(retained_out),
        },
        "status": "PASS",
    }
    with (report_dir / "data_quality_report.json").open("w", encoding="utf-8") as f:
        json.dump(data_quality_report, f, indent=2)

    preprocessing_metadata = {
        "target_column": TARGET_COLUMN,
        "target_dtype": "int64",
        "feature_columns": EXPECTED_FEATURES,
        "wine_type_values": ["red", "white"],
        "scaling_required_for_trees": False,
        "leakage_prevention": "Any future fitted transformations must be fit only on training folds via scikit-learn Pipelines.",
    }
    with (report_dir / "preprocessing_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(preprocessing_metadata, f, indent=2)

    return cleaning_summary


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    result = run_cleaning_pipeline(
        project_root / "data" / "raw",
        project_root / "data" / "processed",
        project_root / "reports" / "preprocessing",
    )
    print(json.dumps(result, indent=2))

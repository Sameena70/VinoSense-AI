"""Dataset audit utilities for the VinoSense AI UCI Wine Quality dataset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
TARGET_COLUMN = "quality"
EXPECTED_COLUMNS = EXPECTED_FEATURES + [TARGET_COLUMN]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA256 checksum of a file."""
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found for checksum calculation: {file_path}")
    sha256 = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_wine_csv(file_path: Path, delimiter: str = ";") -> pd.DataFrame:
    """Load a UCI Wine Quality CSV file and validate its basic structure."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    try:
        df = pd.read_csv(file_path, sep=delimiter, encoding="utf-8")
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file {file_path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset file is empty: {file_path}")
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in {file_path.name}: {list(df.columns)}. "
            f"Expected: {EXPECTED_COLUMNS}"
        )
    return df


def audit_single_dataset(file_path: Path, name: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run all Phase 2 validation checks on a single wine dataset."""
    df = load_wine_csv(file_path)

    numeric_df = df.select_dtypes(include=[np.number])
    non_numeric_cols = [c for c in df.columns if c not in numeric_df.columns]
    inf_counts = {
        col: int(np.isinf(numeric_df[col]).sum()) for col in numeric_df.columns
    }
    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    feature_ranges = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
        }
        for col in EXPECTED_FEATURES
    }
    target_dist = {
        str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()
    }

    summary: dict[str, Any] = {
        "name": name,
        "filename": file_path.name,
        "size_bytes": file_path.stat().st_size,
        "sha256": compute_sha256(file_path),
        "encoding": "utf-8",
        "delimiter": ";",
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "non_numeric_columns": non_numeric_cols,
        "missing_values_total": int(df.isna().sum().sum()),
        "missing_values_by_column": missing_counts,
        "duplicate_rows": int(df.duplicated().sum()),
        "infinite_values_total": int(sum(inf_counts.values())),
        "feature_ranges": feature_ranges,
        "target_distribution": target_dist,
    }
    return df, summary


def assess_combined_dataset(
    red_df: pd.DataFrame, white_df: pd.DataFrame
) -> dict[str, Any]:
    """Assess whether red and white datasets can be combined into one analytical dataset."""
    columns_match = list(red_df.columns) == list(white_df.columns)
    dtypes_match = red_df.dtypes.to_dict() == white_df.dtypes.to_dict()
    compatible = columns_match and dtypes_match

    combined_rows = int(len(red_df) + len(white_df)) if compatible else 0
    return {
        "compatible": compatible,
        "columns_match": columns_match,
        "dtypes_match": dtypes_match,
        "combined_rows": combined_rows,
        "combined_columns_with_wine_type": len(EXPECTED_COLUMNS) + 1 if compatible else 0,
    }


def run_full_audit(raw_dir: Path) -> dict[str, Any]:
    """Execute the full Phase 2 audit on both UCI Wine Quality datasets."""
    red_path = raw_dir / "winequality-red.csv"
    white_path = raw_dir / "winequality-white.csv"

    red_df, red_summary = audit_single_dataset(red_path, "red_wine")
    white_df, white_summary = audit_single_dataset(white_path, "white_wine")
    combined_summary = assess_combined_dataset(red_df, white_df)

    return {
        "red_wine": red_summary,
        "white_wine": white_summary,
        "combined_assessment": combined_summary,
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    raw_data_dir = project_root / "data" / "raw"
    audit_result = run_full_audit(raw_data_dir)
    print(json.dumps(audit_result, indent=2))

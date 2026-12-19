"""Feature engineering and target preparation for VinoSense AI (Phase 5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset_audit import EXPECTED_FEATURES, TARGET_COLUMN

FEATURE_COLUMNS = EXPECTED_FEATURES + ["wine_type"]
CLASSIFICATION_TARGET = "quality_class"
VALID_CLASSES = ["Low", "Medium", "High"]


def map_quality_to_class(quality: int) -> str:
    """Map numeric wine quality score to Low / Medium / High."""
    if quality <= 5:
        return "Low"
    if quality == 6:
        return "Medium"
    return "High"


def validate_features(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Validate feature presence, numeric types, and absence of missing/infinite values."""
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected feature columns: {missing_cols}")

    if df[feature_cols].isna().sum().sum() > 0:
        raise ValueError("Missing values detected in feature columns.")

    numeric_cols = [c for c in feature_cols if c != "wine_type"]
    if np.isinf(df[numeric_cols].to_numpy()).any():
        raise ValueError("Infinite values detected in numeric feature columns.")


def validate_no_leakage(
    features_df: pd.DataFrame, forbidden_cols: list[str]
) -> None:
    """Ensure no target or target-derived columns exist in feature DataFrame."""
    leaked = [c for c in forbidden_cols if c in features_df.columns]
    if leaked:
        raise ValueError(f"Target leakage detected! Forbidden columns in features: {leaked}")


def prepare_regression_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare regression dataset, features, and target."""
    validate_features(df, FEATURE_COLUMNS)
    if not pd.api.types.is_integer_dtype(df[TARGET_COLUMN]):
        raise ValueError("Regression target 'quality' must be integer dtype.")

    features = df[FEATURE_COLUMNS].copy()
    target = df[[TARGET_COLUMN]].copy()
    validate_no_leakage(features, [TARGET_COLUMN, CLASSIFICATION_TARGET])

    full_reg = pd.concat([features, target], axis=1)
    return full_reg, features, target


def prepare_classification_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare classification dataset, features, and target."""
    validate_features(df, FEATURE_COLUMNS)

    features = df[FEATURE_COLUMNS].copy()
    target_series = df[TARGET_COLUMN].map(map_quality_to_class)
    target = pd.DataFrame({CLASSIFICATION_TARGET: target_series})

    if not set(target[CLASSIFICATION_TARGET].unique()).issubset(set(VALID_CLASSES)):
        raise ValueError("Invalid classification labels generated.")

    validate_no_leakage(features, [TARGET_COLUMN, CLASSIFICATION_TARGET])

    full_cls = pd.concat([features, target], axis=1)
    return full_cls, features, target


def run_phase5_pipeline(
    input_csv: Path,
    output_dir: Path,
    metadata_dir: Path,
) -> dict[str, Any]:
    """Run Phase 5 feature engineering and target preparation pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)

    reg_full, reg_X, reg_y = prepare_regression_data(df)
    cls_full, cls_X, cls_y = prepare_classification_data(df)

    reg_full.to_csv(output_dir / "wine_regression_dataset.csv", index=False)
    reg_X.to_csv(output_dir / "wine_regression_features.csv", index=False)
    reg_y.to_csv(output_dir / "wine_regression_target.csv", index=False)

    cls_full.to_csv(output_dir / "wine_classification_dataset.csv", index=False)
    cls_X.to_csv(output_dir / "wine_classification_features.csv", index=False)
    cls_y.to_csv(output_dir / "wine_classification_target.csv", index=False)

    # Distributions
    reg_dist = (
        reg_y[TARGET_COLUMN]
        .value_counts()
        .sort_index()
        .rename_axis("quality")
        .reset_index(name="count")
    )
    reg_dist["percentage"] = (reg_dist["count"] / len(reg_y) * 100).round(2)
    reg_dist.to_csv(metadata_dir / "regression_target_distribution.csv", index=False)

    cls_counts = cls_y[CLASSIFICATION_TARGET].value_counts().reindex(VALID_CLASSES, fill_value=0)
    cls_dist = cls_counts.rename_axis("quality_class").reset_index(name="count")
    cls_dist["percentage"] = (cls_dist["count"] / len(cls_y) * 100).round(2)
    cls_dist.to_csv(metadata_dir / "classification_target_distribution.csv", index=False)

    feature_metadata = {
        "total_features": len(FEATURE_COLUMNS),
        "numeric_features": EXPECTED_FEATURES,
        "categorical_features": ["wine_type"],
        "engineered_features": [],
        "rejected_engineering_ideas": [
            "Arbitrary physicochemical ratios (deferred/rejected: tree-based models naturally capture non-linear interactions without synthetic ratios).",
            "Manual one-hot encoding of wine_type (deferred to scikit-learn Pipelines in Phase 6+ to prevent leakage).",
        ],
        "dtypes": {col: str(reg_X[col].dtype) for col in FEATURE_COLUMNS},
    }
    with (metadata_dir / "feature_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(feature_metadata, f, indent=2)

    target_metadata = {
        "regression_target": {
            "name": TARGET_COLUMN,
            "dtype": str(reg_y[TARGET_COLUMN].dtype),
            "min": int(reg_y[TARGET_COLUMN].min()),
            "max": int(reg_y[TARGET_COLUMN].max()),
            "records": int(len(reg_y)),
        },
        "classification_target": {
            "name": CLASSIFICATION_TARGET,
            "classes": VALID_CLASSES,
            "thresholds": {
                "Low": "quality <= 5",
                "Medium": "quality == 6",
                "High": "quality >= 7",
            },
            "distribution": {
                row["quality_class"]: {"count": int(row["count"]), "percentage": float(row["percentage"])}
                for _, row in cls_dist.iterrows()
            },
            "records": int(len(cls_y)),
        },
    }
    with (metadata_dir / "target_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(target_metadata, f, indent=2)

    schema = {
        "features": FEATURE_COLUMNS,
        "regression_target": TARGET_COLUMN,
        "classification_target": CLASSIFICATION_TARGET,
        "rows": int(len(df)),
    }
    with (metadata_dir / "feature_target_schema.json").open("w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)

    return target_metadata


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    res = run_phase5_pipeline(
        project_root / "data" / "processed" / "winequality_combined_cleaned.csv",
        project_root / "data" / "processed" / "phase5",
        project_root / "reports" / "feature_engineering",
    )
    print(json.dumps(res, indent=2))

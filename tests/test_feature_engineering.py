"""Phase 5 tests for feature engineering, target preparation, and leakage prevention."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import (  # noqa: E402
    CLASSIFICATION_TARGET,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    VALID_CLASSES,
    map_quality_to_class,
)

PHASE4_COMBINED = PROJECT_ROOT / "data" / "processed" / "winequality_combined_cleaned.csv"
PHASE5_DIR = PROJECT_ROOT / "data" / "processed" / "phase5"
META_DIR = PROJECT_ROOT / "reports" / "feature_engineering"


def test_regression_and_classification_datasets_aligned() -> None:
    orig = pd.read_csv(PHASE4_COMBINED)
    reg_X = pd.read_csv(PHASE5_DIR / "wine_regression_features.csv")
    reg_y = pd.read_csv(PHASE5_DIR / "wine_regression_target.csv")
    cls_X = pd.read_csv(PHASE5_DIR / "wine_classification_features.csv")
    cls_y = pd.read_csv(PHASE5_DIR / "wine_classification_target.csv")

    assert len(reg_X) == len(reg_y) == len(orig) == 5320
    assert len(cls_X) == len(cls_y) == len(orig) == 5320
    assert (reg_y[TARGET_COLUMN].values == orig[TARGET_COLUMN].values).all()
    assert list(reg_X.columns) == FEATURE_COLUMNS
    assert list(cls_X.columns) == FEATURE_COLUMNS
    assert set(reg_X["wine_type"].unique()) == {"red", "white"}


def test_classification_labels_and_counts() -> None:
    orig = pd.read_csv(PHASE4_COMBINED)
    cls_y = pd.read_csv(PHASE5_DIR / "wine_classification_target.csv")

    expected_labels = orig[TARGET_COLUMN].map(map_quality_to_class)
    assert (cls_y[CLASSIFICATION_TARGET].values == expected_labels.values).all()
    assert set(cls_y[CLASSIFICATION_TARGET].unique()) == set(VALID_CLASSES)

    counts = cls_y[CLASSIFICATION_TARGET].value_counts().to_dict()
    assert counts == {"Low": 1988, "Medium": 2323, "High": 1009}


def test_no_target_leakage_or_missing_values() -> None:
    reg_X = pd.read_csv(PHASE5_DIR / "wine_regression_features.csv")
    cls_X = pd.read_csv(PHASE5_DIR / "wine_classification_features.csv")

    for df in (reg_X, cls_X):
        assert TARGET_COLUMN not in df.columns
        assert CLASSIFICATION_TARGET not in df.columns
        assert df.isna().sum().sum() == 0
        numeric = df.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.to_numpy()).any()


def test_phase5_metadata_files_valid() -> None:
    for fname in ["feature_metadata.json", "target_metadata.json", "feature_target_schema.json"]:
        p = META_DIR / fname
        assert p.is_file(), f"Missing {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    assert (META_DIR / "classification_target_distribution.csv").is_file()
    assert (META_DIR / "regression_target_distribution.csv").is_file()

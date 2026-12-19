"""Phase 4 tests for data cleaning, schema validation, and preprocessing metadata."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_audit import EXPECTED_COLUMNS, TARGET_COLUMN, compute_sha256  # noqa: E402

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PREP_REPORT_DIR = PROJECT_ROOT / "reports" / "preprocessing"

RED_SHA256 = "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"
WHITE_SHA256 = "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836"


def test_raw_datasets_unchanged() -> None:
    assert compute_sha256(RAW_DIR / "winequality-red.csv") == RED_SHA256
    assert compute_sha256(RAW_DIR / "winequality-white.csv") == WHITE_SHA256


def test_processed_datasets_exist_and_load() -> None:
    red = pd.read_csv(PROCESSED_DIR / "winequality_red_cleaned.csv")
    white = pd.read_csv(PROCESSED_DIR / "winequality_white_cleaned.csv")
    combined = pd.read_csv(PROCESSED_DIR / "winequality_combined_cleaned.csv")
    retained = pd.read_csv(PROCESSED_DIR / "winequality_combined_retained_duplicates.csv")

    assert list(red.columns) == EXPECTED_COLUMNS
    assert list(white.columns) == EXPECTED_COLUMNS
    assert list(combined.columns) == EXPECTED_COLUMNS + ["wine_type"]
    assert list(retained.columns) == EXPECTED_COLUMNS + ["wine_type"]

    assert red.shape == (1359, 12)
    assert white.shape == (3961, 12)
    assert combined.shape == (5320, 13)
    assert retained.shape == (6497, 13)


def test_processed_data_integrity_and_wine_type() -> None:
    combined = pd.read_csv(PROCESSED_DIR / "winequality_combined_cleaned.csv")
    assert set(combined["wine_type"].unique()) == {"red", "white"}
    assert pd.api.types.is_integer_dtype(combined[TARGET_COLUMN])
    assert combined.isna().sum().sum() == 0
    numeric = combined.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.to_numpy()).any()


def test_structured_preprocessing_reports_valid() -> None:
    for fname in ["cleaning_summary.json", "data_quality_report.json", "preprocessing_metadata.json"]:
        p = PREP_REPORT_DIR / fname
        assert p.is_file(), f"Missing {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

    row_comp = pd.read_csv(PREP_REPORT_DIR / "row_count_comparison.csv")
    assert len(row_comp) == 4

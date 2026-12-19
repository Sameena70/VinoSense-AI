"""Phase 2 tests for dataset acquisition and audit."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_audit import (  # noqa: E402
    EXPECTED_COLUMNS,
    TARGET_COLUMN,
    compute_sha256,
    load_wine_csv,
    run_full_audit,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
RED_SHA256 = "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"
WHITE_SHA256 = "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836"


def test_datasets_load_and_have_expected_columns() -> None:
    red_df = load_wine_csv(RAW_DIR / "winequality-red.csv")
    white_df = load_wine_csv(RAW_DIR / "winequality-white.csv")

    assert list(red_df.columns) == EXPECTED_COLUMNS
    assert list(white_df.columns) == EXPECTED_COLUMNS
    assert TARGET_COLUMN in red_df.columns
    assert TARGET_COLUMN in white_df.columns


def test_dataset_dimensions_and_no_missing_values() -> None:
    audit = run_full_audit(RAW_DIR)

    assert audit["red_wine"]["rows"] == 1599
    assert audit["red_wine"]["columns"] == 12
    assert audit["red_wine"]["missing_values_total"] == 0

    assert audit["white_wine"]["rows"] == 4898
    assert audit["white_wine"]["columns"] == 12
    assert audit["white_wine"]["missing_values_total"] == 0

    assert audit["combined_assessment"]["compatible"] is True
    assert audit["combined_assessment"]["combined_rows"] == 6497


def test_original_files_unchanged_via_checksums() -> None:
    assert compute_sha256(RAW_DIR / "winequality-red.csv") == RED_SHA256
    assert compute_sha256(RAW_DIR / "winequality-white.csv") == WHITE_SHA256


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_wine_csv(tmp_path / "nonexistent.csv")

    with pytest.raises(FileNotFoundError):
        compute_sha256(tmp_path / "nonexistent.csv")

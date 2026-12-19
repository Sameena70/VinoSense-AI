"""Phase 3 tests for EDA analysis, summaries, and visualizations."""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_audit import EXPECTED_COLUMNS, compute_sha256, load_wine_csv  # noqa: E402
from src.data.eda_analysis import (  # noqa: E402
    analyze_duplicates,
    analyze_outliers_iqr,
    analyze_quality_distribution,
    compute_correlation_matrix,
    compute_dataset_overview,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
SUMMARY_DIR = PROJECT_ROOT / "reports" / "eda_summaries"
VIS_DIR = PROJECT_ROOT / "visualizations" / "eda"

RED_SHA256 = "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"
WHITE_SHA256 = "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836"


def test_raw_datasets_unchanged() -> None:
    assert compute_sha256(RAW_DIR / "winequality-red.csv") == RED_SHA256
    assert compute_sha256(RAW_DIR / "winequality-white.csv") == WHITE_SHA256


def test_eda_overview_and_quality_summaries() -> None:
    red_df = load_wine_csv(RAW_DIR / "winequality-red.csv")
    white_df = load_wine_csv(RAW_DIR / "winequality-white.csv")

    red_ov = compute_dataset_overview(red_df, "red_wine")
    white_ov = compute_dataset_overview(white_df, "white_wine")
    assert red_ov["rows"] == 1599 and red_ov["columns"] == 12
    assert white_ov["rows"] == 4898 and white_ov["columns"] == 12

    red_q = analyze_quality_distribution(red_df, "red_wine")
    white_q = analyze_quality_distribution(white_df, "white_wine")
    assert red_q["min"] == 3 and red_q["max"] == 8
    assert white_q["min"] == 3 and white_q["max"] == 9


def test_correlation_matrices_valid() -> None:
    red_df = load_wine_csv(RAW_DIR / "winequality-red.csv")
    white_df = load_wine_csv(RAW_DIR / "winequality-white.csv")

    red_corr = compute_correlation_matrix(red_df)
    white_corr = compute_correlation_matrix(white_df)

    assert red_corr.shape == (12, 12)
    assert white_corr.shape == (12, 12)
    assert list(red_corr.columns) == EXPECTED_COLUMNS
    assert (red_corr.values.diagonal() == 1.0).all()
    assert (white_corr.values.diagonal() == 1.0).all()


def test_duplicate_counts_match_audit_and_outliers_computed() -> None:
    red_df = load_wine_csv(RAW_DIR / "winequality-red.csv")
    white_df = load_wine_csv(RAW_DIR / "winequality-white.csv")

    red_dup = analyze_duplicates(red_df, "red_wine")
    white_dup = analyze_duplicates(white_df, "white_wine")
    assert red_dup["exact_duplicate_rows"] == 240
    assert white_dup["exact_duplicate_rows"] == 937

    red_out = analyze_outliers_iqr(red_df, "red_wine")
    assert len(red_out["features"]) == 11


def test_structured_summaries_and_visualizations_exist() -> None:
    summary_file = SUMMARY_DIR / "eda_summary.json"
    assert summary_file.is_file()
    data = json.loads(summary_file.read_text(encoding="utf-8"))
    assert "quality_analysis" in data
    assert "duplicates" in data

    expected_charts = [
        "red_quality_distribution.png",
        "white_quality_distribution.png",
        "red_vs_white_quality_comparison.png",
        "feature_distributions_red_vs_white.png",
        "feature_boxplots_red_vs_white.png",
        "red_correlation_heatmap.png",
        "white_correlation_heatmap.png",
        "feature_vs_quality_comparison.png",
        "duplicate_analysis.png",
        "outlier_analysis.png",
    ]
    for chart in expected_charts:
        p = VIS_DIR / chart
        assert p.is_file(), f"Missing chart: {p}"
        assert p.stat().st_size > 0, f"Empty chart: {p}"

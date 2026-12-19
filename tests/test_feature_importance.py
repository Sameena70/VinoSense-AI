"""Phase 11 tests for feature importance, grouping, permutation, and visualizations."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

FI_DIR = PROJECT_ROOT / "reports" / "feature_importance"
VIS_DIR = PROJECT_ROOT / "visualizations" / "feature_importance"


def test_native_and_grouped_importance_valid() -> None:
    for fname in ["regression_feature_importance.csv", "classification_feature_importance.csv"]:
        df = pd.read_csv(FI_DIR / fname)
        assert (df["importance"] >= 0).all()
        assert np.isfinite(df["importance"]).all()
        for _, grp in df.groupby("model"):
            assert np.isclose(grp["importance"].sum(), 1.0, atol=1e-4)

    grouped = pd.read_csv(FI_DIR / "grouped_feature_importance.csv")
    for _, grp in grouped.groupby(["task", "model"]):
        assert len(grp) == 12
        assert np.isclose(grp["importance"].sum(), 1.0, atol=1e-4)


def test_permutation_and_representative_outputs_valid() -> None:
    for fname in ["permutation_importance_regression.csv", "permutation_importance_classification.csv"]:
        df = pd.read_csv(FI_DIR / fname)
        assert {"importance_mean", "importance_std", "scoring", "n_repeats"}.issubset(df.columns)
        assert np.isfinite(df["importance_mean"]).all()

    rep_reg = pd.read_csv(FI_DIR / "representative_regression_predictions.csv")
    rep_cls = pd.read_csv(FI_DIR / "representative_classification_predictions.csv")
    assert len(rep_reg) == 5
    assert len(rep_cls) == 5

    for fname in ["feature_importance_comparison.json", "feature_interpretation_summary.json", "feature_importance_metadata.json"]:
        assert (FI_DIR / fname).is_file()
        assert isinstance(json.loads((FI_DIR / fname).read_text(encoding="utf-8")), dict)


def test_phase11_visualizations_exist() -> None:
    expected = [
        "rf_regression_importance.png",
        "rf_classification_importance.png",
        "dt_regression_importance.png",
        "dt_classification_importance.png",
        "rf_regression_permutation_importance.png",
        "rf_classification_permutation_importance.png",
        "native_vs_permutation_comparison.png",
        "grouped_original_feature_importance.png",
        "tuned_regression_tree_structure.png",
        "tuned_classification_tree_structure.png",
    ]
    for fname in expected:
        p = VIS_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 0

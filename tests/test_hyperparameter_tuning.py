"""Phase 10 tests for hyperparameter tuning, CV, tuned models, and visualizations."""

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import FEATURE_COLUMNS, VALID_CLASSES  # noqa: E402

PHASE5_DIR = PROJECT_ROOT / "data" / "processed" / "phase5"
MODELS_DIR = PROJECT_ROOT / "models" / "tuned"
REPORTS_DIR = PROJECT_ROOT / "reports" / "hyperparameter_tuning"
VIS_DIR = PROJECT_ROOT / "visualizations" / "hyperparameter_tuning"


def test_tuned_models_reload_and_predict() -> None:
    reg_df = pd.read_csv(PHASE5_DIR / "wine_regression_dataset.csv")
    sample_X = reg_df[FEATURE_COLUMNS].head(5)

    for fname in [
        "wine_tuned_decision_tree_regressor.joblib",
        "wine_tuned_random_forest_regressor.joblib",
    ]:
        m = joblib.load(MODELS_DIR / fname)
        preds = m.predict(sample_X)
        assert len(preds) == 5
        assert np.isfinite(preds).all()

    for fname in [
        "wine_tuned_decision_tree_classifier.joblib",
        "wine_tuned_random_forest_classifier.joblib",
    ]:
        m = joblib.load(MODELS_DIR / fname)
        preds = m.predict(sample_X)
        assert len(preds) == 5
        assert set(preds).issubset(set(VALID_CLASSES))
        probs = m.predict_proba(sample_X)
        assert probs.shape == (5, 3)
        assert np.allclose(probs.sum(axis=1), 1.0)


def test_tuning_reports_and_metadata_valid() -> None:
    for fname in [
        "tuning_summary.json",
        "best_parameters.json",
        "final_test_metrics.json",
        "training_vs_cv_analysis.json",
        "overfitting_analysis.json",
        "tuning_metadata.json",
    ]:
        p = REPORTS_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert isinstance(json.loads(p.read_text(encoding="utf-8")), dict)

    cv_sum = pd.read_csv(REPORTS_DIR / "cross_validation_summary.csv")
    assert len(cv_sum) == 4
    comp = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    assert len(comp) == 12  # 6 regression + 6 classification


def test_tuning_visualizations_exist() -> None:
    expected = [
        "cv_score_comparison.png",
        "original_vs_tuned_test_performance.png",
        "dt_parameter_sensitivity.png",
        "rf_parameter_sensitivity.png",
        "training_vs_cv_performance.png",
        "regression_model_comparison_all.png",
        "classification_model_comparison_all.png",
        "tuned_rf_actual_vs_predicted.png",
        "tuned_rf_confusion_matrix.png",
    ]
    for fname in expected:
        p = VIS_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 0

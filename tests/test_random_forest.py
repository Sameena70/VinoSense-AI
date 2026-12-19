"""Phase 9 tests for Random Forest models, feature importance, and visualizations."""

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
MODELS_DIR = PROJECT_ROOT / "models" / "random_forest"
REPORTS_DIR = PROJECT_ROOT / "reports" / "random_forest"
VIS_DIR = PROJECT_ROOT / "visualizations" / "random_forest"


def test_rf_models_reload_and_predict_probabilities() -> None:
    reg_df = pd.read_csv(PHASE5_DIR / "wine_regression_dataset.csv")
    sample_X = reg_df[FEATURE_COLUMNS].head(5)

    rf_reg = joblib.load(MODELS_DIR / "wine_random_forest_regressor.joblib")
    reg_preds = rf_reg.predict(sample_X)
    assert len(reg_preds) == 5
    assert np.isfinite(reg_preds).all()

    rf_cls = joblib.load(MODELS_DIR / "wine_random_forest_classifier.joblib")
    cls_preds = rf_cls.predict(sample_X)
    assert len(cls_preds) == 5
    assert set(cls_preds).issubset(set(VALID_CLASSES))

    probs = rf_cls.predict_proba(sample_X)
    assert probs.shape == (5, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_rf_reports_and_feature_importance_valid() -> None:
    reg_comp = pd.read_csv(REPORTS_DIR / "regression_model_comparison.csv")
    cls_comp = pd.read_csv(REPORTS_DIR / "classification_model_comparison.csv")
    assert len(reg_comp) == 4
    assert len(cls_comp) == 4

    cm_data = json.loads((REPORTS_DIR / "confusion_matrix.json").read_text(encoding="utf-8"))
    assert cm_data["labels"] == VALID_CLASSES
    assert np.array(cm_data["test"]).shape == (3, 3)

    for fname in ["regression_feature_importance.csv", "classification_feature_importance.csv"]:
        fi = pd.read_csv(REPORTS_DIR / fname)
        assert len(fi) == 13
        assert np.isclose(fi["importance"].sum(), 1.0, atol=1e-4)


def test_rf_visualizations_exist() -> None:
    expected = [
        "rf_regression_actual_vs_predicted.png",
        "rf_regression_residuals.png",
        "rf_regression_train_vs_test.png",
        "rf_regression_model_comparison.png",
        "rf_classification_confusion_matrix.png",
        "rf_classification_class_wise.png",
        "rf_classification_train_vs_test.png",
        "rf_classification_model_comparison.png",
        "rf_regression_feature_importance.png",
        "rf_classification_feature_importance.png",
    ]
    for fname in expected:
        p = VIS_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 0

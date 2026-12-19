"""Phase 7 tests for Decision Tree models, metrics, artifacts, and visualizations."""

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
MODELS_DIR = PROJECT_ROOT / "models" / "decision_tree"
REPORTS_DIR = PROJECT_ROOT / "reports" / "decision_tree"
VIS_DIR = PROJECT_ROOT / "visualizations" / "decision_tree"


def test_dt_models_reload_and_predict() -> None:
    reg_df = pd.read_csv(PHASE5_DIR / "wine_regression_dataset.csv")
    sample_X = reg_df[FEATURE_COLUMNS].head(5)

    for fname in ["wine_decision_tree_regressor.joblib", "wine_decision_tree_classifier.joblib"]:
        model = joblib.load(MODELS_DIR / fname)
        preds = model.predict(sample_X)
        assert len(preds) == 5


def test_dt_reports_and_confusion_matrix_valid() -> None:
    tvt = json.loads((REPORTS_DIR / "training_vs_test_metrics.json").read_text(encoding="utf-8"))
    assert "train" in tvt["regression"] and "test" in tvt["regression"]
    assert "train" in tvt["classification"] and "test" in tvt["classification"]

    cm_data = json.loads((REPORTS_DIR / "confusion_matrix.json").read_text(encoding="utf-8"))
    assert cm_data["labels"] == VALID_CLASSES
    assert np.array(cm_data["test"]).shape == (3, 3)

    assert (REPORTS_DIR / "regression_model_comparison.csv").is_file()
    assert (REPORTS_DIR / "classification_model_comparison.csv").is_file()
    assert (REPORTS_DIR / "regression_predictions.csv").is_file()
    assert (REPORTS_DIR / "classification_predictions.csv").is_file()


def test_dt_visualizations_exist() -> None:
    expected = [
        "dt_regression_actual_vs_predicted.png",
        "dt_regression_residuals.png",
        "dt_regression_train_vs_test.png",
        "dt_regression_baseline_comparison.png",
        "dt_classification_confusion_matrix.png",
        "dt_classification_class_wise.png",
        "dt_classification_train_vs_test.png",
        "dt_classification_baseline_comparison.png",
    ]
    for fname in expected:
        p = VIS_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 0

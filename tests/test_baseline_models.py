"""Phase 6 tests for baseline models, splits, artifacts, and evaluation outputs."""

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import FEATURE_COLUMNS, VALID_CLASSES  # noqa: E402
from src.models.baseline_models import create_aligned_split  # noqa: E402

PHASE5_DIR = PROJECT_ROOT / "data" / "processed" / "phase5"
MODELS_DIR = PROJECT_ROOT / "models" / "baseline"
REPORTS_DIR = PROJECT_ROOT / "reports" / "baseline"
VIS_DIR = PROJECT_ROOT / "visualizations" / "baseline"


def test_aligned_split_reproducible_and_no_overlap() -> None:
    reg_df = pd.read_csv(PHASE5_DIR / "wine_regression_dataset.csv")
    cls_df = pd.read_csv(PHASE5_DIR / "wine_classification_dataset.csv")

    tr1, te1 = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)
    tr2, te2 = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)

    assert np.array_equal(tr1, tr2)
    assert np.array_equal(te1, te2)
    assert len(set(tr1).intersection(set(te1))) == 0
    assert len(tr1) == 4256 and len(te1) == 1064


def test_saved_models_reload_and_predict() -> None:
    reg_df = pd.read_csv(PHASE5_DIR / "wine_regression_dataset.csv")
    sample_X = reg_df[FEATURE_COLUMNS].head(5)

    for fname in [
        "wine_dummy_regressor.joblib",
        "wine_linear_regression.joblib",
        "wine_dummy_classifier.joblib",
        "wine_logistic_regression.joblib",
    ]:
        model = joblib.load(MODELS_DIR / fname)
        preds = model.predict(sample_X)
        assert len(preds) == 5


def test_baseline_reports_and_confusion_matrices_valid() -> None:
    reg_m = json.loads((REPORTS_DIR / "regression_metrics.json").read_text(encoding="utf-8"))
    cls_m = json.loads((REPORTS_DIR / "classification_metrics.json").read_text(encoding="utf-8"))
    cm_data = json.loads((REPORTS_DIR / "confusion_matrices.json").read_text(encoding="utf-8"))

    assert reg_m["linear_regression"]["r2"] > reg_m["dummy_regressor"]["r2"]
    assert cls_m["logistic_regression"]["accuracy"] > cls_m["dummy_classifier"]["accuracy"]
    assert cm_data["labels"] == VALID_CLASSES
    assert np.array(cm_data["logistic_regression"]).shape == (3, 3)

    assert (REPORTS_DIR / "regression_predictions.csv").is_file()
    assert (REPORTS_DIR / "classification_predictions.csv").is_file()


def test_baseline_visualizations_exist() -> None:
    expected = [
        "regression_actual_vs_predicted.png",
        "regression_residuals.png",
        "regression_baseline_comparison.png",
        "classification_confusion_matrices.png",
        "classification_class_wise_performance.png",
        "classification_baseline_comparison.png",
    ]
    for fname in expected:
        p = VIS_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 0

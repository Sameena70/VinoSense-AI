"""Phase 12 tests for comprehensive cross-validation, evaluation, and charts."""

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

EVAL_DIR = PROJECT_ROOT / "reports" / "comprehensive_evaluation"
VIS_DIR = PROJECT_ROOT / "visualizations" / "comprehensive_evaluation"


def test_comprehensive_outputs_valid() -> None:
    cv_res = pd.read_csv(EVAL_DIR / "cross_validation_results.csv")
    cv_sum = pd.read_csv(EVAL_DIR / "cross_validation_summary.csv")
    reg_comp = pd.read_csv(EVAL_DIR / "model_comparison_regression.csv")
    cls_comp = pd.read_csv(EVAL_DIR / "model_comparison_classification.csv")

    assert len(cv_res) == 60  # 12 models * 5 folds
    assert len(cv_sum) == 12
    assert len(reg_comp) == 6
    assert len(cls_comp) == 6

    for fname in [
        "final_test_metrics.json",
        "generalization_analysis.json",
        "overfitting_analysis.json",
        "regression_error_analysis.json",
        "classification_error_analysis.json",
        "evaluation_metadata.json",
    ]:
        p = EVAL_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert isinstance(json.loads(p.read_text(encoding="utf-8")), dict)


def test_phase12_visualizations_exist() -> None:
    expected = [
        "regression_cv_comparison.png",
        "classification_cv_comparison.png",
        "regression_test_comparison.png",
        "classification_test_comparison.png",
        "cv_score_variability.png",
        "train_cv_performance_gaps.png",
        "best_regression_residuals.png",
        "best_regression_actual_vs_predicted.png",
        "classification_confusion_matrices.png",
        "classification_class_wise_performance.png",
        "original_vs_tuned_comparison.png",
    ]
    for fname in expected:
        p = VIS_DIR / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 0

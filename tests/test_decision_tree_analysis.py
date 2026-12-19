"""Phase 8 tests for Decision Tree visualization, complexity, and overfitting analysis."""

import json
from pathlib import Path
import sys

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import FEATURE_COLUMNS  # noqa: E402

ANALYSIS_DIR = PROJECT_ROOT / "reports" / "decision_tree_analysis"
STRUCT_VIS = PROJECT_ROOT / "visualizations" / "decision_tree" / "structure"
OVERFIT_VIS = PROJECT_ROOT / "visualizations" / "decision_tree" / "overfitting"
EXP_MODELS = PROJECT_ROOT / "models" / "decision_tree" / "experiments"
PHASE5_DIR = PROJECT_ROOT / "data" / "processed" / "phase5"


def test_tree_complexity_and_metadata_valid() -> None:
    comp = json.loads((ANALYSIS_DIR / "tree_complexity.json").read_text(encoding="utf-8"))
    for key in ["regressor", "classifier"]:
        assert comp[key]["depth"] > 0
        assert comp[key]["n_leaves"] > 0
        assert comp[key]["total_nodes"] >= comp[key]["n_leaves"]

    meta = json.loads((ANALYSIS_DIR / "analysis_metadata.json").read_text(encoding="utf-8"))
    assert meta["test_set_excluded_from_experiments"] is True


def test_experiment_results_and_candidates_valid() -> None:
    exp_df = pd.read_csv(ANALYSIS_DIR / "complexity_experiment_results.csv")
    assert len(exp_df) == 40  # 5 depths * 4 min_samples_leaf * 2 tasks
    assert set(exp_df["task"].unique()) == {"regression", "classification"}

    reg_df = pd.read_csv(PHASE5_DIR / "wine_regression_dataset.csv")
    sample_X = reg_df[FEATURE_COLUMNS].head(5)

    for fname in ["candidate_dt_regressor.joblib", "candidate_dt_classifier.joblib"]:
        m = joblib.load(EXP_MODELS / fname)
        assert len(m.predict(sample_X)) == 5


def test_phase8_visualizations_exist() -> None:
    for fname in [
        "regression_tree_full.png",
        "classification_tree_full.png",
        "regression_tree_readable.png",
        "classification_tree_readable.png",
    ]:
        p = STRUCT_VIS / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 0

    for fname in ["tree_complexity_summary.png", "complexity_experiment_curves.png"]:
        p = OVERFIT_VIS / fname
        assert p.is_file(), f"Missing {p}"
        assert p.stat().st_size > 0

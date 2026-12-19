"""Phase 13 End-to-End Project Verification for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.dataset_audit import compute_sha256
from src.features.feature_engineering import FEATURE_COLUMNS, VALID_CLASSES
from src.models.baseline_models import create_aligned_split

RED_SHA256 = "4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e"
WHITE_SHA256 = "76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836"


def run_final_verification(project_root: Path) -> dict[str, Any]:
    """Run all Phase 13 end-to-end verification checks."""
    out_dir = project_root / "reports" / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Raw dataset integrity
    red_ok = compute_sha256(project_root / "data/raw/winequality-red.csv") == RED_SHA256
    white_ok = compute_sha256(project_root / "data/raw/winequality-white.csv") == WHITE_SHA256

    # 2. Processed dataset & split integrity
    reg_df = pd.read_csv(project_root / "data/processed/phase5/wine_regression_dataset.csv")
    cls_df = pd.read_csv(project_root / "data/processed/phase5/wine_classification_dataset.csv")
    tr_idx, te_idx = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)
    split_ok = (len(tr_idx) == 4256) and (len(te_idx) == 1064) and (len(set(tr_idx).intersection(set(te_idx))) == 0)

    # 3. Model artifact verification (all 12 models)
    sample_X = reg_df[FEATURE_COLUMNS].head(5)
    model_paths = [
        ("DummyRegressor", "models/baseline/wine_dummy_regressor.joblib", "regression"),
        ("LinearRegression", "models/baseline/wine_linear_regression.joblib", "regression"),
        ("DecisionTreeRegressor", "models/decision_tree/wine_decision_tree_regressor.joblib", "regression"),
        ("RandomForestRegressor", "models/random_forest/wine_random_forest_regressor.joblib", "regression"),
        ("TunedDecisionTreeRegressor", "models/tuned/wine_tuned_decision_tree_regressor.joblib", "regression"),
        ("TunedRandomForestRegressor", "models/tuned/wine_tuned_random_forest_regressor.joblib", "regression"),
        ("DummyClassifier", "models/baseline/wine_dummy_classifier.joblib", "classification"),
        ("LogisticRegression", "models/baseline/wine_logistic_regression.joblib", "classification"),
        ("DecisionTreeClassifier", "models/decision_tree/wine_decision_tree_classifier.joblib", "classification"),
        ("RandomForestClassifier", "models/random_forest/wine_random_forest_classifier.joblib", "classification"),
        ("TunedDecisionTreeClassifier", "models/tuned/wine_tuned_decision_tree_classifier.joblib", "classification"),
        ("TunedRandomForestClassifier", "models/tuned/wine_tuned_random_forest_classifier.joblib", "classification"),
    ]
    models_status: dict[str, bool] = {}
    for name, rel_path, task in model_paths:
        m = joblib.load(project_root / rel_path)
        preds = m.predict(sample_X)
        if task == "regression":
            ok = (len(preds) == 5) and bool(np.isfinite(preds).all())
        else:
            probs = m.predict_proba(sample_X)
            ok = (
                (len(preds) == 5)
                and set(preds).issubset(set(VALID_CLASSES))
                and probs.shape == (5, 3)
                and bool(np.allclose(probs.sum(axis=1), 1.0))
            )
        models_status[name] = ok

    # 4. Visualizations & Git check
    png_files = list((project_root / "visualizations").rglob("*.png"))
    all_pngs_non_empty = len(png_files) > 0 and all(p.stat().st_size > 0 for p in png_files)
    no_git = not (project_root / ".git").exists()

    overall_pass = all([
        red_ok,
        white_ok,
        split_ok,
        all(models_status.values()),
        all_pngs_non_empty,
        no_git,
    ])

    results = {
        "raw_integrity": {"red_sha256_match": red_ok, "white_sha256_match": white_ok},
        "split_integrity": {"train_records": int(len(tr_idx)), "test_records": int(len(te_idx)), "valid": split_ok},
        "models_verified": models_status,
        "visualizations_count": len(png_files),
        "all_visualizations_non_empty": all_pngs_non_empty,
        "no_git_initialized": no_git,
        "overall_status": "PASS" if overall_pass else "FAIL",
    }
    (out_dir / "final_verification_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_final_verification(root)
    print(json.dumps(res, indent=2))

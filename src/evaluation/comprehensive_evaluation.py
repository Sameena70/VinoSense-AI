"""Phase 12 Cross-Validation & Comprehensive Evaluation for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from src.data.dataset_audit import TARGET_COLUMN
from src.features.feature_engineering import CLASSIFICATION_TARGET, FEATURE_COLUMNS
from src.models.baseline_models import (
    create_aligned_split,
    evaluate_classification,
    evaluate_regression,
)


def run_comprehensive_evaluation(project_root: Path) -> dict[str, Any]:
    """Run 5-fold CV on training data and evaluate all 12 models on the untouched test set."""
    phase5_dir = project_root / "data" / "processed" / "phase5"
    out_dir = project_root / "reports" / "comprehensive_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    reg_df = pd.read_csv(phase5_dir / "wine_regression_dataset.csv")
    cls_df = pd.read_csv(phase5_dir / "wine_classification_dataset.csv")
    train_idx, test_idx = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)

    X_train = reg_df.iloc[train_idx][FEATURE_COLUMNS]
    X_test = reg_df.iloc[test_idx][FEATURE_COLUMNS]
    y_reg_train = reg_df.iloc[train_idx][TARGET_COLUMN].to_numpy()
    y_reg_test = reg_df.iloc[test_idx][TARGET_COLUMN].to_numpy()
    y_cls_train = cls_df.iloc[train_idx][CLASSIFICATION_TARGET].to_numpy()
    y_cls_test = cls_df.iloc[test_idx][CLASSIFICATION_TARGET].to_numpy()

    reg_models = [
        ("DummyRegressor", project_root / "models/baseline/wine_dummy_regressor.joblib"),
        ("LinearRegression", project_root / "models/baseline/wine_linear_regression.joblib"),
        ("DecisionTreeRegressor", project_root / "models/decision_tree/wine_decision_tree_regressor.joblib"),
        ("RandomForestRegressor", project_root / "models/random_forest/wine_random_forest_regressor.joblib"),
        ("TunedDecisionTreeRegressor", project_root / "models/tuned/wine_tuned_decision_tree_regressor.joblib"),
        ("TunedRandomForestRegressor", project_root / "models/tuned/wine_tuned_random_forest_regressor.joblib"),
    ]
    cls_models = [
        ("DummyClassifier", project_root / "models/baseline/wine_dummy_classifier.joblib"),
        ("LogisticRegression", project_root / "models/baseline/wine_logistic_regression.joblib"),
        ("DecisionTreeClassifier", project_root / "models/decision_tree/wine_decision_tree_classifier.joblib"),
        ("RandomForestClassifier", project_root / "models/random_forest/wine_random_forest_classifier.joblib"),
        ("TunedDecisionTreeClassifier", project_root / "models/tuned/wine_tuned_decision_tree_classifier.joblib"),
        ("TunedRandomForestClassifier", project_root / "models/tuned/wine_tuned_random_forest_classifier.joblib"),
    ]

    reg_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cls_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_fold_rows: list[dict[str, Any]] = []
    cv_summary_rows: list[dict[str, Any]] = []
    reg_comp_rows: list[dict[str, Any]] = []
    cls_comp_rows: list[dict[str, Any]] = []
    final_test_metrics: dict[str, Any] = {"regression": {}, "classification": {}}
    gen_analysis: dict[str, Any] = {"regression": {}, "classification": {}}

    # Regression
    for name, path in reg_models:
        pipe = joblib.load(path)
        cv_res = cross_validate(
            clone(pipe),
            X_train,
            y_reg_train,
            cv=reg_cv,
            scoring="neg_root_mean_squared_error",
            return_train_score=True,
            n_jobs=-1,
        )
        val_scores = -cv_res["test_score"]
        tr_scores = -cv_res["train_score"]
        for fold_i, (ts, vs, ft) in enumerate(zip(tr_scores, val_scores, cv_res["fit_time"]), start=1):
            cv_fold_rows.append({"task": "regression", "model": name, "fold": fold_i, "train_score": float(ts), "val_score": float(vs), "fit_time": float(ft)})

        cv_mean = round(float(val_scores.mean()), 4)
        cv_std = round(float(val_scores.std()), 4)
        tr_cv_mean = round(float(tr_scores.mean()), 4)

        tr_m = evaluate_regression(y_reg_train, pipe.predict(X_train))
        te_m = evaluate_regression(y_reg_test, pipe.predict(X_test))

        cv_summary_rows.append({"task": "regression", "model": name, "metric": "RMSE", "train_cv_mean": tr_cv_mean, "val_cv_mean": cv_mean, "val_cv_std": cv_std, "mean_fit_time": round(float(cv_res["fit_time"].mean()), 4)})
        reg_comp_rows.append({"model": name, "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std, "train_rmse": tr_m["rmse"], "test_rmse": te_m["rmse"], "test_mae": te_m["mae"], "test_r2": te_m["r2"]})
        final_test_metrics["regression"][name] = te_m
        gen_analysis["regression"][name] = {"train_cv_rmse": tr_cv_mean, "val_cv_rmse": cv_mean, "train_test_rmse_gap": round(te_m["rmse"] - tr_m["rmse"], 4)}

    # Classification
    for name, path in cls_models:
        pipe = joblib.load(path)
        cv_res = cross_validate(
            clone(pipe),
            X_train,
            y_cls_train,
            cv=cls_cv,
            scoring="f1_macro",
            return_train_score=True,
            n_jobs=-1,
        )
        val_scores = cv_res["test_score"]
        tr_scores = cv_res["train_score"]
        for fold_i, (ts, vs, ft) in enumerate(zip(tr_scores, val_scores, cv_res["fit_time"]), start=1):
            cv_fold_rows.append({"task": "classification", "model": name, "fold": fold_i, "train_score": float(ts), "val_score": float(vs), "fit_time": float(ft)})

        cv_mean = round(float(val_scores.mean()), 4)
        cv_std = round(float(val_scores.std()), 4)
        tr_cv_mean = round(float(tr_scores.mean()), 4)

        tr_m, _ = evaluate_classification(y_cls_train, pipe.predict(X_train))
        te_m, te_cm = evaluate_classification(y_cls_test, pipe.predict(X_test))
        te_m["confusion_matrix"] = te_cm

        cv_summary_rows.append({"task": "classification", "model": name, "metric": "Macro F1", "train_cv_mean": tr_cv_mean, "val_cv_mean": cv_mean, "val_cv_std": cv_std, "mean_fit_time": round(float(cv_res["fit_time"].mean()), 4)})
        cls_comp_rows.append({"model": name, "cv_macro_f1_mean": cv_mean, "cv_macro_f1_std": cv_std, "train_macro_f1": tr_m["macro_f1"], "test_macro_f1": te_m["macro_f1"], "test_accuracy": te_m["accuracy"], "test_balanced_accuracy": te_m["balanced_accuracy"]})
        final_test_metrics["classification"][name] = te_m
        gen_analysis["classification"][name] = {"train_cv_f1": tr_cv_mean, "val_cv_f1": cv_mean, "train_test_f1_gap": round(tr_m["macro_f1"] - te_m["macro_f1"], 4)}

    pd.DataFrame(cv_fold_rows).to_csv(out_dir / "cross_validation_results.csv", index=False)
    pd.DataFrame(cv_summary_rows).to_csv(out_dir / "cross_validation_summary.csv", index=False)
    pd.DataFrame(reg_comp_rows).to_csv(out_dir / "model_comparison_regression.csv", index=False)
    pd.DataFrame(cls_comp_rows).to_csv(out_dir / "model_comparison_classification.csv", index=False)

    (out_dir / "final_test_metrics.json").write_text(json.dumps(final_test_metrics, indent=2), encoding="utf-8")
    (out_dir / "generalization_analysis.json").write_text(json.dumps(gen_analysis, indent=2), encoding="utf-8")
    (out_dir / "overfitting_analysis.json").write_text(json.dumps(gen_analysis, indent=2), encoding="utf-8")

    # Error analysis
    rf_reg_pipe = joblib.load(reg_models[-1][1])
    residuals = y_reg_test - rf_reg_pipe.predict(X_test)
    reg_err = {
        "best_model": "TunedRandomForestRegressor",
        "residual_mean": round(float(residuals.mean()), 4),
        "residual_std": round(float(residuals.std()), 4),
        "residual_min": round(float(residuals.min()), 4),
        "residual_max": round(float(residuals.max()), 4),
    }
    cls_err = {
        "best_model": "TunedRandomForestClassifier",
        "classification_report": final_test_metrics["classification"]["TunedRandomForestClassifier"]["classification_report"],
    }
    (out_dir / "regression_error_analysis.json").write_text(json.dumps(reg_err, indent=2), encoding="utf-8")
    (out_dir / "classification_error_analysis.json").write_text(json.dumps(cls_err, indent=2), encoding="utf-8")
    (out_dir / "evaluation_metadata.json").write_text(json.dumps({"train_records": len(train_idx), "test_records": len(test_idx), "cv_splits": 5, "random_state": 42}, indent=2), encoding="utf-8")

    return {"regression_comparison": reg_comp_rows, "classification_comparison": cls_comp_rows}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_comprehensive_evaluation(root)
    print(json.dumps(res, indent=2))

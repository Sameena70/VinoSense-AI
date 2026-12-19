"""Phase 10 Hyperparameter Tuning & Optimization for VinoSense AI."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.data.dataset_audit import TARGET_COLUMN
from src.features.feature_engineering import (
    CLASSIFICATION_TARGET,
    FEATURE_COLUMNS,
    VALID_CLASSES,
)
from src.models.baseline_models import (
    build_preprocessor,
    create_aligned_split,
    evaluate_classification,
    evaluate_regression,
)

DT_PARAM_DIST = {
    "model__max_depth": [None, 5, 8, 12, 16, 20],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 5, 10],
    "model__max_features": [None, "sqrt", "log2"],
}

RF_PARAM_DIST = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 8, 12, 16, 20],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", "log2", None],
}


def run_tuning_pipeline(
    phase5_dir: Path,
    rf_reports_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    n_iter: int = 20,
) -> dict[str, Any]:
    """Run controlled RandomizedSearchCV tuning on training data only."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    reg_df = pd.read_csv(phase5_dir / "wine_regression_dataset.csv")
    cls_df = pd.read_csv(phase5_dir / "wine_classification_dataset.csv")

    train_idx, test_idx = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)

    X_train = reg_df.iloc[train_idx][FEATURE_COLUMNS]
    X_test = reg_df.iloc[test_idx][FEATURE_COLUMNS]
    y_reg_train = reg_df.iloc[train_idx][TARGET_COLUMN].to_numpy()
    y_reg_test = reg_df.iloc[test_idx][TARGET_COLUMN].to_numpy()

    y_cls_train = cls_df.iloc[train_idx][CLASSIFICATION_TARGET].to_numpy()
    y_cls_test = cls_df.iloc[test_idx][CLASSIFICATION_TARGET].to_numpy()

    reg_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cls_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    configs = [
        (
            "tuned_decision_tree_regressor",
            "regression",
            Pipeline([("prep", build_preprocessor()), ("model", DecisionTreeRegressor(random_state=42))]),
            DT_PARAM_DIST,
            reg_cv,
            {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
            "rmse",
            X_train,
            y_reg_train,
            X_test,
            y_reg_test,
            "wine_tuned_decision_tree_regressor.joblib",
        ),
        (
            "tuned_random_forest_regressor",
            "regression",
            Pipeline([("prep", build_preprocessor()), ("model", RandomForestRegressor(random_state=42, n_jobs=-1))]),
            RF_PARAM_DIST,
            reg_cv,
            {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
            "rmse",
            X_train,
            y_reg_train,
            X_test,
            y_reg_test,
            "wine_tuned_random_forest_regressor.joblib",
        ),
        (
            "tuned_decision_tree_classifier",
            "classification",
            Pipeline([("prep", build_preprocessor()), ("model", DecisionTreeClassifier(random_state=42))]),
            DT_PARAM_DIST,
            cls_cv,
            {"f1_macro": "f1_macro", "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"},
            "f1_macro",
            X_train,
            y_cls_train,
            X_test,
            y_cls_test,
            "wine_tuned_decision_tree_classifier.joblib",
        ),
        (
            "tuned_random_forest_classifier",
            "classification",
            Pipeline([("prep", build_preprocessor()), ("model", RandomForestClassifier(random_state=42, n_jobs=-1))]),
            RF_PARAM_DIST,
            cls_cv,
            {"f1_macro": "f1_macro", "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy"},
            "f1_macro",
            X_train,
            y_cls_train,
            X_test,
            y_cls_test,
            "wine_tuned_random_forest_classifier.joblib",
        ),
    ]

    all_cv_rows: list[pd.DataFrame] = []
    cv_summary_rows: list[dict[str, Any]] = []
    best_params: dict[str, Any] = {}
    final_test_metrics: dict[str, Any] = {}
    train_vs_cv: dict[str, Any] = {}
    tuning_summary: dict[str, Any] = {}

    for name, task, pipe, param_dist, cv, scoring, refit_key, X_tr, y_tr, X_te, y_te, model_fname in configs:
        t0 = time.time()
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring=scoring,
            refit=refit_key,
            cv=cv,
            random_state=42,
            n_jobs=-1,
            return_train_score=True,
        )
        search.fit(X_tr, y_tr)
        duration = round(time.time() - t0, 2)

        best_idx = int(search.best_index_)
        cv_df = pd.DataFrame(search.cv_results_)
        cv_df["model_name"] = name
        cv_df["task"] = task
        all_cv_rows.append(cv_df)

        mean_cv = float(cv_df.loc[best_idx, f"mean_test_{refit_key}"])
        std_cv = float(cv_df.loc[best_idx, f"std_test_{refit_key}"])
        mean_tr_cv = float(cv_df.loc[best_idx, f"mean_train_{refit_key}"])
        if task == "regression":
            mean_cv = -mean_cv
            mean_tr_cv = -mean_tr_cv

        best_est = search.best_estimator_
        joblib.dump(best_est, models_dir / model_fname)

        # Evaluate on train and untouched test
        y_tr_pred = best_est.predict(X_tr)
        y_te_pred = best_est.predict(X_te)

        if task == "regression":
            tr_m = evaluate_regression(y_tr, y_tr_pred)
            te_m = evaluate_regression(y_te, y_te_pred)
        else:
            tr_m, _ = evaluate_classification(y_tr, y_tr_pred)
            te_m, te_cm = evaluate_classification(y_te, y_te_pred)
            te_m["confusion_matrix"] = te_cm

        best_params[name] = search.best_params_
        final_test_metrics[name] = te_m
        train_vs_cv[name] = {
            "primary_metric": refit_key,
            "train_cv_mean": round(mean_tr_cv, 4),
            "val_cv_mean": round(mean_cv, 4),
            "val_cv_std": round(std_cv, 4),
            "full_train_metrics": {k: v for k, v in tr_m.items() if k != "classification_report"},
        }
        cv_summary_rows.append({
            "model_name": name,
            "task": task,
            "primary_metric": refit_key,
            "best_cv_mean": round(mean_cv, 4),
            "best_cv_std": round(std_cv, 4),
            "search_duration_sec": duration,
        })
        tuning_summary[name] = {
            "best_params": search.best_params_,
            "best_cv_mean": round(mean_cv, 4),
            "best_cv_std": round(std_cv, 4),
            "search_duration_sec": duration,
        }

    pd.concat(all_cv_rows, ignore_index=True).to_csv(reports_dir / "cross_validation_results.csv", index=False)
    pd.DataFrame(cv_summary_rows).to_csv(reports_dir / "cross_validation_summary.csv", index=False)

    # Build model comparison CSVs
    reg_comp = pd.read_csv(rf_reports_dir / "regression_model_comparison.csv")
    reg_comp = pd.concat([
        reg_comp,
        pd.DataFrame([
            {"model": "TunedDecisionTreeRegressor", **final_test_metrics["tuned_decision_tree_regressor"]},
            {"model": "TunedRandomForestRegressor", **final_test_metrics["tuned_random_forest_regressor"]},
        ]),
    ], ignore_index=True)

    cls_comp = pd.read_csv(rf_reports_dir / "classification_model_comparison.csv")
    cls_comp = pd.concat([
        cls_comp,
        pd.DataFrame([
            {
                "model": "TunedDecisionTreeClassifier",
                "accuracy": final_test_metrics["tuned_decision_tree_classifier"]["accuracy"],
                "balanced_accuracy": final_test_metrics["tuned_decision_tree_classifier"]["balanced_accuracy"],
                "macro_f1": final_test_metrics["tuned_decision_tree_classifier"]["macro_f1"],
                "weighted_f1": final_test_metrics["tuned_decision_tree_classifier"]["weighted_f1"],
            },
            {
                "model": "TunedRandomForestClassifier",
                "accuracy": final_test_metrics["tuned_random_forest_classifier"]["accuracy"],
                "balanced_accuracy": final_test_metrics["tuned_random_forest_classifier"]["balanced_accuracy"],
                "macro_f1": final_test_metrics["tuned_random_forest_classifier"]["macro_f1"],
                "weighted_f1": final_test_metrics["tuned_random_forest_classifier"]["weighted_f1"],
            },
        ]),
    ], ignore_index=True)

    reg_comp["task"] = "regression"
    cls_comp["task"] = "classification"
    pd.concat([reg_comp, cls_comp], ignore_index=True).to_csv(reports_dir / "model_comparison.csv", index=False)

    # Save JSONs
    (models_dir / "tuning_config.json").write_text(json.dumps({"n_iter": n_iter, "random_state": 42, "cv_splits": 5}, indent=2), encoding="utf-8")
    (reports_dir / "best_parameters.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    (reports_dir / "final_test_metrics.json").write_text(json.dumps(final_test_metrics, indent=2), encoding="utf-8")
    (reports_dir / "training_vs_cv_analysis.json").write_text(json.dumps(train_vs_cv, indent=2), encoding="utf-8")
    (reports_dir / "overfitting_analysis.json").write_text(json.dumps(train_vs_cv, indent=2), encoding="utf-8")
    (reports_dir / "tuning_summary.json").write_text(json.dumps(tuning_summary, indent=2), encoding="utf-8")
    (reports_dir / "tuning_metadata.json").write_text(json.dumps({
        "train_records": int(len(train_idx)),
        "test_records": int(len(test_idx)),
        "cv_regression": "KFold(n_splits=5, shuffle=True, random_state=42)",
        "cv_classification": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "n_iter": n_iter,
        "random_state": 42,
    }, indent=2), encoding="utf-8")

    return tuning_summary


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_tuning_pipeline(
        root / "data" / "processed" / "phase5",
        root / "reports" / "random_forest",
        root / "models" / "tuned",
        root / "reports" / "hyperparameter_tuning",
        n_iter=20,
    )
    print(json.dumps(res, indent=2))

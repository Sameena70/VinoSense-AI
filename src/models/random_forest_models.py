"""Phase 9 Random Forest model training and evaluation for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline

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


def extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Extract and sort feature importances mapped to transformed feature names."""
    names = list(pipeline.named_steps["prep"].get_feature_names_out())
    importances = pipeline.named_steps["model"].feature_importances_
    df = pd.DataFrame({"feature": names, "importance": importances})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def run_random_forest_pipeline(
    phase5_dir: Path,
    dt_reports_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Train, evaluate, and save Phase 9 Random Forest models."""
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

    # Random Forest Regressor
    rf_reg = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
    ])
    rf_reg.fit(X_train, y_reg_train)

    reg_train_pred = rf_reg.predict(X_train)
    reg_test_pred = rf_reg.predict(X_test)
    reg_train_metrics = evaluate_regression(y_reg_train, reg_train_pred)
    reg_test_metrics = evaluate_regression(y_reg_test, reg_test_pred)

    # Random Forest Classifier
    rf_cls = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
    ])
    rf_cls.fit(X_train, y_cls_train)

    cls_train_pred = rf_cls.predict(X_train)
    cls_test_pred = rf_cls.predict(X_test)
    cls_train_metrics, cls_train_cm = evaluate_classification(y_cls_train, cls_train_pred)
    cls_test_metrics, cls_test_cm = evaluate_classification(y_cls_test, cls_test_pred)

    # Save models
    joblib.dump(rf_reg, models_dir / "wine_random_forest_regressor.joblib")
    joblib.dump(rf_cls, models_dir / "wine_random_forest_classifier.joblib")

    model_config = {
        "random_forest_regressor": {"n_estimators": 200, "random_state": 42, "n_jobs": -1},
        "random_forest_classifier": {"n_estimators": 200, "random_state": 42, "n_jobs": -1},
    }
    (models_dir / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    # Feature importance
    extract_feature_importance(rf_reg).to_csv(reports_dir / "regression_feature_importance.csv", index=False)
    extract_feature_importance(rf_cls).to_csv(reports_dir / "classification_feature_importance.csv", index=False)

    # Predictions
    pd.DataFrame({
        "record_index": test_idx,
        "y_true": y_reg_test,
        "rf_pred": reg_test_pred,
    }).to_csv(reports_dir / "regression_predictions.csv", index=False)

    pd.DataFrame({
        "record_index": test_idx,
        "y_true": y_cls_test,
        "rf_pred": cls_test_pred,
    }).to_csv(reports_dir / "classification_predictions.csv", index=False)

    # Comparisons with Phase 6 & Phase 7
    reg_comp = pd.read_csv(dt_reports_dir / "regression_model_comparison.csv")
    reg_comp = pd.concat([
        reg_comp,
        pd.DataFrame([{"model": "RandomForestRegressor", **reg_test_metrics}]),
    ], ignore_index=True)
    reg_comp.to_csv(reports_dir / "regression_model_comparison.csv", index=False)

    cls_comp = pd.read_csv(dt_reports_dir / "classification_model_comparison.csv")
    cls_comp = pd.concat([
        cls_comp,
        pd.DataFrame([{
            "model": "RandomForestClassifier",
            "accuracy": cls_test_metrics["accuracy"],
            "balanced_accuracy": cls_test_metrics["balanced_accuracy"],
            "macro_f1": cls_test_metrics["macro_f1"],
            "weighted_f1": cls_test_metrics["weighted_f1"],
        }]),
    ], ignore_index=True)
    cls_comp.to_csv(reports_dir / "classification_model_comparison.csv", index=False)

    # JSON reports
    train_vs_test = {
        "regression": {"train": reg_train_metrics, "test": reg_test_metrics},
        "classification": {
            "train": {k: v for k, v in cls_train_metrics.items() if k != "classification_report"},
            "test": {k: v for k, v in cls_test_metrics.items() if k != "classification_report"},
        },
    }
    (reports_dir / "regression_metrics.json").write_text(json.dumps({"train": reg_train_metrics, "test": reg_test_metrics}, indent=2), encoding="utf-8")
    (reports_dir / "classification_metrics.json").write_text(json.dumps({"train": cls_train_metrics, "test": cls_test_metrics}, indent=2), encoding="utf-8")
    (reports_dir / "training_vs_test_metrics.json").write_text(json.dumps(train_vs_test, indent=2), encoding="utf-8")
    (reports_dir / "confusion_matrix.json").write_text(json.dumps({"labels": VALID_CLASSES, "train": cls_train_cm, "test": cls_test_cm}, indent=2), encoding="utf-8")
    (reports_dir / "model_metadata.json").write_text(json.dumps({"split": {"train": len(train_idx), "test": len(test_idx)}, "models": model_config}, indent=2), encoding="utf-8")

    return train_vs_test


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    res = run_random_forest_pipeline(
        project_root / "data" / "processed" / "phase5",
        project_root / "reports" / "decision_tree",
        project_root / "models" / "random_forest",
        project_root / "reports" / "random_forest",
    )
    print(json.dumps(res, indent=2))

"""Phase 7 Decision Tree model training and evaluation for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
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


def run_decision_tree_pipeline(
    phase5_dir: Path,
    baseline_reports_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Train, evaluate, and save Phase 7 Decision Tree models."""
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

    # Decision Tree Regressor
    dt_reg = Pipeline([
        ("prep", build_preprocessor()),
        ("model", DecisionTreeRegressor(random_state=42)),
    ])
    dt_reg.fit(X_train, y_reg_train)

    reg_train_pred = dt_reg.predict(X_train)
    reg_test_pred = dt_reg.predict(X_test)

    reg_train_metrics = evaluate_regression(y_reg_train, reg_train_pred)
    reg_test_metrics = evaluate_regression(y_reg_test, reg_test_pred)

    # Decision Tree Classifier
    dt_cls = Pipeline([
        ("prep", build_preprocessor()),
        ("model", DecisionTreeClassifier(random_state=42)),
    ])
    dt_cls.fit(X_train, y_cls_train)

    cls_train_pred = dt_cls.predict(X_train)
    cls_test_pred = dt_cls.predict(X_test)

    cls_train_metrics, cls_train_cm = evaluate_classification(y_cls_train, cls_train_pred)
    cls_test_metrics, cls_test_cm = evaluate_classification(y_cls_test, cls_test_pred)

    # Save models
    joblib.dump(dt_reg, models_dir / "wine_decision_tree_regressor.joblib")
    joblib.dump(dt_cls, models_dir / "wine_decision_tree_classifier.joblib")

    model_config = {
        "decision_tree_regressor": {"random_state": 42, "max_depth": None},
        "decision_tree_classifier": {"random_state": 42, "max_depth": None},
    }
    (models_dir / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    # Save predictions
    pd.DataFrame({
        "record_index": test_idx,
        "y_true": y_reg_test,
        "dt_pred": reg_test_pred,
    }).to_csv(reports_dir / "regression_predictions.csv", index=False)

    pd.DataFrame({
        "record_index": test_idx,
        "y_true": y_cls_test,
        "dt_pred": cls_test_pred,
    }).to_csv(reports_dir / "classification_predictions.csv", index=False)

    # Load Phase 6 baselines for comparison
    base_reg = json.loads((baseline_reports_dir / "regression_metrics.json").read_text(encoding="utf-8"))
    base_cls = json.loads((baseline_reports_dir / "classification_metrics.json").read_text(encoding="utf-8"))

    reg_comp = pd.DataFrame([
        {"model": "DummyRegressor", **base_reg["dummy_regressor"]},
        {"model": "LinearRegression", **base_reg["linear_regression"]},
        {"model": "DecisionTreeRegressor", **reg_test_metrics},
    ])
    reg_comp.to_csv(reports_dir / "regression_model_comparison.csv", index=False)

    cls_comp = pd.DataFrame([
        {
            "model": "DummyClassifier",
            "accuracy": base_cls["dummy_classifier"]["accuracy"],
            "balanced_accuracy": base_cls["dummy_classifier"]["balanced_accuracy"],
            "macro_f1": base_cls["dummy_classifier"]["macro_f1"],
            "weighted_f1": base_cls["dummy_classifier"]["weighted_f1"],
        },
        {
            "model": "LogisticRegression",
            "accuracy": base_cls["logistic_regression"]["accuracy"],
            "balanced_accuracy": base_cls["logistic_regression"]["balanced_accuracy"],
            "macro_f1": base_cls["logistic_regression"]["macro_f1"],
            "weighted_f1": base_cls["logistic_regression"]["weighted_f1"],
        },
        {
            "model": "DecisionTreeClassifier",
            "accuracy": cls_test_metrics["accuracy"],
            "balanced_accuracy": cls_test_metrics["balanced_accuracy"],
            "macro_f1": cls_test_metrics["macro_f1"],
            "weighted_f1": cls_test_metrics["weighted_f1"],
        },
    ])
    cls_comp.to_csv(reports_dir / "classification_model_comparison.csv", index=False)

    # Save JSON reports
    reg_metrics_out = {"train": reg_train_metrics, "test": reg_test_metrics}
    cls_metrics_out = {"train": cls_train_metrics, "test": cls_test_metrics}
    train_vs_test = {
        "regression": {"train": reg_train_metrics, "test": reg_test_metrics},
        "classification": {
            "train": {k: v for k, v in cls_train_metrics.items() if k != "classification_report"},
            "test": {k: v for k, v in cls_test_metrics.items() if k != "classification_report"},
        },
    }
    cm_out = {"labels": VALID_CLASSES, "train": cls_train_cm, "test": cls_test_cm}
    metadata_out = {
        "split": {"train_records": int(len(train_idx)), "test_records": int(len(test_idx)), "random_state": 42},
        "features": FEATURE_COLUMNS,
        "models": model_config,
    }

    (reports_dir / "regression_metrics.json").write_text(json.dumps(reg_metrics_out, indent=2), encoding="utf-8")
    (reports_dir / "classification_metrics.json").write_text(json.dumps(cls_metrics_out, indent=2), encoding="utf-8")
    (reports_dir / "training_vs_test_metrics.json").write_text(json.dumps(train_vs_test, indent=2), encoding="utf-8")
    (reports_dir / "confusion_matrix.json").write_text(json.dumps(cm_out, indent=2), encoding="utf-8")
    (reports_dir / "model_metadata.json").write_text(json.dumps(metadata_out, indent=2), encoding="utf-8")

    return train_vs_test


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    res = run_decision_tree_pipeline(
        project_root / "data" / "processed" / "phase5",
        project_root / "reports" / "baseline",
        project_root / "models" / "decision_tree",
        project_root / "reports" / "decision_tree",
    )
    print(json.dumps(res, indent=2))

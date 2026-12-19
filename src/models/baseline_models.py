"""Phase 6 baseline model training and evaluation for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.dataset_audit import EXPECTED_FEATURES, TARGET_COLUMN
from src.features.feature_engineering import (
    CLASSIFICATION_TARGET,
    FEATURE_COLUMNS,
    VALID_CLASSES,
)


def build_preprocessor() -> ColumnTransformer:
    """Build ColumnTransformer for numeric scaling and wine_type one-hot encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), EXPECTED_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["wine_type"]),
        ]
    )


def create_aligned_split(
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create reproducible 80/20 stratified train/test indices aligned across tasks."""
    if len(reg_df) != len(cls_df):
        raise ValueError("Regression and classification datasets must have equal length.")
    indices = np.arange(len(cls_df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=cls_df[CLASSIFICATION_TARGET],
    )
    return train_idx, test_idx


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mse": round(mse, 4),
        "rmse": round(float(np.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_classification(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[dict[str, Any], list[list[int]]]:
    """Compute classification metrics and confusion matrix."""
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "classification_report": classification_report(
            y_true, y_pred, labels=VALID_CLASSES, output_dict=True, zero_division=0
        ),
    }
    cm = confusion_matrix(y_true, y_pred, labels=VALID_CLASSES).tolist()
    return metrics, cm


def run_baseline_pipeline(
    phase5_dir: Path,
    models_dir: Path,
    reports_dir: Path,
) -> dict[str, Any]:
    """Train, evaluate, and save Phase 6 baseline models."""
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

    # Regression models
    dummy_reg = Pipeline([("prep", build_preprocessor()), ("model", DummyRegressor(strategy="mean"))])
    lin_reg = Pipeline([("prep", build_preprocessor()), ("model", LinearRegression())])

    dummy_reg.fit(X_train, y_reg_train)
    lin_reg.fit(X_train, y_reg_train)

    pred_dummy_reg = dummy_reg.predict(X_test)
    pred_lin_reg = lin_reg.predict(X_test)

    reg_metrics = {
        "dummy_regressor": evaluate_regression(y_reg_test, pred_dummy_reg),
        "linear_regression": evaluate_regression(y_reg_test, pred_lin_reg),
    }

    # Classification models
    dummy_cls = Pipeline([("prep", build_preprocessor()), ("model", DummyClassifier(strategy="most_frequent"))])
    log_reg = Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression(max_iter=2000, random_state=42))])

    dummy_cls.fit(X_train, y_cls_train)
    log_reg.fit(X_train, y_cls_train)

    pred_dummy_cls = dummy_cls.predict(X_test)
    pred_log_cls = log_reg.predict(X_test)

    dummy_cls_metrics, dummy_cm = evaluate_classification(y_cls_test, pred_dummy_cls)
    log_cls_metrics, log_cm = evaluate_classification(y_cls_test, pred_log_cls)

    cls_metrics = {
        "dummy_classifier": dummy_cls_metrics,
        "logistic_regression": log_cls_metrics,
    }
    cm_data = {
        "labels": VALID_CLASSES,
        "dummy_classifier": dummy_cm,
        "logistic_regression": log_cm,
    }

    # Save models
    joblib.dump(dummy_reg, models_dir / "wine_dummy_regressor.joblib")
    joblib.dump(lin_reg, models_dir / "wine_linear_regression.joblib")
    joblib.dump(dummy_cls, models_dir / "wine_dummy_classifier.joblib")
    joblib.dump(log_reg, models_dir / "wine_logistic_regression.joblib")

    # Save predictions
    pd.DataFrame({
        "record_index": test_idx,
        "y_true": y_reg_test,
        "dummy_pred": pred_dummy_reg,
        "linear_regression_pred": pred_lin_reg,
    }).to_csv(reports_dir / "regression_predictions.csv", index=False)

    pd.DataFrame({
        "record_index": test_idx,
        "y_true": y_cls_test,
        "dummy_pred": pred_dummy_cls,
        "logistic_regression_pred": pred_log_cls,
    }).to_csv(reports_dir / "classification_predictions.csv", index=False)

    # Save JSON reports
    split_summary = {
        "total_records": int(len(reg_df)),
        "train_records": int(len(train_idx)),
        "test_records": int(len(test_idx)),
        "overlap_count": int(len(set(train_idx).intersection(set(test_idx)))),
        "random_state": 42,
        "stratified_on": CLASSIFICATION_TARGET,
    }
    model_metadata = {
        "regression_models": ["DummyRegressor(strategy='mean')", "LinearRegression()"],
        "classification_models": ["DummyClassifier(strategy='most_frequent')", "LogisticRegression(max_iter=2000, random_state=42)"],
        "features": FEATURE_COLUMNS,
    }

    (reports_dir / "regression_metrics.json").write_text(json.dumps(reg_metrics, indent=2), encoding="utf-8")
    (reports_dir / "classification_metrics.json").write_text(json.dumps(cls_metrics, indent=2), encoding="utf-8")
    (reports_dir / "confusion_matrices.json").write_text(json.dumps(cm_data, indent=2), encoding="utf-8")
    (reports_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    (reports_dir / "model_metadata.json").write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    return {
        "split_summary": split_summary,
        "regression_metrics": reg_metrics,
        "classification_metrics": {
            k: {m: v for m, v in d.items() if m != "classification_report"}
            for k, d in cls_metrics.items()
        },
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    summary = run_baseline_pipeline(
        project_root / "data" / "processed" / "phase5",
        project_root / "models" / "baseline",
        project_root / "reports" / "baseline",
    )
    print(json.dumps(summary, indent=2))

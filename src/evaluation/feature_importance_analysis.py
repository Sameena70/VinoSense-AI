"""Phase 11 Feature Importance & Model Interpretation for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.data.dataset_audit import EXPECTED_FEATURES, TARGET_COLUMN
from src.features.feature_engineering import CLASSIFICATION_TARGET, FEATURE_COLUMNS, VALID_CLASSES
from src.models.baseline_models import create_aligned_split


def map_transformed_to_original(transformed_name: str) -> str:
    """Map a ColumnTransformer output feature name back to its original feature."""
    if transformed_name.startswith("num__"):
        return transformed_name[len("num__"):]
    if transformed_name.startswith("cat__wine_type_"):
        return "wine_type"
    return transformed_name


def extract_native_importance(pipeline: Any, model_name: str) -> pd.DataFrame:
    """Extract native impurity-based feature_importances_ with exact transformed names."""
    names = list(pipeline.named_steps["prep"].get_feature_names_out())
    importances = pipeline.named_steps["model"].feature_importances_
    if len(names) != len(importances):
        raise ValueError(f"Mismatch between feature names ({len(names)}) and importances ({len(importances)})")
    df = pd.DataFrame({
        "model": model_name,
        "transformed_feature": names,
        "original_feature": [map_transformed_to_original(n) for n in names],
        "importance": importances,
    })
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def compute_permutation_df(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    scoring: str,
    model_name: str,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance on the test set for post-hoc interpretation."""
    res = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    df = pd.DataFrame({
        "model": model_name,
        "feature": list(X_test.columns),
        "importance_mean": res.importances_mean,
        "importance_std": res.importances_std,
        "scoring": scoring,
        "n_repeats": n_repeats,
    })
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def run_phase11_analysis(project_root: Path) -> dict[str, Any]:
    """Run Phase 11 feature importance, permutation importance, and interpretation."""
    phase5_dir = project_root / "data" / "processed" / "phase5"
    tuned_dir = project_root / "models" / "tuned"
    out_dir = project_root / "reports" / "feature_importance"
    out_dir.mkdir(parents=True, exist_ok=True)

    reg_df = pd.read_csv(phase5_dir / "wine_regression_dataset.csv")
    cls_df = pd.read_csv(phase5_dir / "wine_classification_dataset.csv")
    _, test_idx = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)

    X_test = reg_df.iloc[test_idx][FEATURE_COLUMNS]
    y_reg_test = reg_df.iloc[test_idx][TARGET_COLUMN].to_numpy()
    y_cls_test = cls_df.iloc[test_idx][CLASSIFICATION_TARGET].to_numpy()

    dt_reg = joblib.load(tuned_dir / "wine_tuned_decision_tree_regressor.joblib")
    rf_reg = joblib.load(tuned_dir / "wine_tuned_random_forest_regressor.joblib")
    dt_cls = joblib.load(tuned_dir / "wine_tuned_decision_tree_classifier.joblib")
    rf_cls = joblib.load(tuned_dir / "wine_tuned_random_forest_classifier.joblib")

    # Native impurity-based importance
    reg_imp = pd.concat([
        extract_native_importance(rf_reg, "TunedRandomForestRegressor"),
        extract_native_importance(dt_reg, "TunedDecisionTreeRegressor"),
    ], ignore_index=True)
    cls_imp = pd.concat([
        extract_native_importance(rf_cls, "TunedRandomForestClassifier"),
        extract_native_importance(dt_cls, "TunedDecisionTreeClassifier"),
    ], ignore_index=True)

    reg_imp.to_csv(out_dir / "regression_feature_importance.csv", index=False)
    cls_imp.to_csv(out_dir / "classification_feature_importance.csv", index=False)

    # Grouped original-feature importance
    grouped = (
        pd.concat([reg_imp.assign(task="regression"), cls_imp.assign(task="classification")], ignore_index=True)
        .groupby(["task", "model", "original_feature"], as_index=False)["importance"]
        .sum()
        .sort_values(["task", "model", "importance"], ascending=[True, True, False])
    )
    grouped.to_csv(out_dir / "grouped_feature_importance.csv", index=False)

    # Permutation importance (post-hoc on test set)
    perm_reg = pd.concat([
        compute_permutation_df(rf_reg, X_test, y_reg_test, "neg_root_mean_squared_error", "TunedRandomForestRegressor"),
        compute_permutation_df(dt_reg, X_test, y_reg_test, "neg_root_mean_squared_error", "TunedDecisionTreeRegressor"),
    ], ignore_index=True)
    perm_cls = pd.concat([
        compute_permutation_df(rf_cls, X_test, y_cls_test, "f1_macro", "TunedRandomForestClassifier"),
        compute_permutation_df(dt_cls, X_test, y_cls_test, "f1_macro", "TunedDecisionTreeClassifier"),
    ], ignore_index=True)

    perm_reg.to_csv(out_dir / "permutation_importance_regression.csv", index=False)
    perm_cls.to_csv(out_dir / "permutation_importance_classification.csv", index=False)

    # Representative predictions (5 actual test samples)
    rep_X = X_test.head(5).copy()
    rep_reg = rep_X.copy()
    rep_reg["actual_quality"] = y_reg_test[:5]
    rep_reg["rf_predicted_quality"] = rf_reg.predict(rep_X)
    rep_reg["dt_predicted_quality"] = dt_reg.predict(rep_X)
    rep_reg.to_csv(out_dir / "representative_regression_predictions.csv", index=False)

    rep_cls = rep_X.copy()
    rep_cls["actual_quality_class"] = y_cls_test[:5]
    rep_cls["rf_predicted_class"] = rf_cls.predict(rep_X)
    probs = rf_cls.predict_proba(rep_X)
    for idx, cls_name in enumerate(rf_cls.classes_):
        rep_cls[f"rf_prob_{cls_name}"] = probs[:, idx]
    rep_cls.to_csv(out_dir / "representative_classification_predictions.csv", index=False)

    # Summary JSONs
    rf_reg_top5 = reg_imp[reg_imp["model"] == "TunedRandomForestRegressor"].head(5)[["transformed_feature", "importance"]].to_dict(orient="records")
    rf_cls_top5 = cls_imp[cls_imp["model"] == "TunedRandomForestClassifier"].head(5)[["transformed_feature", "importance"]].to_dict(orient="records")

    comp_json = {
        "regression_rf_top5_native": rf_reg_top5,
        "classification_rf_top5_native": rf_cls_top5,
        "regression_rf_top5_permutation": perm_reg[perm_reg["model"] == "TunedRandomForestRegressor"].head(5)[["feature", "importance_mean", "importance_std"]].to_dict(orient="records"),
        "classification_rf_top5_permutation": perm_cls[perm_cls["model"] == "TunedRandomForestClassifier"].head(5)[["feature", "importance_mean", "importance_std"]].to_dict(orient="records"),
    }
    (out_dir / "feature_importance_comparison.json").write_text(json.dumps(comp_json, indent=2), encoding="utf-8")
    (out_dir / "feature_interpretation_summary.json").write_text(json.dumps({
        "top_regression_features": [r["transformed_feature"] for r in rf_reg_top5],
        "top_classification_features": [r["transformed_feature"] for r in rf_cls_top5],
        "causation_disclaimer": "Feature importance measures model reliance, not causal effect.",
    }, indent=2), encoding="utf-8")
    (out_dir / "feature_importance_metadata.json").write_text(json.dumps({
        "test_records": int(len(test_idx)),
        "permutation_repeats": 10,
        "random_state": 42,
        "regression_scoring": "neg_root_mean_squared_error",
        "classification_scoring": "f1_macro",
    }, indent=2), encoding="utf-8")

    return comp_json


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_phase11_analysis(root)
    print(json.dumps(res, indent=2))

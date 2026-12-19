"""Phase 10 Hyperparameter Tuning visualizations for VinoSense AI."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.dataset_audit import TARGET_COLUMN
from src.features.feature_engineering import FEATURE_COLUMNS, VALID_CLASSES
from src.models.baseline_models import create_aligned_split

sns.set_theme(style="whitegrid", context="notebook")


def generate_tuning_plots(
    phase5_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    out_dir: Path,
) -> list[Path]:
    """Generate all 9 Phase 10 hyperparameter tuning charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_sum = pd.read_csv(reports_dir / "cross_validation_summary.csv")
    cv_res = pd.read_csv(reports_dir / "cross_validation_results.csv")
    comp = pd.read_csv(reports_dir / "model_comparison.csv")
    tr_cv = json.loads((reports_dir / "training_vs_cv_analysis.json").read_text(encoding="utf-8"))
    final_m = json.loads((reports_dir / "final_test_metrics.json").read_text(encoding="utf-8"))

    outputs: list[Path] = []

    # 1. CV Score Comparison
    p1 = out_dir / "cv_score_comparison.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=cv_sum, x="model_name", y="best_cv_mean", hue="task", ax=ax, edgecolor="black")
    ax.set_title("5-Fold Cross-Validation Best Score by Model", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    outputs.append(p1)

    # 2. Original vs Tuned Test Performance
    p2 = out_dir / "original_vs_tuned_test_performance.png"
    reg_sub = comp[(comp["task"] == "regression") & (comp["model"].isin(["DecisionTreeRegressor", "TunedDecisionTreeRegressor", "RandomForestRegressor", "TunedRandomForestRegressor"]))]
    fig, ax = plt.subplots(figsize=(9, 5))
    reg_sub.set_index("model")[["rmse", "r2"]].plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Original vs. Tuned Regression Test Performance", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    outputs.append(p2)

    # 3. Decision Tree Parameter Sensitivity (max_depth)
    p3 = out_dir / "dt_parameter_sensitivity.png"
    dt_sub = cv_res[cv_res["model_name"] == "tuned_decision_tree_classifier"].copy()
    dt_sub["param_model__max_depth"] = dt_sub["param_model__max_depth"].fillna("None").astype(str)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=dt_sub, x="param_model__max_depth", y="mean_test_f1_macro", ax=ax)
    ax.set_title("Decision Tree Classifier: max_depth vs. CV Macro F1", fontsize=12, fontweight="bold")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("CV Macro F1")
    fig.tight_layout()
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    outputs.append(p3)

    # 4. Random Forest Parameter Sensitivity (n_estimators)
    p4 = out_dir / "rf_parameter_sensitivity.png"
    rf_sub = cv_res[cv_res["model_name"] == "tuned_random_forest_classifier"].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=rf_sub, x="param_model__n_estimators", y="mean_test_f1_macro", ax=ax)
    ax.set_title("Random Forest Classifier: n_estimators vs. CV Macro F1", fontsize=12, fontweight="bold")
    ax.set_xlabel("n_estimators")
    ax.set_ylabel("CV Macro F1")
    fig.tight_layout()
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    outputs.append(p4)

    # 5. Training vs CV Performance
    p5 = out_dir / "training_vs_cv_performance.png"
    df_tvcv = pd.DataFrame([
        {"model": k, "train_cv": v["train_cv_mean"], "val_cv": v["val_cv_mean"]}
        for k, v in tr_cv.items()
    ]).set_index("model")
    fig, ax = plt.subplots(figsize=(9, 5))
    df_tvcv.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Training CV vs. Validation CV Performance", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    outputs.append(p5)

    # 6. Regression Model Comparison (All 6)
    p6 = out_dir / "regression_model_comparison_all.png"
    reg_all = comp[comp["task"] == "regression"].set_index("model")[["mae", "rmse", "r2"]]
    fig, ax = plt.subplots(figsize=(10, 5))
    reg_all.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("All Regression Models Comparison (Phases 6–10)", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    outputs.append(p6)

    # 7. Classification Model Comparison (All 6)
    p7 = out_dir / "classification_model_comparison_all.png"
    cls_all = comp[comp["task"] == "classification"].set_index("model")[["accuracy", "balanced_accuracy", "macro_f1"]]
    fig, ax = plt.subplots(figsize=(10, 5))
    cls_all.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("All Classification Models Comparison (Phases 6–10)", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(p7, dpi=300)
    plt.close(fig)
    outputs.append(p7)

    # 8. Tuned RF Regression Actual vs Predicted
    p8 = out_dir / "tuned_rf_actual_vs_predicted.png"
    reg_df = pd.read_csv(phase5_dir / "wine_regression_dataset.csv")
    cls_df = pd.read_csv(phase5_dir / "wine_classification_dataset.csv")
    _, test_idx = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)
    X_test = reg_df.iloc[test_idx][FEATURE_COLUMNS]
    y_test = reg_df.iloc[test_idx][TARGET_COLUMN].to_numpy()
    rf_reg = joblib.load(models_dir / "wine_tuned_random_forest_regressor.joblib")
    y_pred = rf_reg.predict(X_test)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred, alpha=0.4, color="#264653", label="Tuned RandomForestRegressor")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=2, label="Ideal Fit")
    ax.set_title("Tuned Random Forest Regressor: Actual vs. Predicted", fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual Quality")
    ax.set_ylabel("Predicted Quality")
    ax.legend()
    fig.tight_layout()
    fig.savefig(p8, dpi=300)
    plt.close(fig)
    outputs.append(p8)

    # 9. Tuned RF Classification Confusion Matrix
    p9 = out_dir / "tuned_rf_confusion_matrix.png"
    cm = np.array(final_m["tuned_random_forest_classifier"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=VALID_CLASSES, yticklabels=VALID_CLASSES, ax=ax)
    ax.set_title("Tuned Random Forest Classifier: Test Confusion Matrix", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(p9, dpi=300)
    plt.close(fig)
    outputs.append(p9)

    return outputs


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    charts = generate_tuning_plots(
        root / "data" / "processed" / "phase5",
        root / "models" / "tuned",
        root / "reports" / "hyperparameter_tuning",
        root / "visualizations" / "hyperparameter_tuning",
    )
    print(f"Generated {len(charts)} tuning charts.")

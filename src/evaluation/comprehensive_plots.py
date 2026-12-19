"""Phase 12 Comprehensive Evaluation visualizations for VinoSense AI."""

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


def generate_comprehensive_plots(
    phase5_dir: Path,
    tuned_dir: Path,
    eval_dir: Path,
    out_dir: Path,
) -> list[Path]:
    """Generate all 11 Phase 12 comprehensive evaluation charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cv_res = pd.read_csv(eval_dir / "cross_validation_results.csv")
    reg_comp = pd.read_csv(eval_dir / "model_comparison_regression.csv")
    cls_comp = pd.read_csv(eval_dir / "model_comparison_classification.csv")
    final_m = json.loads((eval_dir / "final_test_metrics.json").read_text(encoding="utf-8"))

    outputs: list[Path] = []

    # 1. Regression CV comparison
    p1 = out_dir / "regression_cv_comparison.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(reg_comp["model"], reg_comp["cv_rmse_mean"], yerr=reg_comp["cv_rmse_std"], color="#457B9D", edgecolor="black", capsize=4)
    ax.set_title("Regression: 5-Fold CV RMSE (Mean ± Std)", fontsize=12, fontweight="bold")
    ax.set_ylabel("CV RMSE (Lower is Better)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    outputs.append(p1)

    # 2. Classification CV comparison
    p2 = out_dir / "classification_cv_comparison.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(cls_comp["model"], cls_comp["cv_macro_f1_mean"], yerr=cls_comp["cv_macro_f1_std"], color="#2A9D8F", edgecolor="black", capsize=4)
    ax.set_title("Classification: 5-Fold CV Macro F1 (Mean ± Std)", fontsize=12, fontweight="bold")
    ax.set_ylabel("CV Macro F1 (Higher is Better)")
    ax.set_ylim(0, 0.8)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    outputs.append(p2)

    # 3. Regression test metric comparison
    p3 = out_dir / "regression_test_comparison.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    reg_comp.set_index("model")[["test_mae", "test_rmse", "test_r2"]].plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Regression: Final Test Metrics Comparison", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    outputs.append(p3)

    # 4. Classification test metric comparison
    p4 = out_dir / "classification_test_comparison.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    cls_comp.set_index("model")[["test_accuracy", "test_balanced_accuracy", "test_macro_f1"]].plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Classification: Final Test Metrics Comparison", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 0.8)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    outputs.append(p4)

    # 5. CV score variability
    p5 = out_dir / "cv_score_variability.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=cv_res[cv_res["task"] == "regression"], x="model", y="val_score", ax=axes[0])
    axes[0].set_title("Regression CV RMSE Variability", fontsize=11, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)
    sns.boxplot(data=cv_res[cv_res["task"] == "classification"], x="model", y="val_score", ax=axes[1])
    axes[1].set_title("Classification CV Macro F1 Variability", fontsize=11, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    outputs.append(p5)

    # 6. Train-CV performance gaps
    p6 = out_dir / "train_cv_performance_gaps.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    reg_comp.set_index("model")[["train_rmse", "cv_rmse_mean", "test_rmse"]].plot(kind="bar", ax=axes[0], edgecolor="black")
    axes[0].set_title("Regression: Train vs. CV vs. Test RMSE", fontsize=11, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)
    cls_comp.set_index("model")[["train_macro_f1", "cv_macro_f1_mean", "test_macro_f1"]].plot(kind="bar", ax=axes[1], edgecolor="black")
    axes[1].set_title("Classification: Train vs. CV vs. Test Macro F1", fontsize=11, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    outputs.append(p6)

    # 7 & 8. Tuned RF Regression Residuals & Actual vs Predicted
    reg_df = pd.read_csv(phase5_dir / "wine_regression_dataset.csv")
    cls_df = pd.read_csv(phase5_dir / "wine_classification_dataset.csv")
    _, test_idx = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)
    X_test = reg_df.iloc[test_idx][FEATURE_COLUMNS]
    y_test = reg_df.iloc[test_idx][TARGET_COLUMN].to_numpy()
    rf_reg = joblib.load(tuned_dir / "wine_tuned_random_forest_regressor.joblib")
    y_pred = rf_reg.predict(X_test)

    p7 = out_dir / "best_regression_residuals.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(y_test - y_pred, kde=True, color="#8B1E3F", ax=ax)
    ax.axvline(0, color="black", linestyle="--")
    ax.set_title("Tuned Random Forest Regressor: Test Residuals", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(p7, dpi=300)
    plt.close(fig)
    outputs.append(p7)

    p8 = out_dir / "best_regression_actual_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, y_pred, alpha=0.4, color="#1D3557")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=2)
    ax.set_title("Tuned Random Forest Regressor: Actual vs. Predicted", fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual Quality")
    ax.set_ylabel("Predicted Quality")
    fig.tight_layout()
    fig.savefig(p8, dpi=300)
    plt.close(fig)
    outputs.append(p8)

    # 9. Classification Confusion Matrices (Original vs Tuned RF)
    p9 = out_dir / "classification_confusion_matrices.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in [
        (axes[0], "RandomForestClassifier", "Original RandomForestClassifier"),
        (axes[1], "TunedRandomForestClassifier", "Tuned RandomForestClassifier"),
    ]:
        cm = np.array(final_m["classification"][key]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=VALID_CLASSES, yticklabels=VALID_CLASSES, ax=ax)
        ax.set_title(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(p9, dpi=300)
    plt.close(fig)
    outputs.append(p9)

    # 10. Classification Class-wise Performance (Tuned RF)
    p10 = out_dir / "classification_class_wise_performance.png"
    rep = final_m["classification"]["TunedRandomForestClassifier"]["classification_report"]
    cdf = pd.DataFrame({c: rep[c] for c in VALID_CLASSES}).T[["precision", "recall", "f1-score"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    cdf.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Tuned Random Forest Classifier: Class-wise Test Performance", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p10, dpi=300)
    plt.close(fig)
    outputs.append(p10)

    # 11. Original vs Tuned Model Comparison
    p11 = out_dir / "original_vs_tuned_comparison.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    reg_sub = reg_comp[reg_comp["model"].isin(["DecisionTreeRegressor", "TunedDecisionTreeRegressor", "RandomForestRegressor", "TunedRandomForestRegressor"])].set_index("model")[["cv_rmse_mean", "test_rmse"]]
    reg_sub.plot(kind="bar", ax=axes[0], edgecolor="black")
    axes[0].set_title("Regression: Original vs. Tuned RMSE", fontsize=11, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=20)
    cls_sub = cls_comp[cls_comp["model"].isin(["DecisionTreeClassifier", "TunedDecisionTreeClassifier", "RandomForestClassifier", "TunedRandomForestClassifier"])].set_index("model")[["cv_macro_f1_mean", "test_macro_f1"]]
    cls_sub.plot(kind="bar", ax=axes[1], edgecolor="black")
    axes[1].set_title("Classification: Original vs. Tuned Macro F1", fontsize=11, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(p11, dpi=300)
    plt.close(fig)
    outputs.append(p11)

    return outputs


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    charts = generate_comprehensive_plots(
        root / "data" / "processed" / "phase5",
        root / "models" / "tuned",
        root / "reports" / "comprehensive_evaluation",
        root / "visualizations" / "comprehensive_evaluation",
    )
    print(f"Generated {len(charts)} comprehensive evaluation charts.")

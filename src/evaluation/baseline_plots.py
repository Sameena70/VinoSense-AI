"""Baseline model evaluation visualizations for VinoSense AI (Phase 6)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def generate_baseline_plots(reports_dir: Path, out_dir: Path) -> list[Path]:
    """Generate all Phase 6 baseline evaluation charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reg_preds = pd.read_csv(reports_dir / "regression_predictions.csv")
    reg_metrics = json.loads((reports_dir / "regression_metrics.json").read_text(encoding="utf-8"))
    cls_metrics = json.loads((reports_dir / "classification_metrics.json").read_text(encoding="utf-8"))
    cm_data = json.loads((reports_dir / "confusion_matrices.json").read_text(encoding="utf-8"))

    outputs: list[Path] = []

    # 1. Regression Actual vs Predicted
    p1 = out_dir / "regression_actual_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(reg_preds["y_true"], reg_preds["linear_regression_pred"], alpha=0.4, color="#457B9D", label="LinearRegression")
    lims = [min(reg_preds["y_true"].min(), reg_preds["linear_regression_pred"].min()), max(reg_preds["y_true"].max(), reg_preds["linear_regression_pred"].max())]
    ax.plot(lims, lims, "r--", lw=2, label="Ideal Fit")
    ax.set_title("Linear Regression: Actual vs. Predicted Quality", fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual Quality")
    ax.set_ylabel("Predicted Quality")
    ax.legend()
    fig.tight_layout()
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    outputs.append(p1)

    # 2. Regression Residual Distribution
    p2 = out_dir / "regression_residuals.png"
    residuals = reg_preds["y_true"] - reg_preds["linear_regression_pred"]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, kde=True, color="#8B1E3F", ax=ax)
    ax.axvline(0, color="black", linestyle="--", lw=1.5)
    ax.set_title("Linear Regression: Residual Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Residual (Actual - Predicted)")
    fig.tight_layout()
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    outputs.append(p2)

    # 3. Regression Baseline Comparison
    p3 = out_dir / "regression_baseline_comparison.png"
    df_reg = pd.DataFrame(reg_metrics).T[["mae", "rmse", "r2"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    df_reg.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Regression Baseline Model Comparison", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    outputs.append(p3)

    # 4. Classification Confusion Matrices
    p4 = out_dir / "classification_confusion_matrices.png"
    labels = cm_data["labels"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, title in [
        (axes[0], "dummy_classifier", "DummyClassifier (Most Frequent)"),
        (axes[1], "logistic_regression", "LogisticRegression"),
    ]:
        sns.heatmap(np.array(cm_data[key]), annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    outputs.append(p4)

    # 5. Classification Class-wise Performance (LogisticRegression)
    p5 = out_dir / "classification_class_wise_performance.png"
    rep = cls_metrics["logistic_regression"]["classification_report"]
    cls_df = pd.DataFrame({c: rep[c] for c in labels}).T[["precision", "recall", "f1-score"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    cls_df.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Logistic Regression: Class-wise Performance", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    outputs.append(p5)

    # 6. Classification Baseline Comparison
    p6 = out_dir / "classification_baseline_comparison.png"
    comp_df = pd.DataFrame({
        "DummyClassifier": [
            cls_metrics["dummy_classifier"]["accuracy"],
            cls_metrics["dummy_classifier"]["balanced_accuracy"],
            cls_metrics["dummy_classifier"]["macro_f1"],
        ],
        "LogisticRegression": [
            cls_metrics["logistic_regression"]["accuracy"],
            cls_metrics["logistic_regression"]["balanced_accuracy"],
            cls_metrics["logistic_regression"]["macro_f1"],
        ],
    }, index=["Accuracy", "Balanced Accuracy", "Macro F1"])
    fig, ax = plt.subplots(figsize=(8, 5))
    comp_df.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Classification Baseline Model Comparison", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    outputs.append(p6)

    return outputs


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    charts = generate_baseline_plots(
        project_root / "reports" / "baseline",
        project_root / "visualizations" / "baseline",
    )
    print(f"Generated {len(charts)} baseline charts.")

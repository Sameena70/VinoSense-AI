"""Decision Tree evaluation visualizations for VinoSense AI (Phase 7)."""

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


def generate_decision_tree_plots(reports_dir: Path, out_dir: Path) -> list[Path]:
    """Generate all Phase 7 Decision Tree evaluation charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reg_preds = pd.read_csv(reports_dir / "regression_predictions.csv")
    reg_comp = pd.read_csv(reports_dir / "regression_model_comparison.csv").set_index("model")
    cls_comp = pd.read_csv(reports_dir / "classification_model_comparison.csv").set_index("model")
    tvt = json.loads((reports_dir / "training_vs_test_metrics.json").read_text(encoding="utf-8"))
    cls_metrics = json.loads((reports_dir / "classification_metrics.json").read_text(encoding="utf-8"))
    cm_data = json.loads((reports_dir / "confusion_matrix.json").read_text(encoding="utf-8"))

    outputs: list[Path] = []

    # 1. Regression Actual vs Predicted
    p1 = out_dir / "dt_regression_actual_vs_predicted.png"
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(reg_preds["y_true"], reg_preds["dt_pred"], alpha=0.4, color="#2A9D8F", label="DecisionTreeRegressor")
    lims = [min(reg_preds["y_true"].min(), reg_preds["dt_pred"].min()), max(reg_preds["y_true"].max(), reg_preds["dt_pred"].max())]
    ax.plot(lims, lims, "r--", lw=2, label="Ideal Fit")
    ax.set_title("Decision Tree Regressor: Actual vs. Predicted Quality", fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual Quality")
    ax.set_ylabel("Predicted Quality")
    ax.legend()
    fig.tight_layout()
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    outputs.append(p1)

    # 2. Regression Residuals
    p2 = out_dir / "dt_regression_residuals.png"
    residuals = reg_preds["y_true"] - reg_preds["dt_pred"]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(residuals, kde=True, color="#E76F51", ax=ax)
    ax.axvline(0, color="black", linestyle="--", lw=1.5)
    ax.set_title("Decision Tree Regressor: Residual Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Residual (Actual - Predicted)")
    fig.tight_layout()
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    outputs.append(p2)

    # 3. Regression Train vs Test
    p3 = out_dir / "dt_regression_train_vs_test.png"
    df_reg_tvt = pd.DataFrame(tvt["regression"])[["train", "test"]].loc[["mae", "rmse", "r2"]]
    fig, ax = plt.subplots(figsize=(7, 5))
    df_reg_tvt.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Decision Tree Regressor: Train vs. Test Performance", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    outputs.append(p3)

    # 4. Regression Baseline Comparison
    p4 = out_dir / "dt_regression_baseline_comparison.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    reg_comp[["mae", "rmse", "r2"]].plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Regression: Decision Tree vs. Phase 6 Baselines", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    outputs.append(p4)

    # 5. Classification Confusion Matrix (Test)
    p5 = out_dir / "dt_classification_confusion_matrix.png"
    labels = cm_data["labels"]
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(np.array(cm_data["test"]), annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title("Decision Tree Classifier: Test Confusion Matrix", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    outputs.append(p5)

    # 6. Classification Class-wise Performance
    p6 = out_dir / "dt_classification_class_wise.png"
    rep = cls_metrics["test"]["classification_report"]
    cls_df = pd.DataFrame({c: rep[c] for c in labels}).T[["precision", "recall", "f1-score"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    cls_df.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Decision Tree Classifier: Class-wise Test Performance", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p6, dpi=300)
    plt.close(fig)
    outputs.append(p6)

    # 7. Classification Train vs Test
    p7 = out_dir / "dt_classification_train_vs_test.png"
    df_cls_tvt = pd.DataFrame(tvt["classification"])[["train", "test"]].loc[["accuracy", "balanced_accuracy", "macro_f1"]]
    fig, ax = plt.subplots(figsize=(7, 5))
    df_cls_tvt.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Decision Tree Classifier: Train vs. Test Performance", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p7, dpi=300)
    plt.close(fig)
    outputs.append(p7)

    # 8. Classification Baseline Comparison
    p8 = out_dir / "dt_classification_baseline_comparison.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    cls_comp[["accuracy", "balanced_accuracy", "macro_f1"]].plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Classification: Decision Tree vs. Phase 6 Baselines", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p8, dpi=300)
    plt.close(fig)
    outputs.append(p8)

    return outputs


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    charts = generate_decision_tree_plots(
        project_root / "reports" / "decision_tree",
        project_root / "visualizations" / "decision_tree",
    )
    print(f"Generated {len(charts)} Decision Tree charts.")

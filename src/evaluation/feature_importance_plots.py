"""Phase 11 Feature Importance & Tree Interpretation visualizations."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.tree import plot_tree

from src.features.feature_engineering import VALID_CLASSES

sns.set_theme(style="whitegrid", context="notebook")


def generate_feature_importance_plots(
    tuned_dir: Path,
    fi_dir: Path,
    out_dir: Path,
) -> list[Path]:
    """Generate all 10 Phase 11 feature importance and tree structure charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    reg_imp = pd.read_csv(fi_dir / "regression_feature_importance.csv")
    cls_imp = pd.read_csv(fi_dir / "classification_feature_importance.csv")
    perm_reg = pd.read_csv(fi_dir / "permutation_importance_regression.csv")
    perm_cls = pd.read_csv(fi_dir / "permutation_importance_classification.csv")
    grouped = pd.read_csv(fi_dir / "grouped_feature_importance.csv")

    outputs: list[Path] = []

    # 1–4. Native Impurity-Based Importance
    for df, model_name, fname, title in [
        (reg_imp, "TunedRandomForestRegressor", "rf_regression_importance.png", "Tuned Random Forest Regressor: Feature Importance"),
        (cls_imp, "TunedRandomForestClassifier", "rf_classification_importance.png", "Tuned Random Forest Classifier: Feature Importance"),
        (reg_imp, "TunedDecisionTreeRegressor", "dt_regression_importance.png", "Tuned Decision Tree Regressor: Feature Importance"),
        (cls_imp, "TunedDecisionTreeClassifier", "dt_classification_importance.png", "Tuned Decision Tree Classifier: Feature Importance"),
    ]:
        sub = df[df["model"] == model_name]
        p = out_dir / fname
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.barplot(data=sub, x="importance", y="transformed_feature", color="#2A9D8F", edgecolor="black", ax=ax)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Impurity-Based Importance")
        ax.set_ylabel("Transformed Feature")
        fig.tight_layout()
        fig.savefig(p, dpi=300)
        plt.close(fig)
        outputs.append(p)

    # 5 & 6. Permutation Importance
    for df, model_name, fname, title, xlabel in [
        (perm_reg, "TunedRandomForestRegressor", "rf_regression_permutation_importance.png", "Tuned RF Regressor: Permutation Importance (Test Set)", "Mean RMSE Increase"),
        (perm_cls, "TunedRandomForestClassifier", "rf_classification_permutation_importance.png", "Tuned RF Classifier: Permutation Importance (Test Set)", "Mean Macro F1 Decrease"),
    ]:
        sub = df[df["model"] == model_name]
        p = out_dir / fname
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(sub["feature"][::-1], sub["importance_mean"][::-1], xerr=sub["importance_std"][::-1], color="#457B9D", edgecolor="black")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel)
        fig.tight_layout()
        fig.savefig(p, dpi=300)
        plt.close(fig)
        outputs.append(p)

    # 7. Native vs Permutation Comparison (RF Classification)
    p7 = out_dir / "native_vs_permutation_comparison.png"
    nat_g = grouped[(grouped["task"] == "classification") & (grouped["model"] == "TunedRandomForestClassifier")][["original_feature", "importance"]]
    perm_g = perm_cls[perm_cls["model"] == "TunedRandomForestClassifier"][["feature", "importance_mean"]].rename(columns={"feature": "original_feature"})
    merged = nat_g.merge(perm_g, on="original_feature").set_index("original_feature")
    merged_norm = merged / merged.max()
    fig, ax = plt.subplots(figsize=(10, 6))
    merged_norm.plot(kind="barh", ax=ax, edgecolor="black")
    ax.set_title("Normalized Native vs. Permutation Importance (Tuned RF Classifier)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Normalized Importance (Relative to Max)")
    fig.tight_layout()
    fig.savefig(p7, dpi=300)
    plt.close(fig)
    outputs.append(p7)

    # 8. Grouped Original-Feature Importance
    p8 = out_dir / "grouped_original_feature_importance.png"
    g_rf = grouped[grouped["model"].isin(["TunedRandomForestRegressor", "TunedRandomForestClassifier"])]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=g_rf, x="importance", y="original_feature", hue="task", edgecolor="black", ax=ax)
    ax.set_title("Grouped Original-Feature Importance (Tuned Random Forests)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Grouped Importance")
    ax.set_ylabel("Original Feature")
    fig.tight_layout()
    fig.savefig(p8, dpi=300)
    plt.close(fig)
    outputs.append(p8)

    # 9 & 10. Tuned Decision Tree Structures (max_depth=3 display)
    for model_fname, out_fname, title, cls_names in [
        ("wine_tuned_decision_tree_regressor.joblib", "tuned_regression_tree_structure.png", "Tuned Decision Tree Regressor (Truncated View: max_depth=3)", None),
        ("wine_tuned_decision_tree_classifier.joblib", "tuned_classification_tree_structure.png", "Tuned Decision Tree Classifier (Truncated View: max_depth=3)", VALID_CLASSES),
    ]:
        pipe = joblib.load(tuned_dir / model_fname)
        f_names = list(pipe.named_steps["prep"].get_feature_names_out())
        p_tree = out_dir / out_fname
        fig, ax = plt.subplots(figsize=(18, 9))
        plot_tree(pipe.named_steps["model"], max_depth=3, feature_names=f_names, class_names=cls_names, filled=True, rounded=True, fontsize=7, ax=ax)
        ax.set_title(title, fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(p_tree, dpi=300)
        plt.close(fig)
        outputs.append(p_tree)

    return outputs


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    charts = generate_feature_importance_plots(
        root / "models" / "tuned",
        root / "reports" / "feature_importance",
        root / "visualizations" / "feature_importance",
    )
    print(f"Generated {len(charts)} feature importance charts.")

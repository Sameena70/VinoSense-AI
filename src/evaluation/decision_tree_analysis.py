"""Phase 8 Decision Tree visualization, complexity, and overfitting analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

from src.data.dataset_audit import TARGET_COLUMN
from src.features.feature_engineering import CLASSIFICATION_TARGET, FEATURE_COLUMNS, VALID_CLASSES
from src.models.baseline_models import build_preprocessor, create_aligned_split


def extract_tree_complexity(pipeline: Pipeline, name: str, train_samples: int) -> dict[str, Any]:
    """Extract structural complexity metrics from a fitted Decision Tree pipeline."""
    tree = pipeline.named_steps["model"].tree_
    is_leaf = tree.children_left == -1
    leaf_samples = tree.n_node_samples[is_leaf]
    return {
        "name": name,
        "depth": int(tree.max_depth),
        "n_leaves": int(tree.n_leaves),
        "total_nodes": int(tree.node_count),
        "n_features_used": int(pipeline.named_steps["model"].n_features_in_),
        "training_samples": int(train_samples),
        "leaf_samples_min": int(leaf_samples.min()),
        "leaf_samples_median": float(np.median(leaf_samples)),
        "leaf_samples_max": int(leaf_samples.max()),
    }


def render_tree_visualizations(
    reg_pipe: Pipeline,
    cls_pipe: Pipeline,
    out_dir: Path,
) -> list[Path]:
    """Render full and depth-limited (max_depth=3) tree visualizations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_names = list(reg_pipe.named_steps["prep"].get_feature_names_out())

    configs = [
        (reg_pipe.named_steps["model"], None, "Decision Tree Regressor (Full Tree)", out_dir / "regression_tree_full.png", (20, 12), None),
        (cls_pipe.named_steps["model"], VALID_CLASSES, "Decision Tree Classifier (Full Tree)", out_dir / "classification_tree_full.png", (20, 12), None),
        (reg_pipe.named_steps["model"], None, "Decision Tree Regressor (Truncated View: max_depth=3)", out_dir / "regression_tree_readable.png", (18, 9), 3),
        (cls_pipe.named_steps["model"], VALID_CLASSES, "Decision Tree Classifier (Truncated View: max_depth=3)", out_dir / "classification_tree_readable.png", (18, 9), 3),
    ]

    paths: list[Path] = []
    for model, class_names, title, path, figsize, max_d in configs:
        fig, ax = plt.subplots(figsize=figsize)
        plot_tree(
            model,
            max_depth=max_d,
            feature_names=feature_names,
            class_names=class_names,
            filled=True,
            rounded=True,
            fontsize=7 if max_d is not None else 4,
            ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(path, dpi=250 if max_d is None else 300)
        plt.close(fig)
        paths.append(path)
    return paths


def run_complexity_experiments(
    reg_df: pd.DataFrame,
    cls_df: pd.DataFrame,
    train_idx: np.ndarray,
    exp_models_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run controlled complexity experiments strictly on the Phase 6 training set."""
    exp_models_dir.mkdir(parents=True, exist_ok=True)

    X_orig_train = reg_df.iloc[train_idx][FEATURE_COLUMNS]
    y_reg_orig_train = reg_df.iloc[train_idx][TARGET_COLUMN].to_numpy()
    y_cls_orig_train = cls_df.iloc[train_idx][CLASSIFICATION_TARGET].to_numpy()

    sub_idx = np.arange(len(train_idx))
    tr_sub, val_sub = train_test_split(
        sub_idx, test_size=0.2, random_state=42, stratify=y_cls_orig_train
    )

    X_tr, X_val = X_orig_train.iloc[tr_sub], X_orig_train.iloc[val_sub]
    y_reg_tr, y_reg_val = y_reg_orig_train[tr_sub], y_reg_orig_train[val_sub]
    y_cls_tr, y_cls_val = y_cls_orig_train[tr_sub], y_cls_orig_train[val_sub]

    depths = [2, 3, 5, 8, None]
    min_leaves = [1, 2, 5, 10]
    rows: list[dict[str, Any]] = []

    best_reg_r2 = -np.inf
    best_reg_pipe = None
    best_reg_params: dict[str, Any] = {}

    best_cls_f1 = -np.inf
    best_cls_pipe = None
    best_cls_params: dict[str, Any] = {}

    for d in depths:
        for ml in min_leaves:
            # Regression
            r_pipe = Pipeline([
                ("prep", build_preprocessor()),
                ("model", DecisionTreeRegressor(max_depth=d, min_samples_leaf=ml, random_state=42)),
            ])
            r_pipe.fit(X_tr, y_reg_tr)
            r_tr_r2 = float(r2_score(y_reg_tr, r_pipe.predict(X_tr)))
            r_val_r2 = float(r2_score(y_reg_val, r_pipe.predict(X_val)))
            r_val_mae = float(mean_absolute_error(y_reg_val, r_pipe.predict(X_val)))
            r_tree = r_pipe.named_steps["model"].tree_
            rows.append({
                "task": "regression",
                "max_depth": str(d),
                "min_samples_leaf": ml,
                "actual_depth": int(r_tree.max_depth),
                "n_leaves": int(r_tree.n_leaves),
                "total_nodes": int(r_tree.node_count),
                "train_score": round(r_tr_r2, 4),
                "val_score": round(r_val_r2, 4),
                "val_secondary": round(r_val_mae, 4),
                "gap": round(r_tr_r2 - r_val_r2, 4),
            })
            if r_val_r2 > best_reg_r2:
                best_reg_r2 = r_val_r2
                best_reg_pipe = r_pipe
                best_reg_params = {"max_depth": d, "min_samples_leaf": ml, "val_r2": round(r_val_r2, 4)}

            # Classification
            c_pipe = Pipeline([
                ("prep", build_preprocessor()),
                ("model", DecisionTreeClassifier(max_depth=d, min_samples_leaf=ml, random_state=42)),
            ])
            c_pipe.fit(X_tr, y_cls_tr)
            c_tr_f1 = float(f1_score(y_cls_tr, c_pipe.predict(X_tr), average="macro", zero_division=0))
            c_val_f1 = float(f1_score(y_cls_val, c_pipe.predict(X_val), average="macro", zero_division=0))
            c_val_acc = float(accuracy_score(y_cls_val, c_pipe.predict(X_val)))
            c_tree = c_pipe.named_steps["model"].tree_
            rows.append({
                "task": "classification",
                "max_depth": str(d),
                "min_samples_leaf": ml,
                "actual_depth": int(c_tree.max_depth),
                "n_leaves": int(c_tree.n_leaves),
                "total_nodes": int(c_tree.node_count),
                "train_score": round(c_tr_f1, 4),
                "val_score": round(c_val_f1, 4),
                "val_secondary": round(c_val_acc, 4),
                "gap": round(c_tr_f1 - c_val_f1, 4),
            })
            if c_val_f1 > best_cls_f1:
                best_cls_f1 = c_val_f1
                best_cls_pipe = c_pipe
                best_cls_params = {"max_depth": d, "min_samples_leaf": ml, "val_macro_f1": round(c_val_f1, 4)}

    joblib.dump(best_reg_pipe, exp_models_dir / "candidate_dt_regressor.joblib")
    joblib.dump(best_cls_pipe, exp_models_dir / "candidate_dt_classifier.joblib")

    val_summary = {
        "experiment_train_records": int(len(tr_sub)),
        "experiment_val_records": int(len(val_sub)),
        "best_regression_candidate": best_reg_params,
        "best_classification_candidate": best_cls_params,
    }
    return pd.DataFrame(rows), val_summary


def render_overfitting_plots(
    complexity: dict[str, Any],
    exp_df: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    """Render overfitting, complexity, and experiment validation charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # 1. Tree Complexity Summary
    p1 = out_dir / "tree_complexity_summary.png"
    df_c = pd.DataFrame([complexity["regressor"], complexity["classifier"]]).set_index("name")[["depth", "n_leaves", "total_nodes"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    df_c.plot(kind="bar", ax=ax, edgecolor="black")
    ax.set_title("Phase 7 Decision Tree Structural Complexity", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    paths.append(p1)

    # 2. Complexity Experiment Curves (min_samples_leaf=5)
    p2 = out_dir / "complexity_experiment_curves.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, task, ylabel in [
        (axes[0], "regression", "R² Score"),
        (axes[1], "classification", "Macro F1 Score"),
    ]:
        sub = exp_df[(exp_df["task"] == task) & (exp_df["min_samples_leaf"] == 5)]
        ax.plot(sub["max_depth"], sub["train_score"], marker="o", label="Train")
        ax.plot(sub["max_depth"], sub["val_score"], marker="s", label="Validation")
        ax.set_title(f"{task.capitalize()}: Depth vs. Generalization", fontsize=11, fontweight="bold")
        ax.set_xlabel("max_depth (min_samples_leaf=5)")
        ax.set_ylabel(ylabel)
        ax.legend()
    fig.tight_layout()
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    paths.append(p2)

    return paths


def run_phase8_analysis(project_root: Path) -> dict[str, Any]:
    """Execute Phase 8 tree visualization, complexity, and overfitting analysis."""
    phase5_dir = project_root / "data" / "processed" / "phase5"
    dt_models_dir = project_root / "models" / "decision_tree"
    analysis_dir = project_root / "reports" / "decision_tree_analysis"
    struct_vis_dir = project_root / "visualizations" / "decision_tree" / "structure"
    overfit_vis_dir = project_root / "visualizations" / "decision_tree" / "overfitting"

    analysis_dir.mkdir(parents=True, exist_ok=True)

    reg_pipe = joblib.load(dt_models_dir / "wine_decision_tree_regressor.joblib")
    cls_pipe = joblib.load(dt_models_dir / "wine_decision_tree_classifier.joblib")

    reg_df = pd.read_csv(phase5_dir / "wine_regression_dataset.csv")
    cls_df = pd.read_csv(phase5_dir / "wine_classification_dataset.csv")
    train_idx, test_idx = create_aligned_split(reg_df, cls_df, test_size=0.2, random_state=42)

    complexity = {
        "regressor": extract_tree_complexity(reg_pipe, "DecisionTreeRegressor", len(train_idx)),
        "classifier": extract_tree_complexity(cls_pipe, "DecisionTreeClassifier", len(train_idx)),
    }
    (analysis_dir / "tree_complexity.json").write_text(json.dumps(complexity, indent=2), encoding="utf-8")

    render_tree_visualizations(reg_pipe, cls_pipe, struct_vis_dir)

    exp_df, val_summary = run_complexity_experiments(
        reg_df, cls_df, train_idx, dt_models_dir / "experiments"
    )
    exp_df.to_csv(analysis_dir / "complexity_experiment_results.csv", index=False)
    (analysis_dir / "validation_comparison.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")

    tvt = json.loads((project_root / "reports" / "decision_tree" / "training_vs_test_metrics.json").read_text(encoding="utf-8"))
    (analysis_dir / "overfitting_analysis.json").write_text(json.dumps(tvt, indent=2), encoding="utf-8")

    meta = {
        "test_set_excluded_from_experiments": True,
        "phase6_test_records": int(len(test_idx)),
        "graphviz_used": False,
        "visualization_backend": "sklearn.tree.plot_tree (Matplotlib)",
    }
    (analysis_dir / "analysis_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    render_overfitting_plots(complexity, exp_df, overfit_vis_dir)

    return {"complexity": complexity, "validation_summary": val_summary}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    res = run_phase8_analysis(root)
    print(json.dumps(res, indent=2))

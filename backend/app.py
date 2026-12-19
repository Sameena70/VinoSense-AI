"""FastAPI backend for VinoSense AI Dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_ORDER = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
    "wine_type",
]

models: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load serialized tuned Random Forest pipelines once at startup."""
    reg_path = PROJECT_ROOT / "models" / "tuned" / "wine_tuned_random_forest_regressor.joblib"
    cls_path = PROJECT_ROOT / "models" / "tuned" / "wine_tuned_random_forest_classifier.joblib"
    models["regressor"] = joblib.load(reg_path)
    models["classifier"] = joblib.load(cls_path)
    yield
    models.clear()


app = FastAPI(title="VinoSense AI API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WinePredictionInput(BaseModel):
    fixed_acidity: float = Field(..., ge=3.0, le=17.0)
    volatile_acidity: float = Field(..., ge=0.05, le=2.0)
    citric_acid: float = Field(..., ge=0.0, le=2.0)
    residual_sugar: float = Field(..., ge=0.5, le=70.0)
    chlorides: float = Field(..., ge=0.005, le=0.7)
    free_sulfur_dioxide: float = Field(..., ge=1.0, le=300.0)
    total_sulfur_dioxide: float = Field(..., ge=5.0, le=450.0)
    density: float = Field(..., ge=0.98, le=1.05)
    pH: float = Field(..., ge=2.5, le=4.2)
    sulphates: float = Field(..., ge=0.2, le=2.5)
    alcohol: float = Field(..., ge=7.5, le=15.5)
    wine_type: Literal["red", "white"]


def _to_model_df(payload: WinePredictionInput) -> pd.DataFrame:
    row = {
        "fixed acidity": payload.fixed_acidity,
        "volatile acidity": payload.volatile_acidity,
        "citric acid": payload.citric_acid,
        "residual sugar": payload.residual_sugar,
        "chlorides": payload.chlorides,
        "free sulfur dioxide": payload.free_sulfur_dioxide,
        "total sulfur dioxide": payload.total_sulfur_dioxide,
        "density": payload.density,
        "pH": payload.pH,
        "sulphates": payload.sulphates,
        "alcohol": payload.alcohol,
        "wine_type": payload.wine_type,
    }
    return pd.DataFrame([row], columns=FEATURE_ORDER)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "models_loaded": "regressor" in models and "classifier" in models,
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    manifest = json.loads((PROJECT_ROOT / "reports/DATASET_MANIFEST.json").read_text(encoding="utf-8"))
    reg_comp = pd.read_csv(PROJECT_ROOT / "reports/comprehensive_evaluation/model_comparison_regression.csv")
    cls_comp = pd.read_csv(PROJECT_ROOT / "reports/comprehensive_evaluation/model_comparison_classification.csv")
    cleaned = pd.read_csv(PROJECT_ROOT / "data/processed/winequality_combined_cleaned.csv")

    q_dist = cleaned.groupby(["quality", "wine_type"]).size().unstack(fill_value=0).reset_index()
    best_reg = reg_comp[reg_comp["model"] == "TunedRandomForestRegressor"].iloc[0].to_dict()
    best_cls = cls_comp[cls_comp["model"] == "TunedRandomForestClassifier"].iloc[0].to_dict()

    return {
        "dataset": {
            "raw_red": manifest["files"][0]["rows"],
            "raw_white": manifest["files"][1]["rows"],
            "raw_combined": manifest["combined_assessment"]["combined_rows"],
            "cleaned_combined": int(len(cleaned)),
            "cleaned_red": int((cleaned["wine_type"] == "red").sum()),
            "cleaned_white": int((cleaned["wine_type"] == "white").sum()),
            "input_features": 11,
        },
        "quality_distribution": q_dist.to_dict(orient="records"),
        "best_regression": best_reg,
        "best_classification": best_cls,
    }


@app.get("/api/datasets/summary")
def dataset_summary(wine_type: Literal["all", "red", "white"] = "all") -> dict[str, Any]:
    df = pd.read_csv(PROJECT_ROOT / "data/processed/winequality_combined_cleaned.csv")
    if wine_type != "all":
        df = df[df["wine_type"] == wine_type]
    numeric_cols = [c for c in FEATURE_ORDER if c != "wine_type"] + ["quality"]
    stats = df[numeric_cols].describe().T[["mean", "std", "min", "50%", "max"]].reset_index()
    stats = stats.rename(columns={"index": "feature", "50%": "median"})
    corr = df[numeric_cols].corr()["quality"].drop("quality").sort_values(ascending=False).reset_index()
    corr.columns = ["feature", "correlation_with_quality"]
    q_counts = df["quality"].value_counts().sort_index().reset_index()
    q_counts.columns = ["quality", "count"]
    return {
        "wine_type": wine_type,
        "rows": int(len(df)),
        "summary_stats": stats.round(4).to_dict(orient="records"),
        "quality_correlations": corr.round(4).to_dict(orient="records"),
        "quality_counts": q_counts.to_dict(orient="records"),
    }


@app.get("/api/datasets/records")
def dataset_records(
    wine_type: Literal["all", "red", "white"] = "all",
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=50),
) -> dict[str, Any]:
    df = pd.read_csv(PROJECT_ROOT / "data/processed/winequality_combined_cleaned.csv")
    if wine_type != "all":
        df = df[df["wine_type"] == wine_type]
    total = int(len(df))
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "records": df.iloc[start:end].to_dict(orient="records"),
    }


@app.get("/api/models/metrics")
def model_metrics() -> dict[str, Any]:
    reg_comp = pd.read_csv(PROJECT_ROOT / "reports/comprehensive_evaluation/model_comparison_regression.csv")
    cls_comp = pd.read_csv(PROJECT_ROOT / "reports/comprehensive_evaluation/model_comparison_classification.csv")
    return {
        "regression": reg_comp.to_dict(orient="records"),
        "classification": cls_comp.to_dict(orient="records"),
    }


@app.get("/api/models/feature-importance")
def feature_importance() -> dict[str, Any]:
    reg_nat = pd.read_csv(PROJECT_ROOT / "reports/feature_importance/regression_feature_importance.csv")
    cls_nat = pd.read_csv(PROJECT_ROOT / "reports/feature_importance/classification_feature_importance.csv")
    reg_perm = pd.read_csv(PROJECT_ROOT / "reports/feature_importance/permutation_importance_regression.csv")
    cls_perm = pd.read_csv(PROJECT_ROOT / "reports/feature_importance/permutation_importance_classification.csv")
    return {
        "regression_native": reg_nat[reg_nat["model"] == "TunedRandomForestRegressor"].to_dict(orient="records"),
        "classification_native": cls_nat[cls_nat["model"] == "TunedRandomForestClassifier"].to_dict(orient="records"),
        "regression_permutation": reg_perm[reg_perm["model"] == "TunedRandomForestRegressor"].to_dict(orient="records"),
        "classification_permutation": cls_perm[cls_perm["model"] == "TunedRandomForestClassifier"].to_dict(orient="records"),
    }


@app.post("/api/predict/regression")
def predict_regression(payload: WinePredictionInput) -> dict[str, Any]:
    if "regressor" not in models:
        raise HTTPException(status_code=503, detail="Regression model not loaded")
    X = _to_model_df(payload)
    pred = float(models["regressor"].predict(X)[0])
    return {
        "predicted_quality": round(pred, 2),
        "model": "TunedRandomForestRegressor",
        "note": "Model estimate based on physicochemical properties; not a sensory evaluation.",
    }


@app.post("/api/predict/classification")
def predict_classification(payload: WinePredictionInput) -> dict[str, Any]:
    if "classifier" not in models:
        raise HTTPException(status_code=503, detail="Classification model not loaded")
    X = _to_model_df(payload)
    clf = models["classifier"]
    pred_class = str(clf.predict(X)[0])
    probs = clf.predict_proba(X)[0]
    prob_map = {str(cls_name): round(float(p), 4) for cls_name, p in zip(clf.classes_, probs)}
    return {
        "predicted_class": pred_class,
        "probabilities": prob_map,
        "model": "TunedRandomForestClassifier",
        "note": "Model estimate based on physicochemical properties; not a sensory evaluation.",
    }

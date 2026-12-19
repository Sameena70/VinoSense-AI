# Phase 15 Dashboard Initial Audit – VinoSense AI

## 1. Verified ML Artifacts & Schemas
- **Regression Model**: `models/tuned/wine_tuned_random_forest_regressor.joblib` (Pipeline: `StandardScaler` + `OneHotEncoder` -> `RandomForestRegressor(n_estimators=200, max_depth=20, max_features="log2")`)
- **Classification Model**: `models/tuned/wine_tuned_random_forest_classifier.joblib` (Pipeline: `StandardScaler` + `OneHotEncoder` -> `RandomForestClassifier(n_estimators=200, max_depth=20, max_features="log2")`)
- **Input Features (12)**: `fixed acidity`, `volatile acidity`, `citric acid`, `residual sugar`, `chlorides`, `free sulfur dioxide`, `total sulfur dioxide`, `density`, `pH`, `sulphates`, `alcohol`, `wine_type` (`red` | `white`).
- **Evaluation & Insights Sources**:
  - `reports/DATASET_MANIFEST.json`
  - `reports/comprehensive_evaluation/model_comparison_regression.csv`, `model_comparison_classification.csv`, `final_test_metrics.json`
  - `reports/feature_importance/regression_feature_importance.csv`, `classification_feature_importance.csv`, `permutation_importance_regression.csv`, `permutation_importance_classification.csv`
  - `data/processed/winequality_combined_cleaned.csv`

## 2. Architecture
- **Backend**: FastAPI (`backend/app.py`) with Pydantic validation, CORS enabled for local frontend, and `lifespan` model loading.
- **Frontend**: React + TypeScript + Vite + Tailwind CSS + Recharts (`frontend/`), completely separate from `src/`.

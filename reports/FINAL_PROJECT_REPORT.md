# Final Project Report – VinoSense AI

## 1. Objectives & Dataset
VinoSense AI predicts wine quality from 11 physicochemical features and `wine_type` using the official UCI Wine Quality dataset (CC BY 4.0): `1,599` red + `4,898` white (`6,497` raw; `5,320` deduplicated).

## 2. Modeling, Tuning & Evaluation
- **Split**: 80/20 stratified (`4,256` train / `1,064` test, `random_state=42`).
- **Best Regression**: `TunedRandomForestRegressor` (CV RMSE `0.6893 ± 0.0248`, Test RMSE `0.6765`, MAE `0.5201`, R² `0.4200`).
- **Best Classification**: `TunedRandomForestClassifier` (CV Macro F1 `0.5857 ± 0.0140`, Test Accuracy `0.6429`, Balanced Accuracy `0.6086`, Macro F1 `0.6216`).
- **Top Features**: `alcohol`, `density`, and `volatile acidity` consistently rank highest across impurity-based and permutation importance.

## 3. Verification & Future Work
- `38` pytest cases pass; `final_project_verification.py` returns `PASS`; `70` visualizations verified.
- Future work: responsive web dashboard consuming the saved `.joblib` pipelines and verified evaluation outputs.

# Random Forest Hyperparameter Tuning – VinoSense AI

- **Best Parameters (both Regression & Classification)**: `n_estimators=200`, `max_depth=20`, `min_samples_leaf=1`, `min_samples_split=2`, `max_features="log2"`.
- **Regression**: Test `R²` improved from `0.4082` to `0.4200` (RMSE `0.6834` -> `0.6765`, MAE `0.5234` -> `0.5201`).
- **Classification**: Test `Accuracy` improved from `0.6391` to `0.6429`, `Balanced Accuracy` from `0.6007` to `0.6086`, and `Macro F1` from `0.6122` to `0.6216`.

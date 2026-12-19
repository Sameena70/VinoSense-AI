# Final Model Selection Report – VinoSense AI
- **Regression**: `TunedRandomForestRegressor` selected for achieving the lowest 5-fold CV RMSE (`0.6893 ± 0.0248`) and highest untouched test `R²` (`0.4200`).
- **Classification**: `TunedRandomForestClassifier` selected for achieving the highest 5-fold CV Macro F1 (`0.5857 ± 0.0140`) and highest untouched test Macro F1 (`0.6216`) and Accuracy (`0.6429`).

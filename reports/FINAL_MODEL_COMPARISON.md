# Final Model Comparison – VinoSense AI

- **Regression Winner**: `TunedRandomForestRegressor` (CV RMSE `0.6893`, Test RMSE `0.6765`, Test R² `0.4200`).
- **Classification Winner**: `TunedRandomForestClassifier` (CV Macro F1 `0.5857`, Test Macro F1 `0.6216`, Test Accuracy `0.6429`).
- Both tuned Random Forest models outperform all baselines, unpruned Decision Trees, tuned Decision Trees, and untuned Random Forests on both CV and untouched test metrics.

# Decision Tree Hyperparameter Tuning – VinoSense AI

- **Best Parameters (both Regression & Classification)**: `max_depth=5`, `min_samples_leaf=5`, `min_samples_split=2`, `max_features=None`.
- **Regression**: Test `R²` improved dramatically from `-0.1423` (unpruned) to `0.3121` (RMSE `0.9494` -> `0.7367`).
- **Classification**: Test `Accuracy` improved from `0.5254` to `0.6024`, and `Macro F1` improved from `0.5028` to `0.5675`.

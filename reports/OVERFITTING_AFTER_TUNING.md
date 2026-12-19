# Overfitting After Tuning – VinoSense AI

- **Decision Trees**: Limiting `max_depth=5` and `min_samples_leaf=5` eliminated severe memorization, lifting `DecisionTreeRegressor` test `R²` from `-0.1423` to `0.3121` and `DecisionTreeClassifier` test `Macro F1` from `0.5028` to `0.5675`.
- **Random Forests**: Constraining `max_depth=20` and `max_features="log2"` further improved test generalization (`R² = 0.4200`, `Macro F1 = 0.6216`).

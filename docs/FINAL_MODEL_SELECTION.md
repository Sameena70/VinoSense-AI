# Final Model Selection – VinoSense AI
- **Regression**: `models/tuned/wine_tuned_random_forest_regressor.joblib` (`n_estimators=200, max_depth=20, max_features="log2"`).
- **Classification**: `models/tuned/wine_tuned_random_forest_classifier.joblib` (`n_estimators=200, max_depth=20, max_features="log2"`).
Selected based on lowest 5-fold CV RMSE (`0.6893`) and highest 5-fold CV Macro F1 (`0.5857`), confirmed on the untouched test set.

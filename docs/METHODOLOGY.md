# Methodology – VinoSense AI
1. **Leakage-Safe Splitting**: 80/20 stratified split (`4,256` train / `1,064` test, `random_state=42`) after exact-duplicate removal.
2. **Pipeline Preprocessing**: `StandardScaler` on numeric features + `OneHotEncoder(handle_unknown="ignore")` on `wine_type` inside `scikit-learn` `Pipeline`.
3. **Model Selection**: 5-fold CV (`KFold` for regression, `StratifiedKFold` for classification) on training data only; untouched test set evaluated once.

# Hyperparameter Tuning Strategy – VinoSense AI

- **Cross-Validation**: 5-fold CV strictly on the `4,256` Phase 6 training records (`KFold(n_splits=5, shuffle=True, random_state=42)` for regression; `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` for classification).
- **Search Method**: `RandomizedSearchCV(n_iter=20, random_state=42, n_jobs=-1)` with `Pipeline` preprocessing (`StandardScaler` + `OneHotEncoder`) fitted independently inside each CV fold.
- **Test Set Isolation**: The `1,064` Phase 6 test records were never used during hyperparameter selection and were evaluated only once after CV selection.

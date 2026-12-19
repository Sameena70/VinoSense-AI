# Cross-Validation Methodology – VinoSense AI

- **Training-Only CV**: All 12 models were evaluated using 5-fold cross-validation strictly on the `4,256` Phase 6 training records (`KFold(n_splits=5, shuffle=True, random_state=42)` for regression; `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` for classification).
- **Zero Leakage**: Preprocessing (`StandardScaler` + `OneHotEncoder`) is inside each `Pipeline` and fitted independently per fold.
- **Final Test Set**: The `1,064` test records were evaluated once per model without refitting or tuning.

# Data Preprocessing Strategy – VinoSense AI

## 1. Leakage Prevention
- **No Global Fitting**: No scaling, encoding, or imputation parameters were fitted on the full dataset in Phase 4.
- **Pipeline-Based Preprocessing**: Any future fitted transformations (e.g., encoding `wine_type` for combined models) must be fitted strictly on training folds inside `scikit-learn` `Pipeline` / `ColumnTransformer` objects.

## 2. Tree-Based Model Considerations
- **No Unnecessary Scaling**: Decision Trees and Random Forests are invariant to monotonic feature scaling; therefore, standardizing or normalizing physicochemical features is not required.
- **Target Preservation**: `quality` is preserved as `int64` (`3`–`9`). Binary classification target (`quality >= 7`) will be derived in Phase 5 without modifying the underlying cleaned datasets.

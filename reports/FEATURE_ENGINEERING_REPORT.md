# Feature Engineering Report – VinoSense AI

## 1. Feature Engineering Strategy
- **Retained Features**: All 11 original physicochemical features (`float64`) plus `wine_type` (`red` / `white`) from `winequality_combined_cleaned.csv` (5,320 records).
- **Conservative Approach**: No arbitrary mathematical ratios or synthetic transformations were added, as Decision Trees and Random Forests naturally capture non-linear feature interactions.
- **Categorical Encoding**: `wine_type` is preserved as `"red"` / `"white"` and will be encoded inside future `scikit-learn` Pipelines to prevent data leakage.

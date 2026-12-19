# Phase 11 Initial Audit – VinoSense AI

## 1. Models to Interpret
- **Regression**: `models/tuned/wine_tuned_decision_tree_regressor.joblib`, `models/tuned/wine_tuned_random_forest_regressor.joblib`
- **Classification**: `models/tuned/wine_tuned_decision_tree_classifier.joblib`, `models/tuned/wine_tuned_random_forest_classifier.joblib`

## 2. Feature & Preprocessing Mapping
- **Original Features (12)**: 11 numeric physicochemical features + `wine_type` (`red` / `white`).
- **Transformed Features (13)**: `num__<feature>` (11) + `cat__wine_type_red`, `cat__wine_type_white` (2).
- **Target Exclusion**: `quality` and `quality_class` are strictly excluded from model inputs.

# Phase 10 Initial Audit – VinoSense AI

## 1. Existing Datasets & Split Verification
- **Regression Dataset**: `data/processed/phase5/wine_regression_dataset.csv` (`5,320` rows, target `quality`).
- **Classification Dataset**: `data/processed/phase5/wine_classification_dataset.csv` (`5,320` rows, target `quality_class`).
- **Split**: Aligned 80/20 stratified split (`random_state=42`): `4,256` training records, `1,064` test records, `0` overlap.

## 2. Existing Pipelines & Step Names
- **Preprocessing Step (`"prep"`)**: `ColumnTransformer` with `StandardScaler` on 11 numeric features and `OneHotEncoder(handle_unknown="ignore")` on `wine_type`.
- **Model Step (`"model"`)**:
  - Phase 6: `DummyRegressor`, `LinearRegression`, `DummyClassifier`, `LogisticRegression`
  - Phase 7: `DecisionTreeRegressor`, `DecisionTreeClassifier`
  - Phase 9: `RandomForestRegressor(n_estimators=200)`, `RandomForestClassifier(n_estimators=200)`
- **Target Exclusion**: `quality` and `quality_class` are strictly excluded from `FEATURE_COLUMNS`.

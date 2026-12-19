# Phase 12 Initial Audit – VinoSense AI

## 1. Models Audited (12 Total)
- **Regression (6)**: `DummyRegressor`, `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `TunedDecisionTreeRegressor`, `TunedRandomForestRegressor`.
- **Classification (6)**: `DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `TunedDecisionTreeClassifier`, `TunedRandomForestClassifier`.

## 2. Split & Integrity Verification
- **Training Set**: `4,256` records (used exclusively for 5-fold CV).
- **Test Set**: `1,064` records (kept strictly separate for final independent evaluation).
- **Target Exclusion**: `quality` and `quality_class` are excluded from all input features.

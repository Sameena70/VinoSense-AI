# Model Cards – VinoSense AI
All 12 models use `Pipeline([("prep", ColumnTransformer), ("model", Estimator)])` trained on `4,256` records and tested on `1,064` records:
- **Baselines (Phase 6)**: `DummyRegressor` (Test R² `0.0000`), `LinearRegression` (Test R² `0.3494`), `DummyClassifier` (Test Acc `0.4370`), `LogisticRegression` (Test Acc `0.6062`, Macro F1 `0.5693`).
- **Decision Trees (Phase 7)**: `DecisionTreeRegressor` (Test R² `-0.1423`, overfit), `DecisionTreeClassifier` (Test Acc `0.5254`, overfit).
- **Random Forests (Phase 9)**: `RandomForestRegressor` (Test R² `0.4082`), `RandomForestClassifier` (Test Acc `0.6391`, Macro F1 `0.6122`).
- **Tuned Models (Phase 10)**: `TunedDecisionTreeRegressor` (Test R² `0.3121`), `TunedDecisionTreeClassifier` (Test Acc `0.6024`, Macro F1 `0.5675`), `TunedRandomForestRegressor` (Test R² `0.4200`), `TunedRandomForestClassifier` (Test Acc `0.6429`, Macro F1 `0.6216`).

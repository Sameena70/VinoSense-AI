# Generalization and Overfitting Analysis – VinoSense AI

- **Underfitting**: `DummyRegressor` / `DummyClassifier` and linear baselines (`LinearRegression`, `LogisticRegression`) show near-zero train–CV gaps but limited capacity to capture non-linear physicochemical interactions.
- **Severe Overfitting**: Unconstrained `DecisionTreeRegressor` and `DecisionTreeClassifier` achieve `0.0000` train RMSE / `1.0000` train Macro F1 but generalize poorly (`0.9779` CV RMSE, `0.4950` CV Macro F1).
- **Controlled Generalization**: Tuning (`max_depth=5`, `min_samples_leaf=5`) dramatically narrows the Decision Tree train–CV gap, while `TunedRandomForestRegressor` and `TunedRandomForestClassifier` achieve the strongest CV and test generalization.

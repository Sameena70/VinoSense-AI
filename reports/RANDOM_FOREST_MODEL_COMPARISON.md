# Random Forest Model Comparison – VinoSense AI

## Regression (Test Set)
- `DummyRegressor`: RMSE `0.8883`, R² `0.0000`
- `LinearRegression`: RMSE `0.7165`, R² `0.3494`
- `DecisionTreeRegressor`: RMSE `0.9494`, R² `-0.1423`
- `RandomForestRegressor`: RMSE `0.6834`, R² `0.4082` *(Best)*

## Classification (Test Set)
- `DummyClassifier`: Accuracy `0.4370`, Macro F1 `0.2027`
- `LogisticRegression`: Accuracy `0.6062`, Macro F1 `0.5693`
- `DecisionTreeClassifier`: Accuracy `0.5254`, Macro F1 `0.5028`
- `RandomForestClassifier`: Accuracy `0.6391`, Macro F1 `0.6122` *(Best)*

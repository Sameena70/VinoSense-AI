# Comprehensive Regression Evaluation – VinoSense AI

| Model | CV RMSE (Mean ± Std) | Train RMSE | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DummyRegressor` | 0.8775 ± 0.0197 | 0.8775 | 0.8883 | 0.6995 | 0.0000 |
| `LinearRegression` | 0.7368 ± 0.0292 | 0.7337 | 0.7165 | 0.5529 | 0.3494 |
| `DecisionTreeRegressor` | 0.9779 ± 0.0138 | 0.0000 | 0.9494 | 0.6457 | -0.1423 |
| `RandomForestRegressor` | 0.6958 ± 0.0260 | 0.2550 | 0.6834 | 0.5234 | 0.4082 |
| `TunedDecisionTreeRegressor` | 0.7581 ± 0.0374 | 0.7089 | 0.7367 | 0.5679 | 0.3121 |
| `TunedRandomForestRegressor` | 0.6893 ± 0.0248 | 0.2653 | 0.6765 | 0.5201 | 0.4200 |

- **Best Regression Model**: `TunedRandomForestRegressor` (lowest CV RMSE `0.6893` and best test `R² = 0.4200`).

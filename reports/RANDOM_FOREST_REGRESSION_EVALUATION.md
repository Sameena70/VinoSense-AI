# Random Forest Regression Evaluation – VinoSense AI

| Split | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Train | 0.1956 | 0.0650 | 0.2550 | 0.9156 |
| Test | 0.5234 | 0.4670 | 0.6834 | 0.4082 |

- `RandomForestRegressor` substantially reduces overfitting compared to `DecisionTreeRegressor` (Test `R²` improves from `-0.1423` to `0.4082`) and outperforms `LinearRegression` (`0.3494`).

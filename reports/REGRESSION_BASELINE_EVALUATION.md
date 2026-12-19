# Regression Baseline Evaluation – VinoSense AI

| Model | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| `DummyRegressor(mean)` | 0.6995 | 0.7891 | 0.8883 | 0.0000 |
| `LinearRegression` | 0.5529 | 0.5134 | 0.7165 | 0.3494 |

- `LinearRegression` improves RMSE from `0.8883` to `0.7165` and achieves `R² = 0.3494`, establishing a clear linear baseline for non-linear tree models to beat.

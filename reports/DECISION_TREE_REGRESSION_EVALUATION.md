# Decision Tree Regression Evaluation – VinoSense AI

| Split | MAE | MSE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| Train | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| Test | 0.6457 | 0.9013 | 0.9494 | -0.1423 |

- **Observation**: With `max_depth=None` (unconstrained), the tree memorizes the training set (`R² = 1.0000`) but generalizes poorly (`R² = -0.1423`), demonstrating classic high-variance overfitting.

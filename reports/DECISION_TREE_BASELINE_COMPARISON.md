# Decision Tree vs. Phase 6 Baselines – VinoSense AI

- **Regression (Test Set)**: `LinearRegression` (`RMSE = 0.7165`, `R² = 0.3494`) outperforms the unpruned `DecisionTreeRegressor` (`RMSE = 0.9494`, `R² = -0.1423`).
- **Classification (Test Set)**: `LogisticRegression` (`Accuracy = 0.6062`, `Macro F1 = 0.5693`) outperforms the unpruned `DecisionTreeClassifier` (`Accuracy = 0.5254`, `Macro F1 = 0.5028`).
- **Conclusion**: Unconstrained single Decision Trees overfit the training data and underperform linear baselines on the test set, motivating depth/pruning analysis and Random Forest ensembles in subsequent phases.

# Baseline Model Comparison – VinoSense AI

- Both linear baselines (`LinearRegression` and `LogisticRegression`) substantially outperform their respective dummy baselines, confirming predictive signal in the 11 physicochemical features + `wine_type`.
- However, `R² = 0.3494` and `60.62%` accuracy indicate non-linear relationships and feature interactions that Decision Trees and Random Forests are well-suited to capture in subsequent phases.

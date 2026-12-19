# Feature Importance Methodology – VinoSense AI

- **Impurity-Based Importance**: Measures how much each transformed feature reduces node impurity (MSE for regression, Gini for classification) across all splits.
- **Original-Feature Grouping**: Sums transformed one-hot encoded columns (`cat__wine_type_red` + `cat__wine_type_white`) back to `wine_type` while preserving transformed-level detail.
- **Permutation Importance**: Post-hoc test-set analysis (`n_repeats=10`, `random_state=42`) measuring performance drop when a feature is randomly shuffled.
- **Causation Disclaimer**: Feature importance reflects model reliance, not causal effect.

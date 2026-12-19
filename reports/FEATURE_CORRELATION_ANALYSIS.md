# Feature Correlation Analysis

## 1. Correlations with Wine Quality
- **Red Wine**: `alcohol` (`+0.4762`) shows the strongest positive linear correlation with `quality`, followed by `volatile acidity` (`-0.3906`, negative), `sulphates` (`+0.2514`), and `citric acid` (`+0.2264`).
- **White Wine**: `alcohol` (`+0.4356`) is also the strongest positive correlate, followed by `density` (`-0.3071`, negative) and `chlorides` (`-0.2099`, negative).

## 2. Inter-Feature Relationships
- `density` correlates positively with `residual sugar` (especially in white wine) and negatively with `alcohol`.
- `free sulfur dioxide` and `total sulfur dioxide` are strongly positively correlated in both datasets.
- `fixed acidity` correlates positively with `citric acid` and `density`, and negatively with `pH`.

## 3. Note on Causation
Correlation measures linear association only and does not prove causation. Tree-based models (Decision Trees and Random Forests) will also capture non-linear relationships and feature interactions in later phases.

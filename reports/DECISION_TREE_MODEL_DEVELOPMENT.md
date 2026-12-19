# Decision Tree Model Development – VinoSense AI

## 1. Overview
- Decision Trees partition the feature space recursively using threshold splits (minimizing MSE for regression and Gini impurity for classification).
- Both `DecisionTreeRegressor(random_state=42)` and `DecisionTreeClassifier(random_state=42)` were trained on the exact Phase 6 80/20 stratified split (`4,256` train / `1,064` test) using `Pipeline` with `ColumnTransformer` preprocessing fitted strictly on training data.
- **Saved Artifacts**: `models/decision_tree/wine_decision_tree_regressor.joblib` and `wine_decision_tree_classifier.joblib`.

# Random Forest Model Development – VinoSense AI

## 1. How Random Forest Works
- A Random Forest is an ensemble of many Decision Trees trained on bootstrap samples of the training data, with random feature subsets considered at each split.
- **Regression**: Averages predictions across all 200 trees, reducing variance compared to a single Decision Tree.
- **Classification**: Combines class probability/vote predictions across all 200 trees.
- **Configuration**: `n_estimators=200`, `random_state=42`, `n_jobs=-1`, using the exact Phase 6 80/20 stratified split (`4,256` train / `1,064` test).

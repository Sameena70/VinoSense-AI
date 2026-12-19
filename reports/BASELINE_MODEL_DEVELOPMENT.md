# Baseline Model Development – VinoSense AI

## 1. Splitting & Preprocessing
- **Train/Test Split**: 80/20 split (`4,256` train / `1,064` test) with `random_state=42`, stratified on `quality_class`, and aligned across both regression and classification tasks (`0` overlap).
- **Preprocessing Pipeline**: `ColumnTransformer` with `StandardScaler` for the 11 physicochemical features and `OneHotEncoder(handle_unknown="ignore")` for `wine_type`, fitted strictly on training data.

## 2. Baseline Models Trained
- **Regression**: `DummyRegressor(strategy="mean")`, `LinearRegression()`
- **Classification**: `DummyClassifier(strategy="most_frequent")`, `LogisticRegression(max_iter=2000, random_state=42)`
- **Saved Artifacts**: `models/baseline/wine_dummy_regressor.joblib`, `wine_linear_regression.joblib`, `wine_dummy_classifier.joblib`, `wine_logistic_regression.joblib`.

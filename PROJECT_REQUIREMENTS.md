# Project Requirements: VinoSense AI – Intelligent Wine Quality Prediction System

## 1. Project Objectives
- Build a modular, reproducible machine learning pipeline using the UCI Wine Quality dataset.
- Formulate and solve both a **binary classification** problem and a **regression** problem on wine quality.
- Compare single-tree models (**Decision Tree**) against ensemble models (**Random Forest**) across both tasks.
- Analyze model behavior through decision tree visualization, overfitting analysis, feature importance, hyperparameter tuning, and cross-validation.

## 2. Dataset: UCI Wine Quality
- **Source**: UCI Machine Learning Repository (Wine Quality Dataset — Red and/or White Vinho Verde wine variants).
- **Note**: Dataset download and processing are deferred to Phase 2.

## 3. Target Variables
- **Classification Target**: Binary quality category derived from the original quality score:
  - `1` (Good quality): `quality >= 7`
  - `0` (Other quality): `quality < 7`
- **Regression Target**: Original numerical quality score (integer scale, typically 0–10, observed 3–9 in the dataset).

## 4. Expected Input Features
11 physicochemical input features:
1. `fixed acidity`
2. `volatile acidity`
3. `citric acid`
4. `residual sugar`
5. `chlorides`
6. `free sulfur dioxide`
7. `total sulfur dioxide`
8. `density`
9. `pH`
10. `sulphates`
11. `alcohol`

*(Optional `type` feature if red and white wine datasets are combined.)*

## 5. Planned Algorithms
- Decision Tree Classifier
- Decision Tree Regressor
- Random Forest Classifier
- Random Forest Regressor

## 6. Planned Evaluation Metrics
- **Classification**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix.
- **Regression**: Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), R² Score.
- **Validation**: k-Fold / Stratified k-Fold Cross-Validation and GridSearchCV / RandomizedSearchCV for hyperparameter tuning.

## 7. Planned Visualizations
- Exploratory Data Analysis (distributions, correlation heatmaps, class balance).
- Decision Tree structure visualization.
- Overfitting analysis curves (training vs. validation performance across tree depth / complexity).
- Feature importance bar charts.
- Confusion matrices, ROC curves, and regression residual/prediction plots.

## 8. Project Limitations
- Physicochemical properties alone do not capture sensory, vintage, or regional factors that influence human wine ratings.
- Class imbalance is expected in the binary classification formulation (`quality >= 7` is a minority class).
- Single Decision Trees are prone to high variance and overfitting without pruning or depth constraints.
- Dataset size is moderate, which limits deep generalization across unseen wine regions.

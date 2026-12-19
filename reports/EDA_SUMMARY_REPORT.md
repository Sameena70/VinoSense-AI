# Exploratory Data Analysis (EDA) Summary Report – VinoSense AI

## 1. Dataset Overview
- **Red Wine (`data/raw/winequality-red.csv`)**: 1,599 rows × 12 columns (11 `float64` physicochemical features + 1 `int64` `quality` target).
- **White Wine (`data/raw/winequality-white.csv`)**: 4,898 rows × 12 columns (11 `float64` physicochemical features + 1 `int64` `quality` target).
- **Missing & Infinite Values**: 0 missing values and 0 infinite values in both datasets.

## 2. Key Findings
- **Quality Distribution**: Both datasets are heavily concentrated around scores `5` and `6` (82.49% of red wine; 74.63% of white wine). White wine has a slightly higher mean quality (`5.8779`) than red wine (`5.6360`).
- **Top Predictors (by linear correlation)**: `alcohol` has the strongest positive correlation with `quality` in both red (`+0.4762`) and white (`+0.4356`) wines. `volatile acidity` is negatively correlated with `quality` in red wine (`-0.3906`).
- **Duplicates**: Red wine contains `240` exact duplicate rows (`15.01%`); white wine contains `937` exact duplicate rows (`19.13%`). Neither dataset has conflicting quality labels for identical feature vectors (`0` conflicting groups).
- **Outliers**: Right-skewed features such as `residual sugar`, `chlorides`, and `sulphates` exhibit notable IQR outliers, representing natural physicochemical variation rather than data entry errors.

## 3. Generated Artifacts
- **Visualizations**: 10 high-resolution PNG charts saved in `visualizations/eda/`.
- **Structured Summaries**: `reports/eda_summaries/eda_summary.json`, `red_correlation_matrix.csv`, and `white_correlation_matrix.csv`.

# Outlier and Duplicate Investigation

## 1. Duplicate Investigation
- **Red Wine**: `240` exact duplicate rows out of `1,599` (`15.01%`).
- **White Wine**: `937` exact duplicate rows out of `4,898` (`19.13%`).
- **Label Consistency**: `0` conflicting feature groups were found in either dataset—identical physicochemical measurements always share the same `quality` score.
- **Modeling Implications**: Leaving duplicates in place before train/test splitting can cause data leakage (identical samples appearing in both train and test sets) and inflate evaluation metrics. Duplicate handling will be addressed in Phase 4/preprocessing.

## 2. Outlier Investigation (1.5 × IQR Rule)
- Outliers were identified using the standard `1.5 × IQR` rule and inspected via box plots (`visualizations/eda/feature_boxplots_red_vs_white.png` and `outlier_analysis.png`).
- **Affected Features**: Right-skewed features such as `residual sugar` (e.g., sweet white wines up to `65.8 g/dm³`), `chlorides`, `sulphates`, and `total sulfur dioxide` show the highest IQR outlier counts.
- **Interpretation**: An outlier is not automatically an error; in winemaking, high residual sugar or acidity reflects legitimate wine styles (e.g., dessert wines). No outliers were removed or modified in Phase 3.

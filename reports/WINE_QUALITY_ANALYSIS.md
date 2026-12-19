# Wine Quality Distribution Analysis

## 1. Summary Statistics
| Metric | Red Wine | White Wine |
| --- | ---: | ---: |
| Mean | 5.6360 | 5.8779 |
| Median | 6.0 | 6.0 |
| Std. Dev. | 0.8076 | 0.8856 |
| Minimum | 3 | 3 |
| Maximum | 8 | 9 |

## 2. Quality Score Breakdown
- **Red Wine (1,599 samples)**: `3`: 10 (0.63%), `4`: 53 (3.31%), `5`: 681 (42.59%), `6`: 638 (39.90%), `7`: 199 (12.45%), `8`: 18 (1.13%).
- **White Wine (4,898 samples)**: `3`: 20 (0.41%), `4`: 163 (3.33%), `5`: 1457 (29.75%), `6`: 2198 (44.88%), `7`: 880 (17.97%), `8`: 175 (3.57%), `9`: 5 (0.10%).

## 3. Class Imbalance & Observations
- Both datasets are strongly imbalanced toward medium quality (`5` and `6`).
- High-quality wines (`quality >= 7`) represent only `13.58%` of red wine and `21.64%` of white wine.
- Extreme scores (`3`, `8`, and `9`) are rare, which means stratified splitting and appropriate classification metrics (F1, ROC-AUC) will be essential in later phases.

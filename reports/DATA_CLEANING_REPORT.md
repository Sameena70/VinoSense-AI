# Data Cleaning Report – VinoSense AI

## 1. Summary of Cleaning Operations
All cleaning operations were performed on copies of the raw datasets (`data/raw/winequality-red.csv` and `data/raw/winequality-white.csv`). Original raw files remain completely unmodified.

## 2. Row Count Comparison
| Dataset | Raw Rows | Duplicates Removed | Cleaned Rows |
| --- | ---: | ---: | ---: |
| `winequality_red_cleaned.csv` | 1,599 | 240 (15.01%) | 1,359 |
| `winequality_white_cleaned.csv` | 4,898 | 937 (19.13%) | 3,961 |
| `winequality_combined_cleaned.csv` | 6,497 | 1,177 (18.12%) | 5,320 |
| `winequality_combined_retained_duplicates.csv` | 6,497 | 0 (0.00%) | 6,497 |

## 3. Duplicate & Outlier Decisions
- **Duplicate Policy**: Exact full-row duplicates were removed in the primary cleaned datasets to prevent train/test data leakage. A retained-duplicates comparison dataset (`winequality_combined_retained_duplicates.csv`) was preserved for future ablation studies.
- **Outlier Policy**: All statistical outliers identified in Phase 3 were retained as valid physicochemical observations (no impossible or negative values were found).
- **Missing Values**: `0` missing values and `0` infinite values before and after cleaning.

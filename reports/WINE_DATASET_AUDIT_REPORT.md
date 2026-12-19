# UCI Wine Quality Dataset Audit Report

## 1. Dataset Source & Metadata
- **Dataset Name**: Wine Quality
- **Official Source**: UCI Machine Learning Repository
- **URL**: https://archive.ics.uci.edu/dataset/186/wine+quality
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Download Date**: 2026-12-18
- **Original Filenames**:
  - `data/raw/winequality-red.csv` (84,199 bytes)
  - `data/raw/winequality-white.csv` (264,426 bytes)

## 2. File Integrity & Format
| Dataset | Size (bytes) | Encoding | Delimiter | SHA256 Checksum |
| --- | ---: | --- | --- | --- |
| `winequality-red.csv` | 84,199 | `utf-8` | `;` | `4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e` |
| `winequality-white.csv` | 264,426 | `utf-8` | `;` | `76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836` |

## 3. Record Counts & Structure
- **Red Wine (`winequality-red.csv`)**: 1,599 rows × 12 columns (11 input features + 1 target `quality`)
- **White Wine (`winequality-white.csv`)**: 4,898 rows × 12 columns (11 input features + 1 target `quality`)
- **Combined Total**: 6,497 rows

## 4. Feature Names, Types & Descriptions
All 11 input features are `float64`; the target `quality` is `int64`. No unexpected categorical or non-numeric columns were found.

| Feature | Data Type | Description |
| --- | --- | --- |
| `fixed acidity` | `float64` | Tartaric acid concentration (g/dm³) |
| `volatile acidity` | `float64` | Acetic acid concentration (g/dm³) |
| `citric acid` | `float64` | Citric acid concentration (g/dm³) |
| `residual sugar` | `float64` | Remaining sugar after fermentation (g/dm³) |
| `chlorides` | `float64` | Sodium chloride concentration (g/dm³) |
| `free sulfur dioxide` | `float64` | Free form of SO₂ (mg/dm³) |
| `total sulfur dioxide` | `float64` | Total SO₂ concentration (mg/dm³) |
| `density` | `float64` | Wine density (g/cm³) |
| `pH` | `float64` | Acidity/basicity on pH scale |
| `sulphates` | `float64` | Potassium sulphate additive (g/dm³) |
| `alcohol` | `float64` | Alcohol percentage (% vol) |
| `quality` *(target)* | `int64` | Sensory quality score (0–10 scale) |

## 5. Missing Values, Infinite Values & Duplicates
- **Missing Values**: `0` in `winequality-red.csv`; `0` in `winequality-white.csv`.
- **Infinite Values**: `0` in `winequality-red.csv`; `0` in `winequality-white.csv`.
- **Duplicate Rows**:
  - `winequality-red.csv`: `240` exact duplicate rows.
  - `winequality-white.csv`: `937` exact duplicate rows.
  - *(Note: Duplicates are preserved in `data/raw/` and will be evaluated during Phase 3 preprocessing.)*

## 6. Numeric Feature Ranges
| Feature | Red Wine (Min – Max) | White Wine (Min – Max) |
| --- | --- | --- |
| `fixed acidity` | 4.6 – 15.9 | 3.8 – 14.2 |
| `volatile acidity` | 0.12 – 1.58 | 0.08 – 1.10 |
| `citric acid` | 0.00 – 1.00 | 0.00 – 1.66 |
| `residual sugar` | 0.9 – 15.5 | 0.6 – 65.8 |
| `chlorides` | 0.012 – 0.611 | 0.009 – 0.346 |
| `free sulfur dioxide` | 1.0 – 72.0 | 2.0 – 289.0 |
| `total sulfur dioxide` | 6.0 – 289.0 | 9.0 – 440.0 |
| `density` | 0.99007 – 1.00369 | 0.98711 – 1.03898 |
| `pH` | 2.74 – 4.01 | 2.72 – 3.82 |
| `sulphates` | 0.33 – 2.00 | 0.22 – 1.08 |
| `alcohol` | 8.4 – 14.9 | 8.0 – 14.2 |

## 7. Target Distribution (`quality`)
| Quality Score | Red Wine Count | White Wine Count |
| ---: | ---: | ---: |
| 3 | 10 | 20 |
| 4 | 53 | 163 |
| 5 | 681 | 1,457 |
| 6 | 638 | 2,198 |
| 7 | 199 | 880 |
| 8 | 18 | 175 |
| 9 | 0 | 5 |
| **Total** | **1,599** | **4,898** |

## 8. Dataset Compatibility & Combined Assessment
- **Column & Type Compatibility**: Both datasets share identical column names (12 columns) and identical data types (`float64` for all 11 features, `int64` for `quality`).
- **Combined Dataset Feasibility**: Fully compatible. Combining both datasets with an added `wine_type` column (`red` / `white`) yields **6,497 rows × 13 columns** while preserving the original `quality` target.
- **Phase 2 Note**: Original raw files remain unmodified; no binary classification labels or processed files were created in this phase.

## 9. Limitations & Observations
- **Class Imbalance**: Quality scores are heavily concentrated at `5` and `6`, with very few extreme scores (`3`, `4`, `8`, `9`).
- **Duplicate Records**: Both datasets contain substantial exact duplicate rows (240 in red, 937 in white) that must be handled carefully before train/test splitting to avoid data leakage.
- **Scale Differences**: Features such as `total sulfur dioxide` (up to 440.0) and `density` (~0.99–1.04) span very different numeric scales.

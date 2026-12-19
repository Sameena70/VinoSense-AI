# VinoSense AI — Intelligent Wine Quality Prediction System

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipelines-F7931E?logo=scikit-learn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript%20%2B%20Vite-61DAFB?logo=react&logoColor=black)
![Tests](https://img.shields.io/badge/Tests-41%20Python%20%7C%205%20Vitest-2EA44F)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Wine%20Quality%20(CC%20BY%204.0)-8B1E3F)

**VinoSense AI** is an end-to-end machine learning and full-stack analytics platform built on the **UCI Wine Quality** dataset. It predicts both **numerical wine quality scores** (regression) and **quality tiers** (`Low`, `Medium`, `High` classification) from 11 physicochemical properties and wine type, backed by leakage-safe `scikit-learn` pipelines, 5-fold cross-validation, FastAPI inference, and a responsive React dashboard.

---

## System Architecture

```mermaid
flowchart LR
    A["UCI Wine Quality CSVs<br/>(1,599 Red + 4,898 White)"] --> B["Audit & Cleaning<br/>(5,320 Deduplicated)"]
    B --> C["80/20 Stratified Split<br/>(4,256 Train / 1,064 Test)"]
    C --> D["ColumnTransformer Pipeline<br/>(StandardScaler + OneHotEncoder)"]
    D --> E["5-Fold RandomizedSearchCV<br/>(Tuned Random Forests)"]
    E --> F["Serialized .joblib Models<br/>(models/tuned/)"]
    F --> G["FastAPI Backend<br/>(backend/app.py)"]
    G --> H["React + Recharts Dashboard<br/>(frontend/)"]
```

---

## Verified Model Performance (Phase 12)

*Evaluated on 5-fold cross-validation (`4,256` training records) and an untouched `1,064`-record test set (`random_state=42`).*

### Regression (`quality` score, `3`–`9`)
| Model | 5-Fold CV RMSE (Mean ± Std) | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| `DummyRegressor` | 0.8775 ± 0.0197 | 0.8883 | 0.6995 | 0.0000 |
| `LinearRegression` | 0.7368 ± 0.0292 | 0.7165 | 0.5529 | 0.3494 |
| `DecisionTreeRegressor` | 0.9779 ± 0.0138 | 0.9494 | 0.6457 | -0.1423 |
| `RandomForestRegressor` | 0.6958 ± 0.0260 | 0.6834 | 0.5234 | 0.4082 |
| `TunedDecisionTreeRegressor` | 0.7581 ± 0.0374 | 0.7367 | 0.5679 | 0.3121 |
| **`TunedRandomForestRegressor`** | **0.6893 ± 0.0248** | **0.6765** | **0.5201** | **0.4200** |

### Classification (`Low <= 5`, `Medium == 6`, `High >= 7`)
| Model | 5-Fold CV Macro F1 (Mean ± Std) | Test Accuracy | Test Balanced Acc. | Test Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| `DummyClassifier` | 0.2026 ± 0.0002 | 0.4370 | 0.3333 | 0.2027 |
| `LogisticRegression` | 0.5496 ± 0.0151 | 0.6062 | 0.5587 | 0.5693 |
| `DecisionTreeClassifier` | 0.4950 ± 0.0082 | 0.5254 | 0.5009 | 0.5028 |
| `RandomForestClassifier` | 0.5812 ± 0.0181 | 0.6391 | 0.6007 | 0.6122 |
| `TunedDecisionTreeClassifier` | 0.5413 ± 0.0136 | 0.6024 | 0.5528 | 0.5675 |
| **`TunedRandomForestClassifier`** | **0.5857 ± 0.0140** | **0.6429** | **0.6086** | **0.6216** |

---

## Visual Proof & Results

### Live Web Dashboard (Playwright-Verified)
| Overview Dashboard (`1440×900`) | Quality Prediction (`1440×900`) | Mobile Responsive (`390×844`) |
| :---: | :---: | :---: |
| ![Overview](reports/dashboard/screenshots/01-overview-desktop.png) | ![Prediction](reports/dashboard/screenshots/04-quality-prediction-desktop.png) | ![Mobile](reports/dashboard/screenshots/09-prediction-mobile.png) |

### ML Evaluation & Feature Importance
| Regression Model Comparison | Classification Model Comparison | Permutation Feature Importance |
| :---: | :---: | :---: |
| ![Regression](visualizations/comprehensive_evaluation/regression_test_comparison.png) | ![Classification](visualizations/comprehensive_evaluation/classification_test_comparison.png) | ![Importance](visualizations/feature_importance/rf_classification_permutation_importance.png) |

---

## Quickstart (Windows PowerShell)

### 1. Run the FastAPI Backend
```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### 2. Run the React Frontend
```powershell
cd frontend
npm install
npm run dev -- --port 5173
```
Open **http://localhost:5173** in your browser.

### 3. Run All Tests & Verification
```powershell
# Python ML + FastAPI tests (41 tests)
.\.venv\Scripts\python.exe -m pytest tests -v

# End-to-end ML integrity verification
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe src\verification\final_project_verification.py

# Frontend tests, lint & production build
cd frontend
npx vitest run
npm run lint
npm run build
```

---

## Dataset & Limitations
- **Source**: [UCI Machine Learning Repository — Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) (`CC BY 4.0`).
- **Records**: `1,599` red + `4,898` white (`6,497` raw) → `5,320` deduplicated records (`1,177` exact duplicates removed to prevent train/test leakage).
- **Limitations**: Physicochemical properties alone explain up to `R² = 0.4200` of sensory wine quality; `High` quality (`18.97%`) is a minority class; feature importance reflects model reliance rather than causation.

---

## Documentation
- [Project Structure](PROJECT_STRUCTURE.md) · [Model Cards](docs/MODEL_CARDS.md) · [Data Dictionary](docs/DATA_DICTIONARY.md) · [Reproducibility Guide](docs/REPRODUCIBILITY_GUIDE.md) · [Final Project Report](reports/FINAL_PROJECT_REPORT.md)

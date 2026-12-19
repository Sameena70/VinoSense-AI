# Phase 6 Completion Report: VinoSense AI

## 1. Tasks Completed
- Created `src/models/baseline_models.py` and `src/evaluation/baseline_plots.py`.
- Trained and evaluated `DummyRegressor`, `LinearRegression`, `DummyClassifier`, and `LogisticRegression` on an aligned 80/20 stratified split (`4,256` train / `1,064` test, `random_state=42`).
- Saved all 4 fitted pipelines in `models/baseline/`.
- Generated structured metrics, predictions, and confusion matrices in `reports/baseline/`.
- Generated 6 evaluation charts in `visualizations/baseline/`.
- Created `tests/test_baseline_models.py` and ran the full `pytest` suite.

## 2. Test Results
- Command: `.venv\Scripts\python.exe -m pytest tests -v`
- Result: **21 passed in 3.28s** (all Phase 2–6 tests passed).

## 3. Restrictions & Integrity
- Raw and Phase 5 datasets remain unchanged.
- No Decision Trees, Random Forests, hyperparameter tuning, SMOTE, or `.git` initialization performed.

## 4. Final Status
**PHASE 6: PASS**

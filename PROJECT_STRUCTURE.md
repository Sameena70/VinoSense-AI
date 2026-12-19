# Project Structure: VinoSense AI

```text
VinoSense AI/
├── backend/                  # FastAPI inference & analytics API
│   └── app.py
├── configs/                  # Project configuration files
├── data/
│   ├── raw/                  # Official UCI Wine Quality CSVs (unmodified)
│   └── processed/            # Cleaned datasets & Phase 5 regression/classification splits
├── docs/                     # Structured project, model, and reproducibility docs
├── frontend/                 # React + TypeScript + Vite + Tailwind + Recharts UI
├── models/
│   ├── baseline/             # Phase 6 Dummy, Linear, and Logistic baselines
│   ├── decision_tree/        # Phase 7 Decision Trees & Phase 8 validation candidates
│   ├── random_forest/        # Phase 9 Random Forest models
│   └── tuned/                # Phase 10 RandomizedSearchCV tuned models
├── notebooks/                # Jupyter notebooks
├── reports/                  # Phase reports, evaluation JSON/CSVs, & dashboard QA
├── requirements/             # Python dependency specifications
│   └── requirements.txt
├── src/
│   ├── data/                 # Dataset audit, EDA, and cleaning pipelines
│   ├── evaluation/           # Metrics, plotting, feature importance, & CV evaluation
│   ├── features/             # Feature engineering & target preparation
│   ├── models/               # Baseline, Decision Tree, Random Forest, & tuning scripts
│   └── verification/         # End-to-end ML & Playwright browser QA scripts
├── tests/                    # Pytest suite (ML + FastAPI backend)
├── visualizations/           # 70 high-resolution PNG charts across all phases
├── .gitignore                # Git ignore rules (Python, venv, node_modules, dist, cache)
├── PROJECT_REQUIREMENTS.md   # Initial project requirements
├── PROJECT_STRUCTURE.md      # Directory and file layout reference
└── README.md                 # GitHub-ready project overview & startup guide
```

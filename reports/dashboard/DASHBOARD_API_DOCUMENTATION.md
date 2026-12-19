# Dashboard API Documentation – VinoSense AI
- `GET /api/health` — Backend & model readiness
- `GET /api/overview` — Dataset counts, quality distribution, best model metrics
- `GET /api/datasets/summary?wine_type=all|red|white` — Summary stats & correlations
- `GET /api/datasets/records?wine_type=all|red|white&page=1&page_size=10` — Paginated records
- `GET /api/models/metrics` — Phase 12 regression & classification metrics
- `GET /api/models/feature-importance` — Phase 11 native & permutation importance
- `POST /api/predict/regression` — Tuned RF Regressor prediction
- `POST /api/predict/classification` — Tuned RF Classifier prediction + probabilities

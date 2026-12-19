# Decision Tree Complexity Experiments – VinoSense AI

## 1. Experiment Design
- Conducted strictly on an 80/20 validation split of the **Phase 6 training set only** (`3,404` train / `852` validation). The `1,064` Phase 6 test records were completely excluded.
- Tested `max_depth` in `[2, 3, 5, 8, None]` and `min_samples_leaf` in `[1, 2, 5, 10]`.

## 2. Validation Results
- **Best Regression Candidate**: `max_depth=5`, `min_samples_leaf=10` (Validation `R² = 0.2460`).
- **Best Classification Candidate**: `max_depth=8`, `min_samples_leaf=1` (Validation `Macro F1 = 0.5232`).
- Limiting tree depth substantially reduces the train-validation gap compared to unconstrained trees (`max_depth=None`).

# Decision Tree Overfitting Analysis – VinoSense AI

## 1. Structural Complexity
| Model | Depth | Leaves | Total Nodes | Median Leaf Size |
| --- | ---: | ---: | ---: | ---: |
| `DecisionTreeRegressor` | 25 | 1,392 | 2,783 | 2.0 |
| `DecisionTreeClassifier` | 25 | 1,110 | 2,219 | 2.0 |

## 2. Why Deep Trees Memorize Training Data
- With `max_depth=None`, both trees grow to depth `25` with median leaf sizes of `2.0` samples (and minimum leaf size `1`).
- **Regression**: Train `R² = 1.0000` vs. Test `R² = -0.1423` (worse than `LinearRegression` `0.3494`).
- **Classification**: Train `Accuracy = 1.0000` vs. Test `Accuracy = 0.5254` (worse than `LogisticRegression` `0.6062`).
- This large generalization gap is classic high-variance overfitting.

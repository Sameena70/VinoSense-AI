# Decision Tree Visualization Guide – VinoSense AI

## 1. How to Read a Decision Tree
- Each internal node displays a **split condition** (e.g., `alcohol <= 0.15`), **impurity** (`squared_error` for regression, `gini` for classification), **samples** reaching that node, and **value** (mean predicted quality for regression; class counts for classification).
- **Left branch** = condition is `True`; **Right branch** = condition is `False`.
- **Leaf nodes** have no children and output the final prediction.

## 2. Visualizations Generated (`visualizations/decision_tree/structure/`)
- `regression_tree_full.png` & `classification_tree_full.png`: Complete unpruned trees (depth `25`).
- `regression_tree_readable.png` & `classification_tree_readable.png`: **Truncated views (`max_depth=3`)** for human readability.
- *Note*: Rendered using `sklearn.tree.plot_tree` (Matplotlib) since Graphviz is not installed.

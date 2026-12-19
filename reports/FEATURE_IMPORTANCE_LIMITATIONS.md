# Feature Importance Limitations – VinoSense AI

- **Correlation Sharing**: Correlated features (e.g., `alcohol` and `density`; `free sulfur dioxide` and `total sulfur dioxide`) split importance between them.
- **No Causation**: High importance indicates predictive reliance by the model, not causal influence on wine quality.
- **Post-hoc Test Set**: Permutation importance on the test set is strictly for interpretation, not model selection.

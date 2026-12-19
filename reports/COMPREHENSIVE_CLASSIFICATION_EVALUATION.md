# Comprehensive Classification Evaluation – VinoSense AI

| Model | CV Macro F1 (Mean ± Std) | Train Macro F1 | Test Macro F1 | Test Accuracy | Test Balanced Acc. |
| --- | ---: | ---: | ---: | ---: | ---: |
| `DummyClassifier` | 0.2026 ± 0.0002 | 0.2026 | 0.2027 | 0.4370 | 0.3333 |
| `LogisticRegression` | 0.5496 ± 0.0151 | 0.5500 | 0.5693 | 0.6062 | 0.5587 |
| `DecisionTreeClassifier` | 0.4950 ± 0.0082 | 1.0000 | 0.5028 | 0.5254 | 0.5009 |
| `RandomForestClassifier` | 0.5812 ± 0.0181 | 1.0000 | 0.6122 | 0.6391 | 0.6007 |
| `TunedDecisionTreeClassifier` | 0.5413 ± 0.0136 | 0.5786 | 0.5675 | 0.6024 | 0.5528 |
| `TunedRandomForestClassifier` | 0.5857 ± 0.0140 | 1.0000 | 0.6216 | 0.6429 | 0.6086 |

- **Best Classification Model**: `TunedRandomForestClassifier` (highest CV Macro F1 `0.5857` and best test Macro F1 `0.6216`, Accuracy `0.6429`).

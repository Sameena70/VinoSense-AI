# Classification Baseline Evaluation – VinoSense AI

| Model | Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| `DummyClassifier(most_frequent)` | 0.4370 | 0.3333 | 0.2027 | 0.2658 |
| `LogisticRegression` | 0.6062 | 0.5587 | 0.5693 | 0.5992 |

- `LogisticRegression` outperforms the majority-class baseline across all metrics, reaching `60.62%` accuracy and `0.5693` Macro F1.

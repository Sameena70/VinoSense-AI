# Classification Target Preparation – VinoSense AI

## 1. Target Specification
- **Target Column**: `quality_class`
- **Mapping Thresholds**:
  - `Low`: `quality <= 5`
  - `Medium`: `quality == 6`
  - `High`: `quality >= 7`

## 2. Class Distribution (5,320 Records)
| Class | Count | Percentage |
| --- | ---: | ---: |
| `Low` | 1,988 | 37.37% |
| `Medium` | 2,323 | 43.67% |
| `High` | 1,009 | 18.97% |

- **Class Imbalance**: `High` is the minority class (`18.97%`). No SMOTE or resampling was applied in Phase 5.

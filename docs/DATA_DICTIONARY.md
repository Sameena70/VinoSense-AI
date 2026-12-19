# Data Dictionary – VinoSense AI
| Column | Type | Role | Description |
| --- | --- | --- | --- |
| `fixed acidity` | `float64` | Feature | Tartaric acid (g/dm³) |
| `volatile acidity` | `float64` | Feature | Acetic acid (g/dm³) |
| `citric acid` | `float64` | Feature | Citric acid (g/dm³) |
| `residual sugar` | `float64` | Feature | Remaining sugar (g/dm³) |
| `chlorides` | `float64` | Feature | Sodium chloride (g/dm³) |
| `free sulfur dioxide` | `float64` | Feature | Free SO₂ (mg/dm³) |
| `total sulfur dioxide` | `float64` | Feature | Total SO₂ (mg/dm³) |
| `density` | `float64` | Feature | Density (g/cm³) |
| `pH` | `float64` | Feature | Acidity/basicity |
| `sulphates` | `float64` | Feature | Potassium sulphate (g/dm³) |
| `alcohol` | `float64` | Feature | Alcohol (% vol) |
| `wine_type` | `object` | Feature | `red` or `white` |
| `quality` | `int64` | Regression Target | Sensory score (`3`–`9`) |
| `quality_class` | `object` | Classification Target | `Low` (`<=5`), `Medium` (`==6`), `High` (`>=7`) |

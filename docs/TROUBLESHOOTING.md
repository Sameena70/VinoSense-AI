# Troubleshooting – VinoSense AI
- **`ModuleNotFoundError: No module named 'src'`**: Set `$env:PYTHONPATH = "."` in PowerShell before running scripts directly.
- **`pytest-cov` unrecognized arguments**: `pytest-cov` is not installed in `.venv`; run `pytest tests -v` without `--cov`.

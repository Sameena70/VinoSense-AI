"""Backend FastAPI tests for VinoSense AI Dashboard."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import app  # noqa: E402

SAMPLE_PAYLOAD = {
    "fixed_acidity": 7.4,
    "volatile_acidity": 0.70,
    "citric_acid": 0.00,
    "residual_sugar": 1.9,
    "chlorides": 0.076,
    "free_sulfur_dioxide": 11.0,
    "total_sulfur_dioxide": 34.0,
    "density": 0.9978,
    "pH": 3.51,
    "sulphates": 0.56,
    "alcohol": 9.4,
    "wine_type": "red",
}


def test_health_and_overview() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["models_loaded"] is True

        ov = client.get("/api/overview")
        assert ov.status_code == 200
        assert ov.json()["dataset"]["cleaned_combined"] == 5320


def test_datasets_metrics_and_feature_importance() -> None:
    with TestClient(app) as client:
        assert client.get("/api/datasets/summary?wine_type=red").status_code == 200
        assert client.get("/api/datasets/records?page=1&page_size=5").status_code == 200
        m = client.get("/api/models/metrics")
        assert m.status_code == 200
        assert len(m.json()["regression"]) == 6
        fi = client.get("/api/models/feature-importance")
        assert fi.status_code == 200
        assert len(fi.json()["regression_native"]) == 13


def test_predictions_valid_and_invalid() -> None:
    with TestClient(app) as client:
        reg = client.post("/api/predict/regression", json=SAMPLE_PAYLOAD)
        assert reg.status_code == 200
        assert 0.0 <= reg.json()["predicted_quality"] <= 10.0

        cls = client.post("/api/predict/classification", json=SAMPLE_PAYLOAD)
        assert cls.status_code == 200
        data = cls.json()
        assert data["predicted_class"] in {"Low", "Medium", "High"}
        assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-2

        # Invalid range
        bad = {**SAMPLE_PAYLOAD, "alcohol": 99.0}
        assert client.post("/api/predict/regression", json=bad).status_code == 422

        # Missing field
        missing = {k: v for k, v in SAMPLE_PAYLOAD.items() if k != "pH"}
        assert client.post("/api/predict/classification", json=missing).status_code == 422

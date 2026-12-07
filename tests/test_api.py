from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_decision_and_reasons():
    payload = {"features": {"EXT_SOURCE_2": 0.5, "EXT_SOURCE_3": 0.5}}
    r = client.post("/predict", json=payload)
    body = r.json()
    assert r.status_code == 200
    assert 0 <= body["default_probability"] <= 1
    assert body["decision"] in ("approve", "refuse")
    assert len(body["top_reasons"]) == 5
    assert body["features_provided"] == 2
    assert body["features_expected"] == 109
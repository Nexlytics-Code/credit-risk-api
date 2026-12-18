import pytest
from fastapi.testclient import TestClient

from credit_risk import api

GOOD = {
    "limit_bal": 200000,
    "education": 1,
    "pay_status": [-1, -1, -1, -1, -1, -1],
    "bill_amounts": [5000, 4000, 6000, 3000, 2000, 4000],
    "payments": [4000, 6000, 3000, 2000, 4000, 3000],
}
RISKY = {
    "limit_bal": 20000,
    "education": 3,
    "pay_status": [3, 2, 2, 1, 1, 0],
    "bill_amounts": [21000, 20500, 20000, 19000, 18500, 18000],
    "payments": [0, 0, 200, 300, 0, 500],
}


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    body = client.get("/model-info").json()
    assert 0 < body["threshold"] < 1
    assert "fairness" in body


def test_risky_applicant_scores_higher(client):
    good = client.post("/score", json=GOOD).json()
    risky = client.post("/score", json=RISKY).json()
    assert risky["probability_of_default"] > good["probability_of_default"]
    assert risky["reasons"], "a high-risk applicant must get reason codes"
    assert good["decision"] in {"approve", "review", "decline"}


def test_rejects_wrong_history_length(client):
    bad = GOOD | {"pay_status": [0, 0, 0]}
    assert client.post("/score", json=bad).status_code == 422

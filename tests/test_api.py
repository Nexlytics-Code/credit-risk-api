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


def test_ui_is_served_at_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Credit risk scoring" in resp.text


def test_cpanel_entry_point_serves_api(model_dir, monkeypatch):
    """passenger_wsgi.py (cPanel) wraps the same app for WSGI servers."""
    import io
    import json
    import sys
    from pathlib import Path

    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    api.state.clear()
    sys.path.insert(0, str(Path(__file__).parents[1]))
    import passenger_wsgi

    environ = {
        "REQUEST_METHOD": "GET",
        "PATH_INFO": "/health",
        "SERVER_NAME": "test",
        "SERVER_PORT": "80",
        "wsgi.url_scheme": "http",
        "wsgi.input": io.BytesIO(),
        "wsgi.errors": sys.stderr,
        "QUERY_STRING": "",
    }
    status = {}
    body = b"".join(
        passenger_wsgi.application(environ, lambda s, h, exc_info=None: status.update(s=s))
    )
    assert status["s"].startswith("200")
    assert json.loads(body)["model_loaded"] is True

"""API tests that do not require loading model weights."""

from fastapi.testclient import TestClient

from src.api.main import app, service


client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["model_version"] == "4"


def test_empty_claim():
    response = client.post("/verify", json={"claim": ""})
    assert response.status_code == 422


def test_missing_claim():
    response = client.post("/verify", json={})
    assert response.status_code == 422


def test_claim_too_long():
    response = client.post(
        "/verify",
        json={"claim": "x" * 2001},
    )
    assert response.status_code == 422


def test_verify_mock(monkeypatch):
    def fake_verify(claim):
        return {
            "claim": claim,
            "verdict": "SUPPORT",
            "confidence": 1.0,
            "confidence_type": "weighted_vote_agreement",
            "evidence": [],
            "paper_ids": [],
            "report": None,
            "model_name": "ScientificClaimVerifier",
            "model_version": "4",
        }

    monkeypatch.setattr(service, "verify", fake_verify)

    response = client.post(
        "/verify",
        json={"claim": "Scientific claims require evidence."},
    )

    assert response.status_code == 200
    assert response.json()["verdict"] == "SUPPORT"
    assert response.json()["model_version"] == "4"

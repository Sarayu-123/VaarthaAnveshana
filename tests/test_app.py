"""Automated tests for VaarthaAnveshana API and evidence helpers."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.evidence import build_search_query


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert "dataset" in body
    assert "models" in body
    assert "ensemble" in body["models"]
    assert body["dataset"]["total_samples"] >= 100


def test_frontend_index_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Fake News Verifier" in resp.text
    assert "logoutButton" not in resp.text


def test_predict_rejects_empty_text(client):
    resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 200
    assert resp.json() == {"error": "No text provided"}


def test_predict_fake_and_real_with_explainability(client):
    fake_resp = client.post(
        "/predict",
        json={
            "text": "URGENT: Miracle lemon water cures every disease overnight, forward before deleted!",
            "include_evidence": False,
        },
    )
    assert fake_resp.status_code == 200
    fake_data = fake_resp.json()
    assert fake_data["prediction"] in {"FAKE", "REAL"}
    assert 0.0 <= fake_data["confidence"] <= 1.0
    assert "semantic_confidence" in fake_data
    assert "tfidf_confidence" in fake_data
    assert "top_signals" in fake_data
    assert fake_data["evidence"] == []
    assert fake_data["evidence_status"] == "disabled"

    real_resp = client.post(
        "/predict",
        json={
            "text": "Reserve Bank announces updated digital payment security guidelines for financial institutions.",
            "include_evidence": False,
        },
    )
    assert real_resp.status_code == 200
    real_data = real_resp.json()
    assert real_data["prediction"] in {"FAKE", "REAL"}
    assert real_data["language_detected"] == "en"


def test_predict_multilingual_and_mocked_evidence(client):
    sample_evidence = [
        {
            "title": "Sample Official Report",
            "source": "Press Information Bureau",
            "url": "https://example.com/report",
            "published_at": "Wed, 16 Dec 2026 10:00:00 GMT",
            "snippet": "",
            "kind": "news",
        }
    ]
    with patch("backend.app.retrieve_evidence", return_value=(sample_evidence, "ok")) as mock_ev:
        resp = client.post(
            "/predict",
            json={
                "text": "भारतीय अंतरिक्ष अनुसंधान संगठन ने नया उपग्रह सफलतापूर्वक लॉन्च किया",
                "language_hint": "hi",
                "include_evidence": True,
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["language_detected"] == "hi"
    assert data["evidence_status"] == "ok"
    assert data["evidence"] == sample_evidence
    mock_ev.assert_called_once()


def test_build_search_query_strips_urls_and_stopwords():
    query = build_search_query(
        "The Reserve Bank of India issued guidelines https://example.com/news!",
        lang="en",
    )
    assert "https://" not in query
    assert "Reserve" in query
    assert "the" not in query.lower().split()

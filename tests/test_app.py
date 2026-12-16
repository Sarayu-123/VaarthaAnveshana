"""Automated tests for VaarthaAnveshana API, inference, and evidence helpers."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.app import _resolve_language, app
from backend.evidence import (
    _filter_wikipedia_results,
    _parse_google_news_xml,
    build_search_query,
    format_pub_date,
)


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
    # Ensure dropdown only lists the 5 trained languages
    assert 'value="hi"' in resp.text
    assert 'value="ta"' not in resp.text


def test_predict_rejects_empty_and_oversized_text(client):
    empty_resp = client.post("/predict", json={"text": "   "})
    assert empty_resp.status_code == 400
    assert empty_resp.json() == {"error": "No text provided"}

    oversized = client.post("/predict", json={"text": "a" * 5001})
    assert oversized.status_code == 422


def test_predict_fake_and_real_verdicts(client):
    fake_resp = client.post(
        "/predict",
        json={
            "text": "URGENT: Miracle lemon water cures every viral disease overnight, forward now!",
            "include_evidence": False,
        },
    )
    assert fake_resp.status_code == 200
    fake_data = fake_resp.json()
    assert fake_data["prediction"] == "FAKE"
    assert 0.5 < fake_data["confidence"] <= 1.0
    assert "semantic_confidence" in fake_data
    assert "tfidf_confidence" in fake_data
    assert "top_signals" in fake_data
    assert "embedding_preview" not in fake_data
    assert fake_data["evidence"] == []
    assert fake_data["evidence_status"] == "disabled"

    real_resp = client.post(
        "/predict",
        json={
            "text": "Reserve Bank of India updates digital payment security guidelines",
            "include_evidence": False,
        },
    )
    assert real_resp.status_code == 200
    real_data = real_resp.json()
    assert real_data["prediction"] == "REAL"
    assert real_data["language_detected"] == "en"
    assert fake_data["ensemble_fake_prob"] > real_data["ensemble_fake_prob"]


def test_predict_multilingual_and_mocked_evidence(client):
    sample_evidence = [
        {
            "title": "Sample Official Report",
            "source": "Press Information Bureau",
            "url": "https://example.com/report",
            "published_at": "16 Dec 2026",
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


def test_evidence_query_cleaning_and_formatting():
    query = build_search_query(
        "URGENT BREAKING: The Reserve Bank of India issued guidelines https://example.com/news!",
        lang="en",
    )
    assert "https://" not in query
    assert "urgent" not in query.lower().split()
    assert "Reserve" in query
    assert format_pub_date("Fri, 18 Oct 2024 07:00:00 GMT") == "18 Oct 2024"


def test_evidence_wikipedia_relevance_and_rss_parser():
    noisy_results = [
        {"title": "List of Christmas films", "snippet": "Bob Hope in The <span class='searchmatch'>Lemon</span> Drop Kid"},
        {"title": "Lemon water", "snippet": "<span class='searchmatch'>Lemon</span> <span class='searchmatch'>water</span> is a beverage"},
    ]
    filtered = _filter_wikipedia_results(noisy_results, query="lemon water viral disease", wiki_lang="en")
    assert len(filtered) == 1
    assert filtered[0]["title"] == "Lemon water"

    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><item>
      <title>RBI updates guidelines - Reuters</title>
      <link>https://news.google.com/rss/articles/test</link>
      <pubDate>Wed, 16 Dec 2026 10:00:00 GMT</pubDate>
      <source>Reuters</source>
    </item></channel></rss>"""
    parsed = _parse_google_news_xml(rss_xml)
    assert len(parsed) == 1
    assert parsed[0]["title"] == "RBI updates guidelines"
    assert parsed[0]["source"] == "Reuters"
    assert parsed[0]["published_at"] == "16 Dec 2026"


def test_resolve_language_handles_short_headlines_and_hints():
    # langdetect often guesses "ro" or "no" on short English headlines
    assert _resolve_language("RBI cuts repo rate", "auto") == "en"
    assert _resolve_language("Fake alert now", "en") == "en"
    assert _resolve_language("रस्ते बंद झाले आहेत", "mr") == "mr"
    assert _resolve_language("కొత్త పథకం ప్రారంభం", "auto") == "te"
    assert _resolve_language("મધ્યમ વરસાદની આગાહી", "auto") == "gu"

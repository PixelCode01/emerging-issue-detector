import pytest
from fastapi.testclient import TestClient

import clustering


@pytest.fixture
def client(db, fake_embedder):
    import main
    return TestClient(main.app)


def ingest(client, text, tier="Free"):
    return client.post("/ingest", json={"text": text, "sdk_version": "v0.15", "region": "us-east", "user_tier": tier})


def test_ingest_analyze_insights(client):
    for i in range(4):
        assert ingest(client, f"login broken {i}", tier="Enterprise").status_code == 200
        assert ingest(client, f"webhook retries {i}").status_code == 200

    analyze = client.post("/analyze").json()
    assert analyze == {"processed_count": 8, "clusters_found": 2}

    clusters = client.get("/insights").json()["clusters"]
    assert [c["size"] for c in clusters] == [4, 4]
    # enterprise login cluster ranks first
    assert clusters[0]["impact_score"] == 40
    assert "login" in clusters[0]["samples"][0]
    assert clusters[0]["metadata"] == {"top_sdk_version": "v0.15", "top_region": "us-east"}
    # no GEMINI_API_KEY in tests, so the summary falls back to a sample
    assert clusters[0]["summary"].startswith("Needs Review:")

    health = client.get("/health").json()
    assert health["total_tickets"] == 8 and health["cluster_count"] == 2


def test_ingest_validates_input(client):
    assert client.post("/ingest", json={"text": "", "sdk_version": "v1", "region": "x"}).status_code == 422
    assert ingest(client, "hi", tier="Gold").status_code == 422


def test_ingest_rejects_blank_and_oversized_fields(client):
    base = {"text": "login fails", "sdk_version": "v1", "region": "eu"}
    assert client.post("/ingest", json={**base, "text": "   "}).status_code == 422
    assert client.post("/ingest", json={**base, "region": ""}).status_code == 422
    assert client.post("/ingest", json={**base, "text": "x" * 5001}).status_code == 422
    assert client.post("/ingest", json={**base, "sdk_version": "v" * 51}).status_code == 422
    assert client.post("/ingest", json={**base, "text": "  padded  "}).status_code == 200


def test_analyze_reports_missing_model(client, monkeypatch):
    def broken():
        raise clustering.EmbedderUnavailable("offline")

    monkeypatch.setattr(clustering, "get_embedder", broken)
    ingest(client, "something")
    response = client.post("/analyze")
    assert response.status_code == 503


def test_clear(client):
    ingest(client, "x")
    assert client.post("/clear").status_code == 200
    assert client.get("/tickets").json() == {"tickets": []}


def test_batch_ingest(client):
    tickets = [{"text": f"login fails {i}", "sdk_version": "v1", "region": "eu"} for i in range(3)]
    res = client.post("/ingest/batch", json={"tickets": tickets})
    assert res.status_code == 200
    assert res.json()["count"] == 3 and len(set(res.json()["ticket_ids"])) == 3
    assert client.get("/health").json()["total_tickets"] == 3


def test_batch_ingest_is_all_or_nothing(client):
    tickets = [{"text": "ok", "sdk_version": "v1", "region": "eu"}, {"text": " ", "sdk_version": "v1", "region": "eu"}]
    assert client.post("/ingest/batch", json={"tickets": tickets}).status_code == 422
    assert client.post("/ingest/batch", json={"tickets": []}).status_code == 422
    assert client.get("/health").json()["total_tickets"] == 0

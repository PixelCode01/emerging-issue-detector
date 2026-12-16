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
    # no GEMINI_API_KEY in tests, so the summary is built from the keywords
    assert any("login" in k for k in clusters[0]["keywords"])
    assert clusters[0]["summary"].startswith("Tickets about") and "login" in clusters[0]["summary"]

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


def test_insights_show_which_cluster_is_rising(client):
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    tickets = []
    # webhooks: 6 in the last day, 1 the day before -> rising
    for i in range(6):
        tickets.append({"text": f"webhook retries {i}", "sdk_version": "v1", "region": "eu",
                        "timestamp": (now - timedelta(hours=i + 1)).isoformat()})
    tickets.append({"text": "webhook retries old", "sdk_version": "v1", "region": "eu",
                    "timestamp": (now - timedelta(hours=30)).isoformat()})
    # login: all from last week, enterprise so it has the higher impact -> quiet
    for i in range(4):
        tickets.append({"text": f"login broken {i}", "sdk_version": "v1", "region": "eu", "user_tier": "Enterprise",
                        "timestamp": (now - timedelta(days=5, hours=i)).isoformat()})
    assert client.post("/ingest/batch", json={"tickets": tickets}).status_code == 200
    client.post("/analyze")

    by_impact = client.get("/insights").json()["clusters"]
    assert "login" in by_impact[0]["samples"][0]
    assert by_impact[0]["trend"]["label"] == "quiet"

    by_growth = client.get("/insights?sort=growth").json()["clusters"]
    assert "webhook" in by_growth[0]["samples"][0]
    assert by_growth[0]["trend"] == {"recent": 6, "previous": 1, "growth": 5.0, "label": "rising"}

    wide = client.get("/insights?window_hours=168").json()["clusters"]
    login = next(c for c in wide if "login" in c["samples"][0])
    assert login["trend"]["recent"] == 4


def test_ingest_rejects_future_timestamp(client):
    body = {"text": "x", "sdk_version": "v1", "region": "eu", "timestamp": "2999-01-01T00:00:00Z"}
    assert client.post("/ingest", json=body).status_code == 422


def test_timestamps_with_offsets_sort_by_real_time(client):
    base = {"sdk_version": "v1", "region": "eu-west"}
    client.post("/ingest", json={**base, "text": "earlier, sent from India", "timestamp": "2026-03-01T10:00:00+05:30"})
    client.post("/ingest", json={**base, "text": "later, sent in UTC", "timestamp": "2026-03-01T05:00:00Z"})

    tickets = client.get("/tickets").json()["tickets"]
    assert [t["text"] for t in tickets] == ["later, sent in UTC", "earlier, sent from India"]
    assert tickets[1]["timestamp"] == "2026-03-01T04:30:00+00:00"


def test_tickets_can_be_filtered_by_cluster(client):
    for text in ["webhook timeouts in eu-west"] * 6 + ["login page shows a blank screen"] * 6:
        ingest(client, text)
    client.post("/analyze")
    clusters = client.get("/insights").json()["clusters"]
    assert len(clusters) == 2

    first = clusters[0]["cluster_id"]
    tickets = client.get(f"/tickets?cluster_id={first}").json()["tickets"]
    assert len(tickets) == 6 and {t["cluster_id"] for t in tickets} == {first}
    assert len(client.get("/tickets?limit=3").json()["tickets"]) == 3
    assert len(client.get("/tickets").json()["tickets"]) == 12
    assert client.get("/tickets?limit=0").status_code == 422


def test_cluster_summaries_are_fetched_concurrently(client, monkeypatch):
    import threading
    import time
    import main

    texts = ["webhook timeouts in eu-west", "login page shows a blank screen",
             "billing shows the wrong currency", "app crash on startup"]
    for text in texts:
        for _ in range(6):
            ingest(client, text)
    client.post("/analyze")

    running, peak, lock = 0, 0, threading.Lock()

    def slow_summary(samples, fallback=""):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        time.sleep(0.2)
        with lock:
            running -= 1
        return "summary of " + samples[0]

    monkeypatch.setattr(main, "generate_pm_insight", slow_summary)
    clusters = client.get("/insights").json()["clusters"]
    assert len(clusters) == 4
    assert peak > 1
    # each summary still belongs to its own cluster
    assert all(c["summary"] == "summary of " + c["samples"][0] for c in clusters)


def test_clear_and_seed_need_admin(client, monkeypatch):
    import main
    from fastapi.testclient import TestClient
    # from the internet, with no ADMIN_TOKEN configured: refused
    outside = TestClient(main.app, client=("8.8.8.8", 50000))
    assert outside.post("/clear").status_code == 403
    assert outside.post("/seed").status_code == 403
    # a private address (Docker bridge, LAN) is fine without a token
    docker = TestClient(main.app, client=("172.17.0.1", 50000))
    assert docker.post("/clear").status_code == 200

    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    assert docker.post("/clear").status_code == 401
    assert outside.post("/clear", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert outside.post("/clear", headers={"X-Admin-Token": "s3cret"}).status_code == 200


def test_rename_resolve_and_reopen(client):
    for i in range(4):
        ingest(client, f"login broken {i}", tier="Enterprise")
        ingest(client, f"webhook retries {i}")
    client.post("/analyze")
    login = client.get("/insights").json()["clusters"][0]
    cid = login["cluster_id"]
    assert login["status"] == "open" and login["name"] is None

    assert client.patch(f"/clusters/{cid}", json={"name": "  Login outage "}).json()["name"] == "Login outage"
    assert client.patch(f"/clusters/{cid}", json={"resolved": True}).status_code == 200
    clusters = client.get("/insights").json()["clusters"]
    # resolved goes last even though it has the higher impact, and keeps its name
    assert clusters[-1]["cluster_id"] == cid
    assert clusters[-1]["status"] == "resolved" and clusters[-1]["name"] == "Login outage"

    ingest(client, "login broken again", tier="Enterprise")
    client.post("/analyze")
    login = next(c for c in client.get("/insights").json()["clusters"] if c["cluster_id"] == cid)
    assert login["status"] == "reopened" and login["new_since_resolved"] == 1
    assert login["name"] == "Login outage"

    client.patch(f"/clusters/{cid}", json={"resolved": False, "name": None})
    login = next(c for c in client.get("/insights").json()["clusters"] if c["cluster_id"] == cid)
    assert login["status"] == "open" and login["name"] is None

    assert client.patch("/clusters/999", json={"resolved": True}).status_code == 404
    assert client.patch(f"/clusters/{cid}", json={"name": "x" * 121}).status_code == 422


def test_insights_filters_count_only_matching_tickets(client):
    for i in range(4):
        ingest(client, f"login broken {i}", tier="Enterprise")
        ingest(client, f"webhook retries {i}")
    client.post("/analyze")

    enterprise = client.get("/insights?user_tier=Enterprise").json()["clusters"]
    assert len(enterprise) == 1 and enterprise[0]["size"] == 4
    assert "login" in enterprise[0]["samples"][0]
    assert client.get("/insights?region=ap-south").json()["clusters"] == []
    assert len(client.get("/insights?region=us-east&sdk_version=v0.15").json()["clusters"]) == 2

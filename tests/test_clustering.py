from datetime import datetime, timedelta, timezone
from uuid import uuid4

import clustering


def add(db, text, tier="Free", minutes=0):
    ts = (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)).isoformat()
    db.insert_ticket(str(uuid4()), text, ts, "v0.14", "eu-west", tier, "test")


def labels_by_text(db):
    with db.get_connection() as conn:
        return dict(conn.execute("SELECT text, cluster_id FROM tickets").fetchall())


def test_similar_tickets_end_up_together(db, fake_embedder):
    for i in range(4):
        add(db, f"login fails #{i}", minutes=i)
        add(db, f"webhook timeout #{i}", minutes=10 + i)

    clustering.process_tickets()
    labels = labels_by_text(db)

    login = {labels[f"login fails #{i}"] for i in range(4)}
    webhook = {labels[f"webhook timeout #{i}"] for i in range(4)}
    assert len(login) == 1 and len(webhook) == 1
    assert login != webhook
    assert -1 not in login | webhook


def test_second_run_does_not_reuse_cluster_ids_for_new_topics(db, fake_embedder):
    # Regression: only unclustered tickets used to be clustered, and HDBSCAN
    # starts numbering at 0 every run, so the new billing cluster got the
    # same id as the existing login cluster.
    for i in range(4):
        add(db, f"login fails #{i}", minutes=i)
    clustering.process_tickets()

    for i in range(4):
        add(db, f"billing charged twice #{i}", minutes=10 + i)
    clustering.process_tickets()

    labels = labels_by_text(db)
    login = {labels[f"login fails #{i}"] for i in range(4)}
    billing = {labels[f"billing charged twice #{i}"] for i in range(4)}
    assert login.isdisjoint(billing)


def test_embeddings_are_stored_and_reused(db, fake_embedder):
    for i in range(3):
        add(db, f"crash on start #{i}", minutes=i)
    clustering.process_tickets()
    clustering.process_tickets()

    assert fake_embedder.calls == 1
    assert all(t["embedding"] is not None for t in db.get_all_tickets_for_clustering())


def test_single_ticket_is_noise():
    assert clustering.cluster_embeddings([[0.0, 1.0]]) == [-1]
    assert clustering.cluster_embeddings([]) == []


def test_impact_score_weights_tiers_case_insensitively():
    tickets = [{"user_tier": "Enterprise"}, {"user_tier": "pro"}, {"user_tier": "Free"}, {"user_tier": None}]
    assert clustering.calculate_impact_score(tickets) == 10 + 3 + 1 + 1


def test_chatter_detection():
    from clustering import is_chatter
    for text in ["ok thanks", "thx!", "any update?", "??", "fixed it", "Hello", "ping", ""]:
        assert is_chatter(text), text
    for text in ["webhok broken?", "dashbord slow", "login fails again", "Still getting 500 on export"]:
        assert not is_chatter(text), text


def test_chatter_tickets_are_noise(db, fake_embedder):
    for i in range(4):
        add(db, f"login fails #{i}", minutes=i)
        add(db, f"webhook timeout #{i}", minutes=10 + i)
    for i, text in enumerate(["thx", "ok thanks", "any update?", "ping"]):
        add(db, text, minutes=20 + i)

    clustering.process_tickets()
    labels = labels_by_text(db)

    assert {labels[t] for t in ["thx", "ok thanks", "any update?", "ping"]} == {-1}
    assert -1 not in {labels[f"login fails #{i}"] for i in range(4)}
    assert -1 not in {labels[f"webhook timeout #{i}"] for i in range(4)}


def test_close_clusters_are_merged_and_renumbered():
    import numpy as np
    a = np.array([1.0, 0.0, 0.0])
    a2 = np.array([0.9, 0.3, 0.0])   # cosine ~0.95 with a
    b = np.array([0.0, 0.0, 1.0])
    emb = [a, a, a2, a2, b, b, a]
    labels = [5, 5, 7, 7, 2, 2, -1]
    merged = clustering.merge_similar_clusters(emb, labels, threshold=0.45)
    assert merged[0] == merged[2] and merged[4] != merged[0]
    assert merged[-1] == -1
    assert set(merged) - {-1} == {0, 1}


def test_merge_leaves_dissimilar_clusters_alone():
    import numpy as np
    emb = [np.eye(3)[0], np.eye(3)[1], np.eye(3)[2]]
    assert clustering.merge_similar_clusters(emb, [0, 1, 2], threshold=0.45) == [0, 1, 2]


def test_cluster_ids_stay_the_same_when_new_tickets_arrive(db, fake_embedder):
    for i in range(4):
        add(db, f"webhook timeout #{i}", minutes=i)
        add(db, f"login fails #{i}", minutes=10 + i)
    clustering.process_tickets()
    before = labels_by_text(db)

    # a new topic that HDBSCAN may well number 0 this time
    for i in range(4):
        add(db, f"billing charged twice #{i}", minutes=20 + i)
    clustering.process_tickets()
    after = labels_by_text(db)

    assert after["webhook timeout #0"] == before["webhook timeout #0"]
    assert after["login fails #0"] == before["login fails #0"]
    new_id = after["billing charged twice #0"]
    assert new_id not in {before["webhook timeout #0"], before["login fails #0"]}


def test_stabilize_labels_reuses_ids_by_overlap():
    old = {"a": 5, "b": 5, "c": 7, "d": 7, "e": None}
    new = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 1, "f": 2, "g": clustering.NOISE}
    out = clustering.stabilize_labels(new, old)
    assert out["a"] == out["b"] == 5
    assert out["c"] == out["d"] == out["e"] == 7
    assert out["f"] == 8                 # new cluster: above every old id
    assert out["g"] == clustering.NOISE


def test_stabilize_labels_gives_a_split_cluster_one_old_id():
    old = {"a": 3, "b": 3, "c": 3, "d": 3}
    new = {"a": 0, "b": 0, "c": 1, "d": 1}
    out = clustering.stabilize_labels(new, old)
    assert sorted({out["a"], out["c"]}) == [3, 4]   # the bigger or first half keeps 3


def test_representative_texts_prefers_the_centre():
    from clustering import representative_texts
    import numpy as np
    tickets = [
        {"text": "odd one out", "embedding": np.array([0.0, 1.0], dtype=np.float32)},
        {"text": "typical a", "embedding": np.array([1.0, 0.1], dtype=np.float32)},
        {"text": "typical a", "embedding": np.array([1.0, 0.1], dtype=np.float32)},
        {"text": "typical b", "embedding": np.array([1.0, 0.0], dtype=np.float32)},
        {"text": "not embedded yet", "embedding": None},
    ]
    assert representative_texts(tickets) == ["typical a", "typical b"]
    assert representative_texts(tickets[4:]) == ["not embedded yet"]

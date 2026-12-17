import logging
import os
import re

import hdbscan
import numpy as np

from database import get_all_tickets_for_clustering, save_embeddings, update_cluster_labels

logger = logging.getLogger(__name__)

MODEL_NAME = "all-MiniLM-L6-v2"
NOISE = -1

_embedder = None


class EmbedderUnavailable(RuntimeError):
    pass


def get_embedder():
    """Load the sentence-transformers model on first use.

    Loading it at import time made every `import main` (tests, the seed
    script, uvicorn reloads) pay for a ~90 MB model download/load.
    """
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embedder = SentenceTransformer(MODEL_NAME)
            logger.info("Loaded embedding model %s", MODEL_NAME)
        except Exception as e:  # no network, HF hub down, missing package...
            raise EmbedderUnavailable(f"Could not load {MODEL_NAME}: {e}") from e
    return _embedder


def embed(texts):
    vectors = get_embedder().encode(list(texts))
    return np.asarray(vectors, dtype=np.float32)


# Tickets made only of these words carry no issue to cluster ("thx", "any
# update?", "fixed it"). With the real model they formed their own clusters
# and crowded the insights; now they're marked as noise up front.
CHATTER_WORDS = {
    "ok", "okay", "k", "thanks", "thank", "thx", "ty", "you", "ping", "bump", "nvm", "never", "mind",
    "hello", "hi", "hey", "any", "update", "updates", "news", "fixed", "solved", "resolved", "it", "now",
    "test", "testing", "ticket", "ignore", "this", "please", "pls", "plz", "yes", "no", "sure", "cool",
    "great", "works", "working", "done", "all", "good", "lol", "hmm", "again", "still", "same", "here",
}
WORD_RE = re.compile(r"[a-z0-9']+")


def is_chatter(text):
    """True for tickets with no content beyond greetings, thanks or bumps."""
    words = WORD_RE.findall((text or "").lower())
    return all(w in CHATTER_WORDS for w in words)


# Clusters whose mean embeddings are at least this similar (cosine) are
# merged after HDBSCAN. On the seed data the same webhook incident came out
# as three clusters at 0.48-0.67 similarity, while unrelated issues were at
# 0.24 or below.
MERGE_SIMILARITY = float(os.environ.get("CLUSTER_MERGE_SIMILARITY", "0.45"))


def merge_similar_clusters(embeddings, labels, threshold=None):
    """Merge clusters whose centroids are close, then renumber them 0..n-1."""
    threshold = MERGE_SIMILARITY if threshold is None else threshold
    embeddings = np.asarray(embeddings, dtype=np.float32)
    ids = sorted(set(labels) - {NOISE})
    if len(ids) < 2:
        return list(labels)
    centroids = []
    for cid in ids:
        c = embeddings[[i for i, label in enumerate(labels) if label == cid]].mean(axis=0)
        centroids.append(c / (np.linalg.norm(c) or 1.0))
    centroids = np.vstack(centroids)
    sim = centroids @ centroids.T

    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            if sim[a, b] >= threshold:
                parent[find(b)] = find(a)

    root_to_new = {}
    mapping = {}
    for idx, cid in enumerate(ids):
        mapping[cid] = root_to_new.setdefault(find(idx), len(root_to_new))
    return [mapping.get(label, NOISE) for label in labels]


# Tickets closer than this (Euclidean distance between the unit-length
# embeddings) end up in the same cluster.
CLUSTER_SELECTION_EPSILON = 0.8


def cluster_embeddings(embeddings):
    """Return one HDBSCAN label per row; -1 means noise.

    min_cluster_size shrinks for small datasets so a handful of manually
    added tickets can still form a cluster instead of all being noise.
    """
    n = len(embeddings)
    if n < 2:
        return [NOISE] * n

    min_size = max(2, min(5, n // 4)) if n >= 8 else 2
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_size,
        min_samples=1,
        cluster_selection_epsilon=CLUSTER_SELECTION_EPSILON,
    )
    labels = [int(label) for label in clusterer.fit_predict(embeddings)]
    return merge_similar_clusters(embeddings, labels)


def stabilize_labels(new_labels, old_labels):
    """Renumber this run's clusters so they keep the ids of the previous run.

    HDBSCAN numbers clusters from 0 every time, so without this the same
    issue could be "cluster 2" today and "cluster 0" after the next ticket
    arrives, which breaks links, bookmarks and any comparison between runs.

    new_labels / old_labels: dicts of ticket_id -> cluster id (NOISE or None
    for none). Each new cluster takes the old id it shares the most tickets
    with (each old id used once, biggest overlaps first); clusters with no
    match get ids above every id used before.
    """
    new_members, old_ids = {}, set()
    for tid, label in new_labels.items():
        if label != NOISE:
            new_members.setdefault(label, set()).add(tid)
    overlaps = []
    for new_id, members in new_members.items():
        counts = {}
        for tid in members:
            old = old_labels.get(tid)
            if old is not None and old != NOISE:
                counts[old] = counts.get(old, 0) + 1
        overlaps += [(n, new_id, old) for old, n in counts.items()]
    old_ids = {o for o in old_labels.values() if o is not None and o != NOISE}

    mapping, taken = {}, set()
    for n, new_id, old in sorted(overlaps, key=lambda x: (-x[0], x[1], x[2])):
        if new_id not in mapping and old not in taken:
            mapping[new_id] = old
            taken.add(old)
    next_id = max(old_ids, default=-1) + 1
    for new_id in sorted(new_members):
        if new_id not in mapping:
            mapping[new_id] = next_id
            next_id += 1
    return {tid: (NOISE if label == NOISE else mapping[label]) for tid, label in new_labels.items()}


def process_tickets():
    """Embed any tickets that don't have a vector yet, then re-cluster everything.

    This used to cluster only the tickets with no cluster_id. HDBSCAN numbers
    clusters from 0 on every run, so the second batch's "cluster 0" was saved
    under the same id as the first batch's unrelated "cluster 0" and /insights
    merged them. Re-clustering all tickets keeps ids consistent, and with
    stored embeddings it's cheap at this scale.

    Returns a list of (cluster_id, ticket_id).
    """
    tickets = get_all_tickets_for_clustering()
    if not tickets:
        logger.info("No tickets to cluster.")
        return []

    missing = [t for t in tickets if t["embedding"] is None]
    if missing:
        logger.info("Embedding %d new tickets...", len(missing))
        vectors = embed(t["text"] for t in missing)
        save_embeddings([(v, t["id"]) for v, t in zip(vectors, missing)])
        for t, v in zip(missing, vectors):
            t["embedding"] = v

    content = [t for t in tickets if not is_chatter(t["text"])]
    labels = cluster_embeddings(np.vstack([t["embedding"] for t in content])) if content else []
    label_by_id = {t["id"]: label for t, label in zip(content, labels)}
    label_by_id = stabilize_labels(
        {t["id"]: label_by_id.get(t["id"], NOISE) for t in tickets},
        {t["id"]: t.get("cluster_id") for t in tickets},
    )
    updates = [(label_by_id[t["id"]], t["id"]) for t in tickets]
    update_cluster_labels(updates)

    found = len(set(label_by_id.values()) - {NOISE})
    if len(content) < len(tickets):
        logger.info("Marked %d chit-chat tickets as noise.", len(tickets) - len(content))
    logger.info("Clustered %d tickets into %d clusters.", len(tickets), found)
    return updates


def representative_texts(tickets, n=2):
    """The n different ticket texts closest to the cluster's centre.

    The cards used to show the cluster's first tickets, which could be the
    odd ones out. Tickets without an embedding are only used if there aren't
    n embedded ones.
    """
    embedded = [t for t in tickets if t.get("embedding") is not None]
    ordered = []
    if embedded:
        vectors = np.vstack([t["embedding"] for t in embedded]).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
        centre = vectors.mean(axis=0)
        ordered = [embedded[i] for i in np.argsort(-(vectors @ centre), kind="stable")]
    ordered += [t for t in tickets if t.get("embedding") is None]
    return list(dict.fromkeys(t["text"] for t in ordered))[:n]


TIER_WEIGHTS = {"enterprise": 10, "pro": 3, "free": 1}


def calculate_impact_score(cluster_tickets):
    """Rough priority score: Enterprise tickets count 10, Pro 3, everything else 1.

    A weighted count rather than a model, but it's enough to push a problem
    hitting a few big customers above a pile of free-tier noise.
    """
    return sum(TIER_WEIGHTS.get(str(t.get("user_tier") or "").lower(), 1) for t in cluster_tickets)

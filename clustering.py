import logging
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
        cluster_selection_epsilon=0.8,
    )
    return [int(label) for label in clusterer.fit_predict(embeddings)]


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
    updates = [(label_by_id.get(t["id"], NOISE), t["id"]) for t in tickets]
    update_cluster_labels(updates)

    found = len(set(labels) - {NOISE})
    if len(content) < len(tickets):
        logger.info("Marked %d chit-chat tickets as noise.", len(tickets) - len(content))
    logger.info("Clustered %d tickets into %d clusters.", len(tickets), found)
    return updates


TIER_WEIGHTS = {"enterprise": 10, "pro": 3, "free": 1}


def calculate_impact_score(cluster_tickets):
    """Rough priority score: Enterprise tickets count 10, Pro 3, everything else 1.

    A weighted count rather than a model, but it's enough to push a problem
    hitting a few big customers above a pile of free-tier noise.
    """
    return sum(TIER_WEIGHTS.get(str(t.get("user_tier") or "").lower(), 1) for t in cluster_tickets)

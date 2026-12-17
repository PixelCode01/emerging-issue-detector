"""Build the demo that GitHub Pages serves.

Generates the 500 test tickets, clusters them with the real embedding model,
and saves the tickets, their clusters and each cluster's summary, keywords
and ticket embeddings into data.json. demo.js then plays the API in the
browser: Clear Data, Run with Test Data, Re-Run Clustering Engine, submitting
tickets, CSV import, filters, naming and resolving clusters all work. Tickets
you type are embedded in the browser with the same model and join the cluster
holding the closest ticket, if it's within the clustering's distance limit.

    python demo/build.py _site            # real model
    python demo/build.py _site --fake     # test embedder, for checking the page
"""
import json
import os
import random
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ["TICKETS_DB"] = os.path.join(tempfile.mkdtemp(), "demo.db")
os.environ.pop("GEMINI_API_KEY", None)  # summaries come from the keywords


def main(out, fake=False):
    import clustering
    if fake:
        from tests.conftest import FakeEmbedder
        clustering._embedder = FakeEmbedder()

    from fastapi.testclient import TestClient
    import generate_data
    import main as app_module
    from database import get_all_tickets, get_all_tickets_for_clustering

    random.seed(7)
    generate_data.main()
    clustering.process_tickets()
    built = datetime.now(timezone.utc)

    client = TestClient(app_module.app)
    insights = client.get("/insights?sort=impact").json()["clusters"]
    vectors = {t["id"]: np.asarray(t["embedding"], dtype=np.float32) for t in get_all_tickets_for_clustering()}
    rows = get_all_tickets(limit=100000)

    # The clustering's distance limit (Euclidean, between unit vectors) as a
    # cosine similarity.
    join_similarity = 1 - clustering.CLUSTER_SELECTION_EPSILON ** 2 / 2
    clusters = {}
    for c in insights:
        members = {}
        for r in rows:
            if r["cluster_id"] == c["cluster_id"] and r["text"] not in members:
                v = vectors[r["id"]]
                members[r["text"]] = [round(float(x), 4) for x in v / np.linalg.norm(v)]
        clusters[str(c["cluster_id"])] = {
            "summary": c["summary"],
            "keywords": c["keywords"],
            "samples": c["samples"],
            "members": list(members.values()),  # one vector per distinct ticket text
        }

    tickets = []
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        ts = datetime.fromisoformat(r["timestamp"])
        tickets.append({
            "text": r["text"],
            "age": round((built - ts).total_seconds()),  # seconds before the build
            "sdk_version": r["sdk_version"],
            "region": r["region"],
            "user_tier": r["user_tier"],
            "source": r["source"],
            "cluster_id": r["cluster_id"],
        })

    data = {
        "built": built.isoformat(timespec="minutes"),
        "model": clustering.MODEL_NAME,
        "tickets": tickets,
        "clusters": clusters,
        "join_similarity": round(join_similarity, 4),
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    shutil.copy(ROOT / "demo" / "demo.js", out / "demo.js")
    page = (ROOT / "static" / "index.html").read_text()
    tag = '<script src="https://cdn.tailwindcss.com"></script>'
    assert tag in page
    page = page.replace(tag, tag + '\n    <script src="demo.js"></script>', 1)
    (out / "index.html").write_text(page)
    print(f"{len(clusters)} clusters from {len(tickets)} tickets -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "_site", fake="--fake" in sys.argv)

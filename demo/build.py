"""Build the read-only demo that GitHub Pages serves.

Seeds the 500 test tickets, clusters them with the real embedding model, and
saves what the dashboard's GET requests return into data.json. demo.js then
answers those requests in the browser, so the page needs no server.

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

    random.seed(7)
    generate_data.main()
    clustering.process_tickets()

    client = TestClient(app_module.app)
    get = lambda path: client.get(path).json()
    insights = {sort: get(f"/insights?sort={sort}") for sort in ("impact", "growth")}
    cluster_ids = [c["cluster_id"] for c in insights["impact"]["clusters"]]
    data = {
        "built": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "health": get("/health"),
        "insights": insights,
        "tickets": get("/tickets"),
        "cluster_tickets": {str(c): get(f"/tickets?limit=500&cluster_id={c}") for c in cluster_ids},
    }

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(json.dumps(data))
    shutil.copy(ROOT / "demo" / "demo.js", out / "demo.js")
    page = (ROOT / "static" / "index.html").read_text()
    tag = '<script src="https://cdn.tailwindcss.com"></script>'
    assert tag in page
    page = page.replace(tag, tag + '\n    <script src="demo.js"></script>', 1)
    (out / "index.html").write_text(page)
    print(f"{len(cluster_ids)} clusters from {data['health']['total_tickets']} tickets -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "_site", fake="--fake" in sys.argv)

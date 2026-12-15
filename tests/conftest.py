import os
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # main.py mounts ./static
os.environ.setdefault("TICKETS_DB", os.path.join(tempfile.mkdtemp(), "import.db"))
os.environ.pop("GEMINI_API_KEY", None)

import clustering  # noqa: E402
import database  # noqa: E402

# Stand-in for sentence-transformers so tests don't need torch or a model
# download. Tickets about the same topic get nearly identical vectors.
TOPICS = ["login", "webhook", "billing", "crash"]


class FakeEmbedder:
    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        rng = np.random.default_rng(0)
        out = []
        for text in texts:
            vec = np.zeros(len(TOPICS) + 1, dtype=np.float32)
            hits = [i for i, t in enumerate(TOPICS) if t in text.lower()]
            if hits:
                vec[hits[0]] = 1.0
                vec += rng.normal(0, 0.01, vec.shape).astype(np.float32)
            else:
                # noise: spread out in random directions
                vec = rng.normal(0, 1, vec.shape).astype(np.float32) * 3
            out.append(vec)
        return np.array(out)


@pytest.fixture
def fake_embedder(monkeypatch):
    fake = FakeEmbedder()
    monkeypatch.setattr(clustering, "_embedder", fake)
    return fake


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", str(tmp_path / "tickets.db"))
    database.init_db()
    return database

# Emerging Issue Detector

[![Tests](https://github.com/PixelCode01/emerging-issue-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/PixelCode01/emerging-issue-detector/actions/workflows/tests.yml)

Groups incoming support tickets by meaning so a PM can see which problems are
growing, instead of reading tickets one by one. Tickets are embedded with
`sentence-transformers`, clustered with HDBSCAN, ranked by how many (and which)
customers they affect, and each cluster gets a one-line summary from Gemini.

![Dashboard](assets/Screenshot_20260522_172153.png)

## Running it

Python 3.11+.

```bash
make install
export GEMINI_API_KEY=...   # optional, only used for the cluster summaries
make run
```

Open http://localhost:8000, click **Run with Test Data** to load 500 synthetic tickets,
then **Re-Run Clustering Engine**. API docs are at http://localhost:8000/docs.

The embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded on the first
analysis run.

## How it works

1. `POST /ingest` stores a ticket (text, SDK version, region, customer tier,
   source) in SQLite. `POST /ingest/batch` takes `{"tickets": [...]}` with up
   to 1000 tickets and stores them in one transaction.
2. `POST /analyze` embeds tickets that don't have a vector yet, stores the
   vectors as float32 BLOBs next to the ticket, and re-runs HDBSCAN over all of
   them. Tickets that don't belong anywhere get label `-1` and are left out of
   the insights.
3. `GET /insights` returns one entry per cluster with its size, most common SDK
   version and region, two sample tickets, a summary, and an impact score
   (Enterprise ticket = 10, Pro = 3, Free = 1). Clusters are sorted by impact.

```json
{
  "cluster_id": 0,
  "size": 42,
  "impact_score": 140,
  "metadata": { "top_sdk_version": "v0.14", "top_region": "eu-west" },
  "summary": "EU customers on SDK v0.14 are hitting webhook timeouts that block their pipelines.",
  "samples": [
    "Critical: Events dropping in eu-west blocking downstream pipelines due to webhook timeouts!",
    "Getting webhook timeouts constantly."
  ]
}
```

Other endpoints: `GET /tickets` (latest 100), `GET /health` (counts and noise
ratio), `POST /seed`, `POST /clear`.

If `GEMINI_API_KEY` isn't set, or every Gemini model fails, the summary falls
back to the first sample ticket. Successful summaries are cached in memory so
re-opening the dashboard doesn't use up the free-tier rate limit.

## Project layout

```
main.py           FastAPI app and endpoints
clustering.py     embedding, HDBSCAN, impact score
database.py       SQLite access
llm.py            Gemini summaries with model fallback
generate_data.py  synthetic tickets with correlated topics, tiers and regions
static/index.html dashboard (plain HTML + Tailwind CDN)
tests/            pytest suite
```

Design decisions and known limitations are written up in
[REASONING.md](REASONING.md).

## Tests

```bash
pip install pytest httpx
pytest
```

The tests swap the sentence-transformers model for a small fake embedder, so
they run in about a second without downloading PyTorch or the model.

# Emerging Issue Detector

[![Tests](https://github.com/PixelCode01/emerging-issue-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/PixelCode01/emerging-issue-detector/actions/workflows/tests.yml)

Groups incoming support tickets by meaning so a PM can see which problems are
growing, instead of reading tickets one by one. Tickets are embedded with
`sentence-transformers`, clustered with HDBSCAN, ranked by how many (and which)
customers they affect, and each cluster gets a one-line summary from Gemini, or from its keywords
when there's no API key.

**Live demo:** https://pixelcode01.github.io/emerging-issue-detector/ runs in your browser with no server. It starts with 500 test tickets clustered by the real model; you can clear it, run it with test data again, re-run the clustering, filter, name clusters and add your own tickets, which the same model embeds in the browser and places in the closest cluster.

![Loading the test data, running the clustering and reading the insights](assets/demo.gif)

![Dashboard with three clusters](assets/dashboard.png)

## Running it

Python 3.11+.

```bash
make install
export GEMINI_API_KEY=...   # optional, only used for the cluster summaries
make run
```

Open http://localhost:8000, click **Run with Test Data** to load 500 synthetic tickets,
then **Re-Run Clustering Engine**. Click a cluster card to list all of its tickets; **Download CSV** saves them to a file. API docs are at http://localhost:8000/docs.

The embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded on the first
analysis run.

**Clear Data** and **Run with Test Data** (`POST /clear`, `POST /seed`) replace
everything in the database, so they only answer requests from this machine or
a private network. If you put the server on the internet, set `ADMIN_TOKEN`;
the dashboard asks for it once, and API clients send it as `X-Admin-Token`.

### With Docker

```bash
docker compose up --build
```

Then open http://localhost:8000 as above. The image uses CPU-only PyTorch and
has the embedding model built in, so nothing is downloaded at run time. Pass
`GEMINI_API_KEY` in your shell to get summaries. Tickets are kept in the
`tickets` volume.

## How it works

1. `POST /ingest` stores a ticket (text, SDK version, region, customer tier,
   source) in SQLite. `POST /ingest/batch` takes `{"tickets": [...]}` with up
   to 1000 tickets and stores them in one transaction.
2. `POST /analyze` embeds tickets that don't have a vector yet, stores the
   vectors as float32 BLOBs next to the ticket, and re-runs HDBSCAN over all of
   them. Chit-chat ("thx", "any update?") is set aside first, and clusters
   whose average embeddings are very close (cosine >= 0.45, set with
   `CLUSTER_MERGE_SIMILARITY`) are merged, since one incident is often
   described several ways. Tickets that don't belong anywhere get label `-1`
   and are left out of the insights. On the 500 seed tickets this finds
   exactly the three planted issues. Cluster ids carry over between runs: each new cluster keeps the
   id of the earlier cluster it shares most tickets with.
3. `GET /insights` returns one entry per cluster with its size, most common SDK
   version and region, the two tickets closest to the cluster's centre, a
   summary, and an impact score (Enterprise ticket = 10, Pro = 3, Free = 1). Clusters are sorted by impact.
   It also lists the words and phrases that set the cluster apart from the
   others (TF-IDF over each cluster's tickets, with phrases only from words
   that are next to each other). Without a Gemini key, or if Gemini fails,
   the summary is built from these ("Tickets about webhook timeouts, ...").
4. Each cluster also gets a trend: how many of its tickets arrived in the last
   24 hours compared with the 24 hours before. That's labelled `new` (no older tickets at all), `rising`
   (at least 3 tickets and double the previous day), `steady`, `falling` or
   `quiet`. `GET /insights?sort=growth` puts rising and new issues first, and
   `window_hours` changes the window. This is what separates an issue that's
   spiking right now from one that's simply been around a long time.
   `region`, `user_tier` and `sdk_version` narrow the counts to matching
   tickets (the dashboard has a select for each), e.g. to see what
   Enterprise customers in eu-west are hitting.
   `daily` holds the ticket count for each of the last 14 days, which the
   dashboard draws as a small bar chart on every cluster card.

Tickets can carry a `timestamp` when you import older data; otherwise the time
of ingest is used.

The dashboard's **Import CSV** button loads a ticket export straight from a
file. It needs `text`, `sdk_version` and `region` columns; `user_tier`,
`source` and `timestamp` are optional. Rows missing a required value are
skipped and reported, and the rest are sent through `/ingest/batch`.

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
  ],
  "keywords": ["webhook timeouts", "downstream pipelines", "events dropping"],
  "trend": { "recent": 42, "previous": 0, "growth": null, "label": "new" },
  "daily": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 42],
  "name": "EU webhook timeouts",
  "status": "reopened",
  "resolved_at": "2026-12-14T09:30:00+00:00",
  "new_since_resolved": 6
}
```

Clusters can be named and marked resolved from the dashboard, or with
`PATCH /clusters/{id}` (`{"name": "..."}`, `{"resolved": true}`). Names stay
with the cluster when it's re-clustered, since cluster ids are kept stable.
Resolved clusters move to the end of the list. If tickets dated after the
resolution join the cluster, it shows as reopened with the number of new
tickets, which is how a regression of a fixed issue shows up.

Other endpoints: `GET /tickets` (latest 100; `?cluster_id=` for one cluster, `?limit=` up to 1000), `GET /health` (counts and noise
ratio), `POST /seed`, `POST /clear`.

If `GEMINI_API_KEY` isn't set, or every Gemini model fails, the summary falls
back to a line built from the cluster's keywords. Successful summaries are
cached in memory so re-opening the dashboard doesn't use up the free-tier rate limit.

## Project layout

```
main.py           FastAPI app and endpoints
clustering.py     embedding, HDBSCAN, impact score
trends.py         new / rising / falling labels per cluster
database.py       SQLite access
llm.py            Gemini summaries with model fallback
keywords.py       cluster keywords (TF-IDF) and the fallback summary
generate_data.py  synthetic tickets with correlated topics, tiers and regions
static/index.html dashboard (plain HTML + Tailwind CDN)
eval/             hand-labelled tickets and the clustering evaluation
demo/             builds the in-browser GitHub Pages demo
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

## How well the clustering works

The generated data has only a few distinct sentences per topic, so it's easy
to cluster. `eval/tickets.csv` is harder: 94 hand-written tickets about six
issues (webhook timeouts, SSO, slow dashboard, billing, mobile SDK crashes,
API keys), each phrased many ways with typos and different wording, plus
chit-chat and unrelated one-off questions. `python eval/evaluate.py` runs
them through the same steps as `/analyze` with the real model:

| issue | tickets | recall | precision |
| --- | --- | --- | --- |
| webhooks | 15 | 100% | 100% |
| sso | 15 | 100% | 100% |
| dashboard | 12 | 100% | 100% |
| billing | 12 | 92% | 100% |
| mobile | 12 | 100% | 100% |
| apikeys | 10 | 100% | 100% |

None of the 18 noise tickets ended up in a cluster, and one issue ticket was
marked noise ("Why did our bill go up when we didn't add any seats?").
Adjusted Rand index 0.97, adjusted mutual information 0.98. A set this small
and this clean is an easy case; real tickets mix several problems in one
message, which this doesn't test.

## License

MIT, see [LICENSE](LICENSE).

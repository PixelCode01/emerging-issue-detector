# Design notes

The main constraint: it should run with one command and no external services.

## System Architecture

```mermaid
flowchart TD
    A[Raw Support Tickets] --> B(Ingestion API)
    B --> C{SQLite Database}
    C --> D[Sentence-Transformers\nall-MiniLM-L6-v2]
    D -->|Vector Embeddings| E[HDBSCAN Clustering]
    E --> F{Impact Scoring Logic}
    F --> H[Gemini summary, with model fallback]
    H -->|PM Insights + Metadata| G((/insights API & UI))
```

## Ticket format
I assumed tickets come with some metadata, because a cluster on its own doesn't tell a PM much; they want to know whether it's tied to one region, SDK version or customer tier.

The system expects records shaped like this:
```json
{
  "ticket_id": "TCK-1042",
  "text": "Critical: Events dropping in eu-west blocking downstream pipelines due to webhook timeouts!",
  "timestamp": "2026-05-22T14:32:00Z",
  "sdk_version": "v0.14",
  "region": "eu-west",
  "user_tier": "enterprise",
  "source": "slack"
}
```

## Decisions

* **Plain HTML UI:** The dashboard is one static HTML file with Tailwind from a CDN, served by FastAPI. No separate frontend build, so the whole thing starts with one command.
* **Caching summaries:** Gemini's free tier rate-limits quickly, and the dashboard asks for every cluster's summary on each refresh. Successful summaries are cached in memory, keyed by the cluster's sample tickets. Failures aren't cached, so a rate-limit error doesn't stick.
* **Small datasets:** With a handful of manually entered tickets HDBSCAN marks everything as noise. `min_cluster_size` scales down with the dataset size, and `min_samples=1` plus a cluster-selection epsilon let small groups form.
* **Re-clustering everything on each run:** Embeddings are stored once, but HDBSCAN runs over all tickets each time `/analyze` is called. Clustering only the new tickets gave each batch its own cluster numbering starting at 0, which collided with the ids already in the database. At this size a full re-cluster takes well under a second.
* **HDBSCAN over K-Means:** K-Means needs the number of clusters up front, and there's no way to know how many issues are trending. HDBSCAN is density-based: it finds the number of clusters itself and labels outliers as noise, so tickets like "thx" or "ping" don't get forced into a cluster.
* **SQLite BLOBs over Pinecone / `sqlite-vec`:** For this size (well under 100k tickets) loading every embedding from SQLite into memory is fast enough. A hosted vector DB would add a network dependency, and `sqlite-vec` needs a compiled extension. Storing `ndarray.tobytes()` in a BLOB column works anywhere Python does.
* **Cluster ids kept between runs:** HDBSCAN numbers clusters from 0 on every run. After each run, every new cluster takes the id of the previous cluster it shares the most tickets with, and genuinely new issues get fresh ids, so an issue keeps its id as tickets arrive.
* **Trend by comparing two windows:** Impact alone ranks the biggest issues, which are often old ones. Each cluster also counts its tickets in the last 24 hours against the 24 hours before; double the previous day (with at least 3 tickets) is "rising", nothing before is "new". It's simple to explain to a PM and needs no model. A real deployment would want a seasonality-aware baseline (weekdays vs weekends), but a day-over-day ratio already catches a spike like the seeded webhook-timeout incident.
* **No LangChain / LlamaIndex:** The LLM part is one prompt per cluster, so a direct call to the Gemini SDK is simpler than a framework. Embeddings come from a small local model.

## Known limitations

* **Chit-chat:** With the real model, short messages like "thx", "ping" and "any update?" formed their own clusters (10 of 15 on the seed data). Tickets made only of greeting, thanks and bump words are now marked as noise before clustering, which leaves 5 clusters; merging near-duplicate clusters (below) brings that to the 3 planted issues. The word list is hand-made, so new kinds of filler can still slip through.
* **New issues start as noise:** HDBSCAN needs a minimum cluster size (5 on normal amounts of data; it scales down for small datasets), so a brand new bug stays in noise until about 5 similar tickets have arrived.
* **Trend windows assume steady traffic:** A quiet weekend followed by a normal Monday looks like every cluster is rising. Trends are computed from ticket timestamps at request time rather than stored per cluster.
* **Merge threshold is tuned on synthetic data:** Merging clusters at 0.45 centroid similarity joins the three phrasings of the seeded webhook incident and leaves unrelated issues (0.24 or below) apart. Real tickets may need a different value, which is why it's an environment variable.
* **Typos and odd phrasing:** The small `all-MiniLM-L6-v2` model can place "black screen" and "vlack screen" far enough apart that one issue splits into two clusters, or the misspelled tickets end up in noise.

## With more time

1. **PostgreSQL with `pgvector`** instead of SQLite, rather than a separate vector database. Vectors and metadata in one database means one query can ask things like "tickets similar to this one, from enterprise customers on SDK v0.14".
2. **Incremental clustering:** Re-running HDBSCAN over every ticket on each `/analyze` stops being cheap as volume grows. I'd run a nightly batch job to establish clusters and use nearest-neighbour lookup to assign incoming tickets to them during the day.
3. **Background jobs:** Move embedding and clustering into a worker queue (Celery + Redis or similar) so `/analyze` doesn't block a request.

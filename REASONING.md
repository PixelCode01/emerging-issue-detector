# REASONING.md: Emerging Issue Detector

Here is the architecture and reasoning for this build. 

The main constraint I designed around: keep it simple enough to run with one command and no external services.

## System Architecture

```mermaid
flowchart TD
    A[Raw Support Tickets] --> B(Ingestion API)
    B --> C{SQLite Database}
    C --> D[Sentence-Transformers\nall-MiniLM-L6-v2]
    D -->|Vector Embeddings| E[HDBSCAN Clustering]
    E --> F{Impact Scoring Logic}
    F --> H[Gemini Cascading LLM]
    H -->|PM Insights + Metadata| G((/insights API & UI))
```

## The Assumed Data Schema
To make this actually useful for a PM at a dev-tools startup, I assumed the ingestion payload includes root-cause metadata. Grouping vectors isn't enough; PMs need to know if a cluster is tied to a specific region or user tier. 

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

## Core Decisions & Rejected Alternatives

* **Plain HTML UI:** The dashboard is one static HTML file with Tailwind from a CDN, served by FastAPI. No separate frontend build, so the whole thing starts with one command.
* **Caching summaries:** Gemini's free tier rate-limits quickly, and the dashboard asks for every cluster's summary on each refresh. Successful summaries are cached in memory, keyed by the cluster's sample tickets. Failures aren't cached, so a rate-limit error doesn't stick.
* **Small datasets:** With a handful of manually entered tickets HDBSCAN marks everything as noise. `min_cluster_size` scales down with the dataset size, and `min_samples=1` plus a cluster-selection epsilon let small groups form.
* **Re-clustering everything on each run:** Embeddings are stored once, but HDBSCAN runs over all tickets each time `/analyze` is called. Clustering only the new tickets gave each batch its own cluster numbering starting at 0, which collided with the ids already in the database. At this size a full re-cluster takes well under a second.
* **HDBSCAN over K-Means:** K-Means needs the number of clusters up front, and there's no way to know how many issues are trending. HDBSCAN is density-based: it finds the number of clusters itself and labels outliers as noise, so tickets like "thx" or "ping" don't get forced into a cluster.
* **SQLite BLOBs over Pinecone / `sqlite-vec`:** For this size (well under 100k tickets) loading every embedding from SQLite into memory is fast enough. A hosted vector DB would add a network dependency, and `sqlite-vec` needs a compiled extension. Storing `ndarray.tobytes()` in a BLOB column works anywhere Python does.
* **Trend by comparing two windows:** Impact alone ranks the biggest issues, which are often old ones. Each cluster also counts its tickets in the last 24 hours against the 24 hours before; double the previous day (with at least 3 tickets) is "rising", nothing before is "new". It's simple to explain to a PM and needs no model. A real deployment would want a seasonality-aware baseline (weekdays vs weekends), but a day-over-day ratio already catches a spike like the seeded webhook-timeout incident.
* **No LangChain / LlamaIndex:** The LLM part is one prompt per cluster, so a direct call to the Gemini SDK is simpler than a framework. Embeddings come from a small local model.

## Known Limitations

* **Chit-chat:** With the real model, short messages like "thx", "ping" and "any update?" formed their own clusters (10 of 15 on the seed data). Tickets made only of greeting, thanks and bump words are now marked as noise before clustering, which leaves the 5 real issues. The word list is hand-made, so new kinds of filler can still slip through.
* **The Cold-Start Problem:** Because HDBSCAN requires a minimum cluster size (I set it to scale down for tests, but standard is `min_cluster_size=5`), a brand new critical bug will be classified as "noise" until at least 4 other similar tickets arrive to form a dense semantic neighborhood.
* **Trend windows assume steady traffic:** A quiet weekend followed by a normal Monday looks like every cluster is rising. Cluster ids can also change between `/analyze` runs, so trends are computed from ticket timestamps at request time rather than stored per cluster.
* **Merge threshold is tuned on synthetic data:** Merging clusters at 0.45 centroid similarity joins the three phrasings of the seeded webhook incident and leaves unrelated issues (0.24 or below) apart. Real tickets may need a different value, which is why it's an environment variable.
* **Semantic Fragmentation:** Very distinct phrasing of the exact same conceptual issue (e.g. "black screen" vs "vlack screen") might not cluster tightly enough under the small local `all-MiniLM-L6-v2` model, potentially splitting one large product issue into two smaller clusters or throwing the typo to noise.

## What I'd do differently with more time

If I were pushing this to production, the architecture would evolve incrementally:

1. **Migrate to PostgreSQL + `pgvector`:** Instead of fracturing the architecture by sending vectors to a NoSQL DB like Qdrant or Pinecone, I would upgrade SQLite to Postgres. Keeping high-dimensional vectors and relational metadata (SDK versions, user tiers) in the same transactional database allows for incredibly powerful, complex correlation queries.
2. **Online vs. Offline Clustering:** Re-running HDBSCAN over every ticket on each `/analyze` stops being cheap as volume grows, and cluster ids can shift between runs. I'd run a nightly batch job to establish stable clusters and use nearest-neighbour lookup to assign incoming tickets to them during the day.
3. **Background jobs & Docker:** Move embedding and clustering into a worker queue (Celery + Redis or similar) so `/analyze` doesn't block a request, and add a Dockerfile.

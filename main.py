import hmac
import ipaddress
import os
import time
import logging
import uuid
import sqlite3
from typing import List, Literal, Optional
from collections import Counter
from datetime import datetime, timedelta, timezone
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from trends import cluster_trend, daily_counts, parse_timestamp
from database import to_vector, get_cluster_states, get_connection, init_db, set_cluster_state, insert_ticket, insert_tickets, get_all_tickets, clear_all_tickets
from clustering import EmbedderUnavailable, process_tickets, calculate_impact_score, representative_texts
from llm import generate_pm_insight
from keywords import cluster_keywords, describe
from concurrent.futures import ThreadPoolExecutor
from generate_data import main as generate_test_data_script

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# The app used to rely on generate_data.py having been run once to create the
# table, so on a fresh clone /ingest and the UI's Seed button both failed.
init_db()

SUMMARY_WORKERS = 4

app = FastAPI(title="Emerging Issue Detector")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def serve_frontend():
    return FileResponse('static/index.html')

# 1. Middleware for processing time logging
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    process_time_ms = round(process_time * 1000, 2)
    logger.info(f"Method: {request.method} Path: {request.url.path} - process_time_ms: {process_time_ms}")
    response.headers["X-Process-Time"] = str(process_time_ms)
    return response

# 2. Strict Pydantic Models
class TicketIngestRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="The content of the support ticket")
    sdk_version: str = Field(..., min_length=1, max_length=50, description="The SDK version string")
    region: str = Field(..., min_length=1, max_length=50, description="Region where the ticket originated")
    user_tier: Literal["Free", "Pro", "Enterprise"] = Field("Free", description="Used for the impact score")
    source: str = Field("api", max_length=50, description="Where the ticket came from (email, slack, ...)")
    timestamp: Optional[datetime] = Field(None, description="When the ticket was created; defaults to now. Use it when importing older tickets.")

    @field_validator("timestamp")
    @classmethod
    def not_in_future(cls, value):
        if value is None:
            return value
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        if value > datetime.now(timezone.utc) + timedelta(hours=1):
            raise ValueError("timestamp is in the future")
        # Stored as text and sorted as text, so every row has to use the same
        # offset: 10:00+05:30 would otherwise sort after 05:00+00:00.
        return value.astimezone(timezone.utc)

    @field_validator("text", "sdk_version", "region", "source")
    @classmethod
    def strip_and_require(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

class BatchIngestRequest(BaseModel):
    tickets: List[TicketIngestRequest] = Field(..., min_length=1, max_length=1000)

class BatchIngestResponse(BaseModel):
    ticket_ids: List[str]
    count: int

class TicketIngestResponse(BaseModel):
    ticket_id: str
    status: str

class HealthResponse(BaseModel):
    db_status: str
    total_tickets: int
    cluster_count: int
    noise_ratio: float

class AnalyzeResponse(BaseModel):
    processed_count: int
    clusters_found: int

class ClusterMetadata(BaseModel):
    top_sdk_version: str
    top_region: str

class ClusterTrend(BaseModel):
    recent: int
    previous: int
    growth: Optional[float]
    label: Literal["new", "rising", "steady", "falling", "quiet"]

class ClusterInsight(BaseModel):
    cluster_id: int
    size: int
    impact_score: int
    metadata: ClusterMetadata
    summary: str
    samples: List[str]
    keywords: List[str] = []
    trend: ClusterTrend
    daily: List[int] = Field([], description="Tickets per day over the last 14 days, oldest first")
    name: Optional[str] = None
    status: Literal["open", "resolved", "reopened"] = "open"
    resolved_at: Optional[str] = None
    new_since_resolved: int = 0

class ClusterUpdate(BaseModel):
    """Fields left out are unchanged; name null or "" clears the name."""
    name: Optional[str] = Field(None, max_length=120)
    resolved: Optional[bool] = None

class InsightsResponse(BaseModel):
    clusters: List[ClusterInsight]

class RawTicket(BaseModel):
    id: str
    text: str
    timestamp: str
    sdk_version: str
    region: str
    user_tier: str
    source: str
    cluster_id: Optional[int] = None

class TicketsResponse(BaseModel):
    tickets: List[RawTicket]

# 3. Thin Endpoints

@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Returns API and Database health metrics.
    
    Sample Response:
    {
      "db_status": "ok",
      "total_tickets": 500,
      "cluster_count": 4,
      "noise_ratio": 0.45
    }
    """
    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("SELECT COUNT(*) FROM tickets")
            total_tickets = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(DISTINCT cluster_id) FROM tickets WHERE cluster_id IS NOT NULL AND cluster_id != -1")
            cluster_count = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM tickets WHERE cluster_id = -1")
            noise_tickets = cursor.fetchone()[0]
            
            # Compute ratio of noise tickets to total tickets that have been clustered (including noise)
            cursor.execute("SELECT COUNT(*) FROM tickets WHERE cluster_id IS NOT NULL")
            total_clustered = cursor.fetchone()[0]
            
            noise_ratio = round(noise_tickets / total_clustered, 2) if total_clustered > 0 else 0.0

            return HealthResponse(
                db_status="ok",
                total_tickets=total_tickets,
                cluster_count=cluster_count,
                noise_ratio=noise_ratio
            )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(status_code=500, content={"error": "Database error", "detail": str(e)})

@app.post("/ingest", response_model=TicketIngestResponse)
def ingest_ticket(ticket: TicketIngestRequest):
    """
    Stores a single ticket. It gets embedded and clustered on the next /analyze.
    
    Sample Response:
    {
      "ticket_id": "8b51d6ed-99cc-4e89-9a74-d4b8e211fd67",
      "status": "success"
    }
    """
    try:
        ticket_id = str(uuid.uuid4())
        # The embedding is computed later by /analyze, so ingesting stays fast
        # and doesn't need the model loaded.
        insert_ticket(
            ticket_id=ticket_id,
            text=ticket.text,
            timestamp=(ticket.timestamp or datetime.now(timezone.utc)).isoformat(),
            sdk_version=ticket.sdk_version,
            region=ticket.region,
            user_tier=ticket.user_tier,
            source=ticket.source,
        )
        return TicketIngestResponse(ticket_id=ticket_id, status="success")
    except Exception as e:
        logger.error(f"Failed to ingest ticket: {e}")
        return JSONResponse(status_code=500, content={"error": "Ingestion failed"})

@app.post("/ingest/batch", response_model=BatchIngestResponse)
def ingest_batch(batch: BatchIngestRequest):
    """
    Stores up to 1000 tickets in one request, all or nothing.

    Sample Response:
    {
      "ticket_ids": ["8b51d6ed-...", "..."],
      "count": 2
    }
    """
    now = datetime.now(timezone.utc).isoformat()
    rows = [
        (str(uuid.uuid4()), t.text, t.timestamp.isoformat() if t.timestamp else now,
         t.sdk_version, t.region, t.user_tier, t.source)
        for t in batch.tickets
    ]
    try:
        insert_tickets(rows)
    except Exception as e:
        logger.error(f"Failed to ingest batch: {e}")
        return JSONResponse(status_code=500, content={"error": "Ingestion failed"})
    return BatchIngestResponse(ticket_ids=[r[0] for r in rows], count=len(rows))

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze():
    """
    Embeds any new tickets and re-clusters all of them with HDBSCAN.
    
    Sample Response:
    {
      "processed_count": 215,
      "clusters_found": 3
    }
    """
    try:
        cluster_updates = process_tickets()
        if not cluster_updates:
            return AnalyzeResponse(processed_count=0, clusters_found=0)
            
        # Extract unique valid clusters (excluding noise -1)
        unique_clusters = set(c_id for c_id, t_id in cluster_updates if c_id != -1)
        
        return AnalyzeResponse(
            processed_count=len(cluster_updates),
            clusters_found=len(unique_clusters)
        )
    except EmbedderUnavailable as e:
        logger.error(str(e))
        return JSONResponse(status_code=503, content={"error": "Embedding model unavailable", "detail": str(e)})
    except Exception as e:
        logger.error(f"Failed to run analysis: {e}")
        return JSONResponse(status_code=500, content={"error": "Analysis failed"})

@app.get("/insights", response_model=InsightsResponse)
def get_insights(
    window_hours: int = Query(24, ge=1, le=720, description="Size of the trend window"),
    sort: Literal["impact", "growth"] = Query("impact", description="Rank by impact score or by recent growth"),
    region: Optional[str] = Query(None, max_length=50, description="Only count tickets from this region"),
    user_tier: Optional[str] = Query(None, max_length=50, description="Only count tickets from this customer tier"),
    sdk_version: Optional[str] = Query(None, max_length=50, description="Only count tickets on this SDK version"),
):
    """
    Returns ranked clusters grouped with metadata, ordered by impact score.
    
    Sample Response:
    {
      "clusters": [
        {
          "cluster_id": 0,
          "size": 42,
          "impact_score": 140,
          "metadata": {
            "top_sdk_version": "v0.14",
            "top_region": "eu-west"
          },
          "samples": [
            "Critical: Events dropping in eu-west blocking downstream pipelines due to webhook timeouts!",
            "Getting webhook timeouts constantly."
          ]
        }
      ]
    }
    """
    try:
        with get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            # Tickets in real clusters (not noise). A filter keeps the clusters
            # as they are but counts only the matching tickets, so a cluster
            # with none of them drops out.
            where, params = ["cluster_id IS NOT NULL", "cluster_id != -1"], []
            for column, value in (("region", region), ("user_tier", user_tier), ("sdk_version", sdk_version)):
                if value:
                    where.append(f"{column} = ?")
                    params.append(value)
            cursor.execute(f"SELECT * FROM tickets WHERE {' AND '.join(where)}", params)
            rows = cursor.fetchall()
            
            # Group by cluster ID
            clusters_map = {}
            for row in rows:
                c_id = row['cluster_id']
                if c_id not in clusters_map:
                    clusters_map[c_id] = []
                ticket = dict(row)
                ticket['embedding'] = to_vector(ticket['embedding'])
                clusters_map[c_id].append(ticket)
                
        states = get_cluster_states()
        # Each new summary is a Gemini call of a second or more, so ask for a
        # few clusters at once instead of one after another.
        sample_sets = {
            c_id: tuple(representative_texts(tickets))
            for c_id, tickets in clusters_map.items()
        }
        keywords = cluster_keywords({c_id: [t['text'] for t in tickets] for c_id, tickets in clusters_map.items()})
        with ThreadPoolExecutor(max_workers=SUMMARY_WORKERS) as pool:
            summaries = dict(zip(sample_sets, pool.map(
                lambda c_id: generate_pm_insight(sample_sets[c_id], describe(keywords.get(c_id, []))),
                sample_sets)))

        insights = []
        for c_id, tickets in clusters_map.items():
            impact = calculate_impact_score(tickets)
            
            # Simple summarization/grouping logic
            sdks = Counter([t['sdk_version'] for t in tickets])
            regions = Counter([t['region'] for t in tickets])
            
            samples = sample_sets[c_id]
            insight_summary = summaries[c_id]
            
            insights.append(ClusterInsight(
                cluster_id=c_id,
                size=len(tickets),
                impact_score=impact,
                metadata=ClusterMetadata(
                    top_sdk_version=sdks.most_common(1)[0][0] if sdks else "unknown",
                    top_region=regions.most_common(1)[0][0] if regions else "unknown",
                ),
                summary=insight_summary,
                samples=list(samples),
                keywords=keywords.get(c_id, []),
                trend=ClusterTrend(**cluster_trend([t['timestamp'] for t in tickets], window_hours=window_hours)),
                daily=daily_counts([t['timestamp'] for t in tickets]),
                **resolution(states.get(c_id), tickets),
            ))
            
        if sort == "growth":
            # Rising and new issues first, then by how many arrived recently.
            order = {"rising": 0, "new": 1, "steady": 2, "falling": 3, "quiet": 4}
            insights.sort(key=lambda x: (order[x.trend.label], -x.trend.recent, -x.impact_score))
        else:
            insights.sort(key=lambda x: x.impact_score, reverse=True)
        # Resolved issues drop to the end until new tickets come in.
        insights.sort(key=lambda x: x.status == "resolved")
        return InsightsResponse(clusters=insights)
        
    except Exception as e:
        logger.error(f"Failed to fetch insights: {e}")
        return JSONResponse(status_code=500, content={"error": "Insights failed"})

def resolution(state, tickets):
    """Name and resolved status for a cluster card. A resolved cluster that
    gets tickets dated after it was resolved is reopened."""
    state = state or {}
    fields = {"name": state.get("name"), "resolved_at": state.get("resolved_at")}
    resolved_at = parse_timestamp(fields["resolved_at"]) if fields["resolved_at"] else None
    if resolved_at is None:
        return fields
    newer = sum(1 for t in tickets if (parse_timestamp(t["timestamp"]) or resolved_at) > resolved_at)
    return {**fields, "status": "reopened" if newer else "resolved", "new_since_resolved": newer}


@app.patch("/clusters/{cluster_id}")
def update_cluster(cluster_id: int, update: ClusterUpdate):
    """Name a cluster, or mark it resolved (resolved: true) or open again (false)."""
    with get_connection() as conn:
        exists = conn.execute("SELECT 1 FROM tickets WHERE cluster_id = ? LIMIT 1", (cluster_id,)).fetchone()
    if cluster_id == -1 or not exists:
        raise HTTPException(status_code=404, detail="No such cluster")
    fields = {}
    if "name" in update.model_fields_set:
        fields["name"] = (update.name or "").strip() or None
    if update.resolved is not None:
        fields["resolved_at"] = datetime.now(timezone.utc).isoformat() if update.resolved else None
    return {"cluster_id": cluster_id, **set_cluster_state(cluster_id, **fields)}


def require_admin(request: Request, token: Optional[str]):
    """/clear and /seed wipe or replace the data, so they aren't open to everyone.

    With ADMIN_TOKEN set, the request needs a matching X-Admin-Token header.
    Without it, only requests from this machine or a private network (the
    Docker bridge, a LAN) are allowed, so a server exposed to the internet
    can't be wiped by a stranger.
    """
    expected = os.environ.get("ADMIN_TOKEN")
    if expected:
        if not token or not hmac.compare_digest(token, expected):
            raise HTTPException(status_code=401, detail="Admin token required")
        return
    host = request.client.host if request.client else ""
    try:
        addr = ipaddress.ip_address(host)
        local = addr.is_loopback or addr.is_private
    except ValueError:
        local = host in ("localhost", "testclient")
    if not local:
        raise HTTPException(status_code=403, detail="Set ADMIN_TOKEN to use this from another network")


@app.post("/clear")
def clear_database_endpoint(request: Request, x_admin_token: Optional[str] = Header(None)):
    """Clears all tickets from the database."""
    require_admin(request, x_admin_token)
    try:
        clear_all_tickets()
        return JSONResponse(status_code=200, content={"status": "success", "message": "All tickets cleared"})
    except Exception as e:
        logger.error(f"Failed to clear data: {e}")
        return JSONResponse(status_code=500, content={"error": "Clear failed"})

@app.post("/seed")
def seed_database(request: Request, x_admin_token: Optional[str] = Header(None)):
    """Generates synthetic test data."""
    require_admin(request, x_admin_token)
    try:
        generate_test_data_script()
        return JSONResponse(status_code=200, content={"status": "success", "message": "Test data generated"})
    except Exception as e:
        logger.error(f"Failed to seed data: {e}")
        return JSONResponse(status_code=500, content={"error": "Seed failed"})

@app.get("/tickets", response_model=TicketsResponse)
def get_tickets_endpoint(
    cluster_id: Optional[int] = Query(None, description="Only tickets in this cluster (-1 for noise)"),
    limit: int = Query(100, ge=1, le=1000),
):
    """Fetches recent tickets for viewing, optionally for one cluster."""
    try:
        tickets = get_all_tickets(limit=limit, cluster_id=cluster_id)
        return TicketsResponse(tickets=tickets)
    except Exception as e:
        logger.error(f"Failed to fetch tickets: {e}")
        return JSONResponse(status_code=500, content={"error": "Fetch failed"})


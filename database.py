import logging
import os
import sqlite3

import numpy as np

logger = logging.getLogger(__name__)

DB_PATH = os.environ.get("TICKETS_DB", "tickets.db")

# Tradeoff: Using standard sqlite3 without ORMs or connection pooling 
# keeps things simple, direct, and performant enough for a weekend project scope.
def get_connection():
    return sqlite3.connect(DB_PATH)


def to_vector(blob):
    # embeddings are always stored as float32 (see clustering.embed)
    return np.frombuffer(blob, dtype=np.float32) if blob is not None else None

def init_db():
    """Initialize the database schema if it doesn't exist."""
    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS tickets (
                    id TEXT PRIMARY KEY,
                    text TEXT,
                    timestamp DATETIME,
                    sdk_version TEXT,
                    region TEXT,
                    user_tier TEXT,
                    source TEXT,
                    embedding BLOB,
                    cluster_id INTEGER
                )
            ''')
            # Names and resolved times that people set on clusters. Cluster ids
            # stay the same across re-clustering (see clustering.stabilize_labels).
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS cluster_state (
                    cluster_id INTEGER PRIMARY KEY,
                    name TEXT,
                    resolved_at TEXT
                )
            ''')
            conn.commit()
        logger.info("Database initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")

def insert_ticket(ticket_id, text, timestamp, sdk_version, region, user_tier, source, embedding=None):
    """Insert a ticket. Embeddings are stored as raw float32 bytes in a BLOB column.

    Errors propagate: this used to log and carry on, so /ingest answered
    "success" for tickets that were never saved.
    """
    embedding_bytes = np.asarray(embedding, dtype=np.float32).tobytes() if embedding is not None else None
    with get_connection() as conn:
        conn.execute('''
            INSERT INTO tickets (id, text, timestamp, sdk_version, region, user_tier, source, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (ticket_id, text, timestamp, sdk_version, region, user_tier, source, embedding_bytes))

def insert_tickets(rows):
    """Insert many tickets in one transaction. rows: (id, text, timestamp, sdk_version, region, user_tier, source)."""
    with get_connection() as conn:
        conn.executemany('''
            INSERT INTO tickets (id, text, timestamp, sdk_version, region, user_tier, source, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, NULL)
        ''', rows)


def get_all_tickets_for_clustering():
    """All tickets with their embeddings decoded (None if not embedded yet)."""
    with get_connection() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute('SELECT id, text, embedding, cluster_id FROM tickets ORDER BY timestamp').fetchall()
    return [{"id": r["id"], "text": r["text"], "embedding": to_vector(r["embedding"]), "cluster_id": r["cluster_id"]}
            for r in rows]


def save_embeddings(updates):
    """updates: list of (vector, ticket_id)"""
    with get_connection() as conn:
        conn.executemany(
            'UPDATE tickets SET embedding = ? WHERE id = ?',
            [(np.asarray(v, dtype=np.float32).tobytes(), tid) for v, tid in updates],
        )


def get_all_tickets(limit=100, cluster_id=None):
    """Fetch recent tickets, optionally only those in one cluster."""
    where, params = ('WHERE cluster_id = ?', (cluster_id,)) if cluster_id is not None else ('', ())
    try:
        with get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('SELECT id, text, timestamp, sdk_version, region, user_tier, source, cluster_id FROM tickets '
                           f'{where} ORDER BY timestamp DESC LIMIT ?', (*params, limit))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
    except Exception as e:
        logger.error(f"Failed to fetch tickets: {e}")
        return []

def update_cluster_labels(cluster_updates):
    """cluster_updates: list of (cluster_id, ticket_id)"""
    with get_connection() as conn:
        conn.executemany('UPDATE tickets SET cluster_id = ? WHERE id = ?', cluster_updates)


def clear_all_tickets():
    with get_connection() as conn:
        conn.execute('DELETE FROM tickets')
        conn.execute('DELETE FROM cluster_state')


def get_cluster_states():
    """cluster_id -> {"name", "resolved_at"}"""
    with get_connection() as conn:
        rows = conn.execute('SELECT cluster_id, name, resolved_at FROM cluster_state').fetchall()
    return {r[0]: {"name": r[1], "resolved_at": r[2]} for r in rows}


def set_cluster_state(cluster_id, **fields):
    """Update name and/or resolved_at for one cluster; None clears a field."""
    current = get_cluster_states().get(cluster_id, {"name": None, "resolved_at": None})
    current.update({k: v for k, v in fields.items() if k in ("name", "resolved_at")})
    with get_connection() as conn:
        conn.execute(
            'INSERT INTO cluster_state (cluster_id, name, resolved_at) VALUES (?, ?, ?) '
            'ON CONFLICT(cluster_id) DO UPDATE SET name = excluded.name, resolved_at = excluded.resolved_at',
            (cluster_id, current["name"], current["resolved_at"]))
    return current

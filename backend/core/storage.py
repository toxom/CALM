# backend/core/storage.py
import sqlite3
import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional

DB_PATH = Path(__file__).parent.parent.parent / "data" / "patterns.db"


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist, migrate if needed"""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS patterns (
                pattern_id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                mode TEXT NOT NULL,
                binary_vector TEXT NOT NULL,
                ternary_vector TEXT NOT NULL,
                embedding TEXT DEFAULT NULL,
                metadata TEXT DEFAULT '{}',
                timestamp REAL NOT NULL
            )
        """)
        # migrate existing db if embedding column missing
        columns = [row[1] for row in conn.execute("PRAGMA table_info(patterns)").fetchall()]
        if "embedding" not in columns:
            conn.execute("ALTER TABLE patterns ADD COLUMN embedding TEXT DEFAULT NULL")
        conn.commit()


def save_pattern(
    pattern_id: str,
    text: str,
    mode: str,
    binary_vector: list,
    ternary_vector: list,
    metadata: dict,
    timestamp: float,
    embedding: list = None
):
    """Insert or replace a pattern in the db"""
    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO patterns
                (pattern_id, text, mode, binary_vector, ternary_vector, embedding, metadata, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            pattern_id,
            text,
            mode,
            json.dumps(binary_vector),
            json.dumps(ternary_vector),
            json.dumps(embedding) if embedding is not None else None,
            json.dumps(metadata),
            timestamp
        ))
        conn.commit()


def load_all_patterns() -> Dict[str, Dict]:
    """Load all patterns from db into the _pattern_storage format"""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM patterns ORDER BY timestamp ASC").fetchall()

    result = {}
    for row in rows:
        result[row["pattern_id"]] = {
            "text": row["text"],
            "mode": row["mode"],
            "vectors": {
                "binary": json.loads(row["binary_vector"]),
                "ternary": json.loads(row["ternary_vector"]),
            },
            "embedding": json.loads(row["embedding"]) if row["embedding"] else None,
            "metadata": json.loads(row["metadata"]),
            "timestamp": row["timestamp"]
        }
    return result


def delete_pattern(pattern_id: str):
    """Delete a single pattern"""
    with get_connection() as conn:
        conn.execute("DELETE FROM patterns WHERE pattern_id = ?", (pattern_id,))
        conn.commit()


def clear_all_patterns():
    """Wipe all patterns from db"""
    with get_connection() as conn:
        conn.execute("DELETE FROM patterns")
        conn.commit()
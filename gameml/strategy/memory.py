"""Long-term memory backed by SQLite."""

import os
import sqlite3
import json
import time
import logging
from typing import List, Optional, Any, Tuple

logger = logging.getLogger(__name__)


class LongTermMemory:
    """Persistent memory for visited locations, items, and knowledge."""

    def __init__(self, db_path: str = "data/memory.db"):
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._create_tables()

    def _create_tables(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                location_x REAL,
                location_y REAL,
                category TEXT DEFAULT 'general',
                timestamp REAL NOT NULL,
                access_count INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_key ON memories(key);
            CREATE INDEX IF NOT EXISTS idx_category ON memories(category);

            CREATE TABLE IF NOT EXISTS spatial_map (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                x REAL NOT NULL,
                y REAL NOT NULL,
                label TEXT NOT NULL,
                metadata TEXT,
                timestamp REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_spatial ON spatial_map(x, y);
        """)
        self._conn.commit()

    def remember(self, key: str, value: Any, location: Optional[Tuple[float, float]] = None,
                 category: str = "general"):
        """Store a memory."""
        val_str = json.dumps(value) if not isinstance(value, str) else value
        lx = location[0] if location else None
        ly = location[1] if location else None

        self._conn.execute(
            "INSERT INTO memories (key, value, location_x, location_y, category, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (key, val_str, lx, ly, category, time.time())
        )
        self._conn.commit()

    def recall(self, query: str, k: int = 5, category: Optional[str] = None) -> List[dict]:
        """Recall memories matching a query (simple keyword search)."""
        if category:
            rows = self._conn.execute(
                "SELECT key, value, location_x, location_y, category, timestamp "
                "FROM memories WHERE (key LIKE ? OR value LIKE ?) AND category = ? "
                "ORDER BY timestamp DESC LIMIT ?",
                (f"%{query}%", f"%{query}%", category, k)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT key, value, location_x, location_y, category, timestamp "
                "FROM memories WHERE key LIKE ? OR value LIKE ? "
                "ORDER BY timestamp DESC LIMIT ?",
                (f"%{query}%", f"%{query}%", k)
            ).fetchall()

        return [
            {"key": r[0], "value": r[1], "location": (r[2], r[3]) if r[2] else None,
             "category": r[4], "timestamp": r[5]}
            for r in rows
        ]

    def remember_location(self, x: float, y: float, label: str, metadata: Optional[dict] = None):
        """Remember a spatial location with a label."""
        meta_str = json.dumps(metadata) if metadata else None
        self._conn.execute(
            "INSERT INTO spatial_map (x, y, label, metadata, timestamp) VALUES (?, ?, ?, ?, ?)",
            (x, y, label, meta_str, time.time())
        )
        self._conn.commit()

    def recall_nearby(self, x: float, y: float, radius: float = 100.0,
                      limit: int = 10) -> List[dict]:
        """Recall locations near a point."""
        rows = self._conn.execute(
            "SELECT x, y, label, metadata, timestamp FROM spatial_map "
            "WHERE ABS(x - ?) < ? AND ABS(y - ?) < ? "
            "ORDER BY ((x - ?) * (x - ?) + (y - ?) * (y - ?)) ASC LIMIT ?",
            (x, radius, y, radius, x, x, y, y, limit)
        ).fetchall()

        return [
            {"x": r[0], "y": r[1], "label": r[2],
             "metadata": json.loads(r[3]) if r[3] else None, "timestamp": r[4]}
            for r in rows
        ]

    def forget_old(self, days: int = 30):
        """Remove memories older than N days."""
        cutoff = time.time() - (days * 86400)
        self._conn.execute("DELETE FROM memories WHERE timestamp < ?", (cutoff,))
        self._conn.execute("DELETE FROM spatial_map WHERE timestamp < ?", (cutoff,))
        self._conn.commit()

    def close(self):
        self._conn.close()

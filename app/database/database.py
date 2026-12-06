from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def initialize(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS occupancy_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    total INTEGER NOT NULL,
                    free INTEGER NOT NULL,
                    occupied INTEGER NOT NULL,
                    unknown INTEGER NOT NULL,
                    occupancy_pct REAL NOT NULL,
                    source TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_samples_timestamp
                    ON occupancy_samples(timestamp);
                CREATE TABLE IF NOT EXISTS slot_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    slot_id TEXT NOT NULL,
                    old_state TEXT NOT NULL,
                    new_state TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS vacancy_announcements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    slot_id TEXT NOT NULL
                );
            """)

    def record_sample(self, counts: dict[str, int], source: str) -> None:
        total = counts.get("total", 0)
        occupied = counts.get("occupied", 0)
        occupancy_pct = (occupied / total * 100.0) if total else 0.0
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO occupancy_samples(timestamp,total,free,occupied,unknown,occupancy_pct,source) "
                "VALUES(?,?,?,?,?,?,?)",
                (time.time(), total, counts.get("free", 0), occupied,
                 counts.get("unknown", 0), occupancy_pct, source),
            )

    def record_transition(self, slot_id: str, old_state: str, new_state: str) -> None:
        with self._lock, self._connect() as conn:
            now = time.time()
            conn.execute(
                "INSERT INTO slot_events(timestamp,slot_id,old_state,new_state) VALUES(?,?,?,?)",
                (now, slot_id, old_state, new_state),
            )
            if old_state == "OCCUPIED" and new_state == "FREE":
                conn.execute(
                    "INSERT INTO vacancy_announcements(timestamp,slot_id) VALUES(?,?)",
                    (now, slot_id),
                )

    def history(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT timestamp,total,free,occupied,unknown,occupancy_pct,source "
                "FROM occupancy_samples ORDER BY timestamp DESC LIMIT ?", (max(1, min(limit, 1000)),)
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def event_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            vacancies = conn.execute("SELECT COUNT(*) AS count FROM vacancy_announcements").fetchone()["count"]
            transitions = conn.execute("SELECT COUNT(*) AS count FROM slot_events").fetchone()["count"]
        return {"vacancy_announcements": int(vacancies), "slot_transitions": int(transitions)}

    def integrity_check(self) -> str:
        with self._connect() as conn:
            return str(conn.execute("PRAGMA integrity_check").fetchone()[0])

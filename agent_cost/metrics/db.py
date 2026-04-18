"""
SQLite persistence for benchmark run metrics.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any


class MetricsDB:
    """Thin SQLite wrapper for storing and querying benchmark results."""

    def __init__(self, db_path: str | None = None):
        if db_path is None:
            db_path = str(
                Path(__file__).resolve().parents[1] / "outputs" / "metrics.db"
            )
        self.db_path = db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn: sqlite3.Connection | None = None
        self._connect()

    def _connect(self) -> None:
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    def _create_tables(self) -> None:
        assert self.conn is not None
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id     TEXT NOT NULL,
                model       TEXT NOT NULL,
                architecture TEXT NOT NULL,
                output      TEXT,
                correct     INTEGER,
                error       TEXT,
                elapsed_sec REAL,
                input_tokens  INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                total_cost  REAL DEFAULT 0.0,
                metrics_json TEXT,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(task_id, model, architecture)
            );

            CREATE TABLE IF NOT EXISTS tool_calls (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id   INTEGER NOT NULL REFERENCES runs(id),
                tool_name TEXT NOT NULL,
                call_count INTEGER DEFAULT 0
            );
            """
        )
        self.conn.commit()

    def insert_run(self, result: dict[str, Any]) -> int | None:
        """
        Insert a run result. Returns the row id, or None on conflict.
        """
        assert self.conn is not None
        metrics = result.get("metrics", {})
        eval_result = result.get("eval_result", {})
        cost_info = metrics.get("cost", {})

        try:
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO runs
                    (task_id, model, architecture, output, correct, error,
                     elapsed_sec, input_tokens, output_tokens, total_cost,
                     metrics_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.get("task_id", ""),
                    result.get("model", ""),
                    result.get("architecture", ""),
                    result.get("output", ""),
                    1 if eval_result.get("correct") else 0,
                    result.get("error"),
                    metrics.get("elapsed_seconds", 0),
                    metrics.get("input_tokens", 0),
                    metrics.get("output_tokens", 0),
                    cost_info.get("total_cost", 0),
                    json.dumps(metrics),
                ),
            )
            self.conn.commit()

            if cur.lastrowid and cur.rowcount > 0:
                # Insert tool calls
                run_id = cur.lastrowid
                for tool_name, count in metrics.get("tool_calls", {}).items():
                    self.conn.execute(
                        "INSERT INTO tool_calls (run_id, tool_name, call_count) VALUES (?, ?, ?)",
                        (run_id, tool_name, count),
                    )
                self.conn.commit()
                return run_id

            return None
        except sqlite3.Error:
            self.conn.rollback()
            return None

    def run_exists(self, task_id: str, model: str, architecture: str) -> bool:
        """Check if a run result already exists (for checkpoint skipping)."""
        assert self.conn is not None
        cur = self.conn.execute(
            "SELECT 1 FROM runs WHERE task_id=? AND model=? AND architecture=?",
            (task_id, model, architecture),
        )
        return cur.fetchone() is not None

    def summary_stats(self) -> dict[str, Any]:
        """Return aggregate stats from the runs table."""
        assert self.conn is not None
        cur = self.conn.execute(
            """
            SELECT
                COUNT(*) as total_runs,
                SUM(correct) as correct_runs,
                AVG(elapsed_sec) as avg_elapsed,
                SUM(total_cost) as total_cost
            FROM runs
            """
        )
        row = cur.fetchone()
        if row is None:
            return {"total_runs": 0}
        return {
            "total_runs": row[0],
            "correct_runs": row[1] or 0,
            "avg_elapsed": round(row[2] or 0, 3),
            "total_cost": round(row[3] or 0, 6),
        }

    def export_csv(self, output_path: str) -> int:
        """Export runs table to CSV. Returns row count."""
        import csv

        assert self.conn is not None
        cur = self.conn.execute("SELECT * FROM runs")
        columns = [desc[0] for desc in cur.description]
        rows = cur.fetchall()

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(columns)
            writer.writerows(rows)

        return len(rows)

    def close(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None

"""Хранилище порций, прогнозов, истории показателей и запусков."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from energy_forecast import ROOT

DATABASE_PATH = ROOT / "data" / "monitoring.sqlite3"


def connect(path: str | Path = DATABASE_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize(path: str | Path = DATABASE_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS raw_data (
                batch TEXT NOT NULL,
                country TEXT NOT NULL,
                year INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (batch, country, year)
            );
            CREATE TABLE IF NOT EXISTS predictions (
                batch TEXT NOT NULL,
                country TEXT NOT NULL,
                iso_code TEXT NOT NULL,
                year INTEGER NOT NULL,
                actual REAL,
                prediction REAL NOT NULL,
                model_version TEXT NOT NULL,
                PRIMARY KEY (batch, iso_code, year)
            );
            CREATE TABLE IF NOT EXISTS metrics_history (
                batch TEXT NOT NULL,
                metric TEXT NOT NULL,
                value REAL NOT NULL,
                calculated_at TEXT NOT NULL,
                PRIMARY KEY (batch, metric)
            );
            CREATE TABLE IF NOT EXISTS runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT NOT NULL,
                status TEXT NOT NULL,
                rows INTEGER NOT NULL,
                model_version TEXT,
                duration_ms REAL NOT NULL,
                message TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alerts (
                batch TEXT NOT NULL,
                code TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                PRIMARY KEY (batch, code)
            );
            CREATE INDEX IF NOT EXISTS idx_predictions_batch ON predictions(batch);
            CREATE INDEX IF NOT EXISTS idx_metrics_time ON metrics_history(calculated_at);
            """
        )
        columns = {row["name"] for row in con.execute("PRAGMA table_info(runs)")}
        if "run_id" not in columns:
            con.executescript(
                """
                ALTER TABLE runs RENAME TO runs_legacy;
                CREATE TABLE runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    rows INTEGER NOT NULL,
                    model_version TEXT,
                    duration_ms REAL NOT NULL,
                    message TEXT NOT NULL
                );
                INSERT INTO runs(batch, started_at, finished_at, status, rows,
                                 model_version, duration_ms, message)
                SELECT batch, started_at, finished_at, status, rows,
                       model_version, duration_ms, message
                FROM runs_legacy;
                DROP TABLE runs_legacy;
                """
            )


def current_metrics(path: str | Path = DATABASE_PATH) -> dict:
    with connect(path) as con:
        batch = con.execute(
            "SELECT batch FROM runs WHERE status = 'ok' "
            "ORDER BY finished_at DESC, run_id DESC LIMIT 1"
        ).fetchone()
        if batch is None:
            return {"batch": None, "metrics": {}, "alerts": []}
        rows = con.execute(
            "SELECT metric, value FROM metrics_history WHERE batch = ? ORDER BY metric",
            (batch["batch"],),
        ).fetchall()
        alerts = con.execute(
            "SELECT code, severity, message FROM alerts WHERE batch = ? ORDER BY severity, code",
            (batch["batch"],),
        ).fetchall()
    return {
        "batch": batch["batch"],
        "metrics": {row["metric"]: row["value"] for row in rows},
        "alerts": [dict(row) for row in alerts],
    }


def metrics_history(path: str | Path = DATABASE_PATH) -> list[dict]:
    with connect(path) as con:
        rows = con.execute(
            "SELECT batch, metric, value, calculated_at FROM metrics_history "
            "ORDER BY calculated_at, metric"
        ).fetchall()
    return [dict(row) for row in rows]


def metrics_for_batch(batch: str, path: str | Path = DATABASE_PATH) -> dict[str, float]:
    with connect(path) as con:
        rows = con.execute(
            "SELECT metric, value FROM metrics_history WHERE batch = ? ORDER BY metric",
            (batch,),
        ).fetchall()
    return {row["metric"]: row["value"] for row in rows}


def alerts_for_batch(batch: str, path: str | Path = DATABASE_PATH) -> list[dict]:
    with connect(path) as con:
        rows = con.execute(
            "SELECT code, severity, message FROM alerts WHERE batch = ? ORDER BY severity, code",
            (batch,),
        ).fetchall()
    return [dict(row) for row in rows]


def recent_predictions(
    limit: int = 20, path: str | Path = DATABASE_PATH, batch: str | None = None
) -> list[dict]:
    with connect(path) as con:
        if batch is None:
            rows = con.execute(
                "SELECT batch, country, iso_code, year, actual, prediction, model_version "
                "FROM predictions ORDER BY ABS(COALESCE(actual, prediction) - prediction) DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT batch, country, iso_code, year, actual, prediction, model_version "
                "FROM predictions WHERE batch = ? "
                "ORDER BY ABS(COALESCE(actual, prediction) - prediction) DESC LIMIT ?",
                (batch, limit),
            ).fetchall()
    return [dict(row) for row in rows]


def run_history(path: str | Path = DATABASE_PATH) -> list[dict]:
    with connect(path) as con:
        rows = con.execute(
            "SELECT run_id, batch, started_at, finished_at, status, rows, model_version, duration_ms, message "
            "FROM runs ORDER BY run_id"
        ).fetchall()
    return [dict(row) for row in rows]


def save_batch(
    batch: str,
    raw_records: list[dict],
    prediction_records: list[dict],
    metrics: dict[str, float],
    alerts: list[dict],
    run: dict,
    path: str | Path = DATABASE_PATH,
) -> None:
    with connect(path) as con:
        con.execute("BEGIN IMMEDIATE")
        for table in ("raw_data", "predictions", "metrics_history", "alerts"):
            con.execute(f"DELETE FROM {table} WHERE batch = ?", (batch,))
        con.executemany(
            "INSERT INTO raw_data(batch, country, year, payload_json) VALUES (?, ?, ?, ?)",
            [
                (batch, row["country"], int(row["year"]),
                 json.dumps(row, ensure_ascii=False, allow_nan=False))
                for row in raw_records
            ],
        )
        con.executemany(
            "INSERT INTO predictions(batch, country, iso_code, year, actual, prediction, model_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    batch, row["country"], row["iso_code"], int(row["year"]),
                    row.get("actual"), float(row["prediction"]), row["model_version"],
                )
                for row in prediction_records
            ],
        )
        con.executemany(
            "INSERT INTO metrics_history(batch, metric, value, calculated_at) VALUES (?, ?, ?, ?)",
            [(batch, name, float(value), run["finished_at"]) for name, value in metrics.items()],
        )
        con.executemany(
            "INSERT INTO alerts(batch, code, severity, message) VALUES (?, ?, ?, ?)",
            [(batch, row["code"], row["severity"], row["message"]) for row in alerts],
        )
        con.execute(
            "INSERT INTO runs "
            "(batch, started_at, finished_at, status, rows, model_version, duration_ms, message) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                batch, run["started_at"], run["finished_at"], run["status"], run["rows"],
                run.get("model_version"), run["duration_ms"], run.get("message", ""),
            ),
        )


def save_rejected_run(batch: str, run: dict, path: str | Path = DATABASE_PATH) -> None:
    with connect(path) as con:
        con.execute(
            "INSERT INTO runs "
            "(batch, started_at, finished_at, status, rows, model_version, duration_ms, message) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                batch, run["started_at"], run["finished_at"],
                run.get("status", "rejected"), run["rows"],
                run.get("model_version"), run["duration_ms"], run["message"],
            ),
        )

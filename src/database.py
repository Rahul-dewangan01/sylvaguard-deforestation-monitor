"""SQLite persistence for analysis runs, scene metadata, and detected hotspots."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                study_area_name TEXT NOT NULL,
                satellite_source TEXT NOT NULL,
                years_json TEXT NOT NULL,
                season_window TEXT NOT NULL,
                cloud_threshold REAL NOT NULL,
                crs TEXT NOT NULL,
                resolution_m REAL NOT NULL,
                total_area_ha REAL NOT NULL,
                latest_forest_pct REAL NOT NULL,
                total_loss_ha REAL NOT NULL,
                total_gain_ha REAL NOT NULL,
                net_change_ha REAL NOT NULL,
                high_risk_ha REAL NOT NULL,
                summary_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scene_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                year INTEGER NOT NULL,
                scene_id TEXT NOT NULL,
                acquisition_date TEXT NOT NULL,
                cloud_cover_pct REAL,
                collection TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS hotspot_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                cluster_id INTEGER NOT NULL,
                centroid_lon REAL NOT NULL,
                centroid_lat REAL NOT NULL,
                area_ha REAL NOT NULL,
                severity_score REAL NOT NULL,
                mean_ndvi_before REAL,
                mean_ndvi_after REAL,
                mean_nbr_delta REAL,
                explanation TEXT,
                FOREIGN KEY (run_id) REFERENCES analysis_runs(id) ON DELETE CASCADE
            );
            """
        )


def save_analysis_run(
    study_area_name: str,
    satellite_source: str,
    years: list[int],
    season_window: str,
    cloud_threshold: float,
    crs: str,
    resolution_m: float,
    total_area_ha: float,
    latest_forest_pct: float,
    total_loss_ha: float,
    total_gain_ha: float,
    net_change_ha: float,
    high_risk_ha: float,
    summary: dict[str, Any],
    scenes: list[dict[str, Any]] | None = None,
    hotspots: list[dict[str, Any]] | None = None,
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO analysis_runs (
                created_at, study_area_name, satellite_source, years_json,
                season_window, cloud_threshold, crs, resolution_m,
                total_area_ha, latest_forest_pct, total_loss_ha, total_gain_ha,
                net_change_ha, high_risk_ha, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                study_area_name,
                satellite_source,
                json.dumps(years),
                season_window,
                float(cloud_threshold),
                crs,
                float(resolution_m),
                float(total_area_ha),
                float(latest_forest_pct),
                float(total_loss_ha),
                float(total_gain_ha),
                float(net_change_ha),
                float(high_risk_ha),
                json.dumps(summary, default=str),
            ),
        )
        run_id = int(cur.lastrowid)

        if scenes:
            conn.executemany(
                """
                INSERT INTO scene_records (run_id, year, scene_id, acquisition_date, cloud_cover_pct, collection)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        int(s["year"]),
                        str(s["scene_id"]),
                        str(s["acquisition_date"]),
                        float(s.get("cloud_cover_pct", 0.0)),
                        str(s.get("collection", satellite_source)),
                    )
                    for s in scenes
                ],
            )

        if hotspots:
            conn.executemany(
                """
                INSERT INTO hotspot_records (
                    run_id, cluster_id, centroid_lon, centroid_lat,
                    area_ha, severity_score, mean_ndvi_before, mean_ndvi_after,
                    mean_nbr_delta, explanation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        int(h["cluster_id"]),
                        float(h["centroid_lon"]),
                        float(h["centroid_lat"]),
                        float(h["area_ha"]),
                        float(h["severity_score"]),
                        float(h.get("mean_ndvi_before", 0.0)),
                        float(h.get("mean_ndvi_after", 0.0)),
                        float(h.get("mean_nbr_delta", 0.0)),
                        str(h.get("explanation", "")),
                    )
                    for h in hotspots
                ],
            )
    return run_id


def list_analysis_runs(limit: int = 20, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM analysis_runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]

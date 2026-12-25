"""
PD Detect Pro — Clinician-in-the-Loop Monitoring & Feedback Store (SQLite)
Zero raw audio is ever stored. Persists only anonymous screening telemetry
(abstention rate, audio quality/SNR drift, risk level) and optional specialist
confirmation feedback for safe continual recalibration.
"""

import os
import sqlite3
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "monitoring.db")


def _connect(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id TEXT,
                timestamp TEXT NOT NULL,
                probability REAL NOT NULL,
                quality_score REAL,
                snr_db REAL,
                abstained INTEGER NOT NULL DEFAULT 0,
                risk_level TEXT,
                model_version TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS clinician_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                confirmed_label TEXT NOT NULL,
                updrs_score REAL,
                notes TEXT
            )
            """
        )
        conn.commit()


def log_screening(result: dict, db_path: str = DEFAULT_DB_PATH) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO telemetry (
                analysis_id, timestamp, probability, quality_score,
                snr_db, abstained, risk_level, model_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(result.get("id", "")),
                datetime.now(timezone.utc).isoformat(),
                float(result.get("probability", 0.0)),
                float(result.get("quality_score", 0.0)),
                float(result.get("snr_db", 0.0)),
                1 if result.get("abstained") else 0,
                str(result.get("risk_level", "Indeterminate")),
                str(result.get("model_version", "4.0.0")),
            ),
        )
        conn.commit()


def record_clinician_feedback(
    analysis_id: str,
    confirmed_label: str,
    updrs_score: float | None = None,
    notes: str = "",
    db_path: str = DEFAULT_DB_PATH,
) -> dict:
    init_db(db_path)
    label_norm = confirmed_label.strip()
    allowed = {"PD", "Healthy", "Inconclusive"}
    if label_norm not in allowed:
        raise ValueError(f"confirmed_label must be one of {sorted(allowed)}")

    ts = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO clinician_feedback (analysis_id, timestamp, confirmed_label, updrs_score, notes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (analysis_id.strip(), ts, label_norm, updrs_score, (notes or "").strip()[:500]),
        )
        conn.commit()
    return {
        "status": "recorded",
        "analysis_id": analysis_id.strip(),
        "confirmed_label": label_norm,
        "updrs_score": updrs_score,
        "timestamp": ts,
    }


def get_monitoring_summary(db_path: str = DEFAULT_DB_PATH) -> dict:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(abstained) AS abstained_count,
                AVG(quality_score) AS avg_quality,
                AVG(snr_db) AS avg_snr,
                AVG(probability) AS avg_probability
            FROM telemetry
            """
        ).fetchone()
        fb_rows = conn.execute(
            "SELECT confirmed_label, COUNT(*) AS cnt FROM clinician_feedback GROUP BY confirmed_label"
        ).fetchall()

    total = int(row["total"] or 0)
    abstained_count = int(row["abstained_count"] or 0)
    abstention_rate = round((abstained_count / total) * 100.0, 2) if total > 0 else 0.0
    avg_quality = round(float(row["avg_quality"]), 2) if row["avg_quality"] is not None else 0.0
    avg_snr = round(float(row["avg_snr"]), 2) if row["avg_snr"] is not None else 0.0
    avg_prob = round(float(row["avg_probability"]), 4) if row["avg_probability"] is not None else 0.0

    feedback_counts = {r["confirmed_label"]: int(r["cnt"]) for r in fb_rows}
    drift_alert = bool(total >= 10 and (abstention_rate > 35.0 or avg_quality < 50.0))

    return {
        "total_screenings": total,
        "abstained_count": abstained_count,
        "abstention_rate_pct": abstention_rate,
        "avg_quality_score": avg_quality,
        "avg_snr_db": avg_snr,
        "avg_probability": avg_prob,
        "clinician_feedback_counts": feedback_counts,
        "total_clinician_reviews": sum(feedback_counts.values()),
        "drift_alert": drift_alert,
        "privacy_guarantee": "Zero raw audio stored; anonymous metrics only.",
    }

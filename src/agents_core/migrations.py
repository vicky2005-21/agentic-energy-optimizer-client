"""Versioned SQLite migrations and tamper-evident audit hash chain (Sec 12, 6.7, T-8).

Migrations are strictly non-destructive: they upgrade any existing database in place
without losing runs, backfill `prev_hash`/`row_hash` across pre-existing runs in
`created_utc` order, and are safe to execute repeatedly (idempotent).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from src.agents_core.types import utc_now

GENESIS_HASH = "GENESIS"
LATEST_SCHEMA_VERSION = 2

_MIGRATION_1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    applied_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_episodes (
    episode_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    agent TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    observation_json TEXT NOT NULL,
    options_json TEXT NOT NULL,
    decision_json TEXT NOT NULL,
    confidence REAL NOT NULL,
    exploratory INTEGER NOT NULL DEFAULT 0,
    outputs_json TEXT,
    created_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_run ON agent_episodes(run_id);
CREATE INDEX IF NOT EXISTS idx_episodes_agent_time ON agent_episodes(agent, created_utc);

CREATE TABLE IF NOT EXISTS agent_rewards (
    episode_id TEXT PRIMARY KEY,
    reward REAL NOT NULL,
    components_json TEXT NOT NULL,
    outcome_source TEXT NOT NULL,
    computed_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_policies (
    agent TEXT NOT NULL,
    version TEXT NOT NULL,
    params_json TEXT NOT NULL,
    parent_version TEXT,
    evidence_json TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (agent, version)
);
CREATE INDEX IF NOT EXISTS idx_policies_active ON agent_policies(agent, active);

CREATE TABLE IF NOT EXISTS agent_messages (
    msg_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    round INTEGER NOT NULL DEFAULT 1,
    sender TEXT NOT NULL,
    receivers TEXT NOT NULL,
    type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_run_seq ON agent_messages(run_id, seq);

CREATE TABLE IF NOT EXISTS agent_memory_facts (
    agent TEXT NOT NULL,
    plant_key TEXT NOT NULL,
    fact_key TEXT NOT NULL,
    value_json TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    updated_utc TEXT NOT NULL,
    PRIMARY KEY (agent, plant_key, fact_key)
);

CREATE TABLE IF NOT EXISTS outcomes (
    run_id TEXT PRIMARY KEY,
    forecast_date TEXT,
    actual_load_json TEXT NOT NULL,
    realised_cost REAL,
    realised_co2 REAL,
    corrections TEXT,
    source TEXT NOT NULL,
    recorded_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL,
    reason TEXT,
    settings_json TEXT,
    simulated INTEGER NOT NULL DEFAULT 0,
    created_utc TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_run ON feedback(run_id);

CREATE TABLE IF NOT EXISTS experiments (
    exp_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config_json TEXT NOT NULL,
    seed INTEGER NOT NULL,
    started_utc TEXT NOT NULL,
    finished_utc TEXT,
    results_path TEXT
);
"""

# Immutable run columns covered by the tamper-evident hash chain.
# Mutable approval fields (approval_status/note/reviewer/reviewed_utc) are excluded
# because human review happens after creation and is logged immutably in `feedback`.
HASHED_RUN_COLUMNS = (
    "run_id",
    "parent_run_id",
    "created_utc",
    "source",
    "dataset_name",
    "dataset_hash",
    "dataset_days",
    "forecast_date",
    "status",
    "status_detail",
    "model_version",
    "payload",
)


def compute_run_hash(row: dict[str, Any], prev_hash: str) -> str:
    """Compute a deterministic SHA-256 chain hash for one `runs` row."""
    canonical = {
        "prev_hash": prev_hash,
        **{col: row.get(col) for col in HASHED_RUN_COLUMNS},
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _column_names(con: sqlite3.Connection, table: str) -> set[str]:
    rows = con.execute(f"PRAGMA table_info({table})").fetchall()
    return {r[1] for r in rows}


def _ensure_runs_hash_columns(con: sqlite3.Connection) -> None:
    cols = _column_names(con, "runs")
    if not cols:
        return
    if "prev_hash" not in cols:
        con.execute("ALTER TABLE runs ADD COLUMN prev_hash TEXT")
    if "row_hash" not in cols:
        con.execute("ALTER TABLE runs ADD COLUMN row_hash TEXT")


def backfill_hash_chain(con: sqlite3.Connection) -> int:
    """Backfill `prev_hash` and `row_hash` in chronological `(created_utc, run_id)` order.

    Returns the number of rows updated.
    """
    _ensure_runs_hash_columns(con)
    rows = con.execute(
        f"SELECT {', '.join(HASHED_RUN_COLUMNS)}, prev_hash, row_hash "
        "FROM runs ORDER BY created_utc ASC, run_id ASC"
    ).fetchall()
    prev = GENESIS_HASH
    updated = 0
    for r in rows:
        row_dict = {col: r[i] for i, col in enumerate(HASHED_RUN_COLUMNS)}
        existing_prev = r[len(HASHED_RUN_COLUMNS)]
        existing_hash = r[len(HASHED_RUN_COLUMNS) + 1]
        expected_hash = compute_run_hash(row_dict, prev)
        if existing_prev is None or existing_hash is None:
            con.execute(
                "UPDATE runs SET prev_hash = ?, row_hash = ? WHERE run_id = ?",
                (prev, expected_hash, row_dict["run_id"]),
            )
            updated += 1
            prev = expected_hash
        else:
            prev = existing_hash
    return updated


def latest_chain_hash(con: sqlite3.Connection, exclude_run_id: str | None = None) -> str:
    """Return the latest `row_hash` in `(created_utc, run_id)` order, or GENESIS_HASH."""
    _ensure_runs_hash_columns(con)
    if exclude_run_id:
        r = con.execute(
            "SELECT row_hash FROM runs WHERE run_id != ? AND row_hash IS NOT NULL "
            "ORDER BY created_utc DESC, run_id DESC LIMIT 1",
            (exclude_run_id,),
        ).fetchone()
    else:
        r = con.execute(
            "SELECT row_hash FROM runs WHERE row_hash IS NOT NULL "
            "ORDER BY created_utc DESC, run_id DESC LIMIT 1"
        ).fetchone()
    return str(r[0]) if r and r[0] else GENESIS_HASH


def verify_chain(con: sqlite3.Connection) -> dict[str, Any]:
    """Verify the tamper-evident hash chain over every row in `runs` (6.7, Q4b).

    Returns ``{"ok": bool, "checked": int, "errors": list[dict]}``.
    """
    cols = _column_names(con, "runs")
    if "prev_hash" not in cols or "row_hash" not in cols:
        return {"ok": False, "checked": 0, "errors": [{"reason": "hash columns missing from runs table"}]}
    rows = con.execute(
        f"SELECT {', '.join(HASHED_RUN_COLUMNS)}, prev_hash, row_hash "
        "FROM runs ORDER BY created_utc ASC, run_id ASC"
    ).fetchall()
    expected_prev = GENESIS_HASH
    errors: list[dict[str, Any]] = []
    for idx, r in enumerate(rows):
        row_dict = {col: r[i] for i, col in enumerate(HASHED_RUN_COLUMNS)}
        stored_prev = r[len(HASHED_RUN_COLUMNS)]
        stored_hash = r[len(HASHED_RUN_COLUMNS) + 1]
        expected_hash = compute_run_hash(row_dict, expected_prev)
        if stored_prev != expected_prev:
            errors.append(
                {
                    "index": idx,
                    "run_id": row_dict["run_id"],
                    "reason": "prev_hash_mismatch",
                    "expected_prev_hash": expected_prev,
                    "stored_prev_hash": stored_prev,
                }
            )
        if stored_hash != expected_hash:
            errors.append(
                {
                    "index": idx,
                    "run_id": row_dict["run_id"],
                    "reason": "row_hash_mismatch",
                    "expected_row_hash": expected_hash,
                    "stored_row_hash": stored_hash,
                }
            )
        expected_prev = stored_hash if stored_hash else expected_hash
    return {"ok": len(errors) == 0, "checked": len(rows), "errors": errors}


def applied_versions(con: sqlite3.Connection) -> set[int]:
    """Return the set of schema migration versions already applied to `con`."""
    exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    ).fetchone()
    if not exists:
        return set()
    return {int(r[0]) for r in con.execute("SELECT version FROM schema_migrations").fetchall()}


def apply_migrations(con: sqlite3.Connection) -> list[int]:
    """Apply all pending migrations idempotently and return newly applied version IDs."""
    done = applied_versions(con)
    newly_applied: list[int] = []

    if 1 not in done:
        con.executescript(_MIGRATION_1_SQL)
        con.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_utc) VALUES (?,?,?)",
            (1, "agents_core_tables", utc_now()),
        )
        newly_applied.append(1)

    if 2 not in done:
        _ensure_runs_hash_columns(con)
        backfill_hash_chain(con)
        con.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, name, applied_utc) VALUES (?,?,?)",
            (2, "runs_audit_hash_chain", utc_now()),
        )
        newly_applied.append(2)

    return newly_applied

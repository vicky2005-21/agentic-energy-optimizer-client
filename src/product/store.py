"""Persistent run history (SQLite).

One row per run in `runs`, one row per agent execution in `agent_steps`. Everything a page
or an export needs is stored, so results survive a server restart and every export is
rebuilt from the same stored run. The database path can be moved to a persistent disk with
the ENERGY_APP_DB environment variable.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.utils import config as C

DB_PATH = Path(os.environ.get("ENERGY_APP_DB", C.ROOT / "data" / "app" / "energy_assistant.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, parent_run_id TEXT, created_utc TEXT, source TEXT,
    dataset_name TEXT, dataset_hash TEXT, dataset_days INTEGER, forecast_date TEXT,
    status TEXT, status_detail TEXT, model_version TEXT,
    approval_status TEXT, approval_note TEXT, reviewer TEXT, reviewed_utc TEXT,
    payload TEXT
);
CREATE TABLE IF NOT EXISTS agent_steps (
    run_id TEXT, step INTEGER, agent TEXT, depends_on TEXT, status TEXT,
    started_utc TEXT, finished_utc TEXT, seconds REAL, inputs TEXT, outputs TEXT, error TEXT,
    PRIMARY KEY (run_id, step)
);
CREATE TABLE IF NOT EXISTS datasets (
    dataset_hash TEXT PRIMARY KEY, name TEXT, hourly TEXT
);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@contextmanager
def connect():
    from src.agents_core import migrations

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA journal_mode=WAL")
    except sqlite3.DatabaseError:
        pass
    con.executescript(SCHEMA)
    migrations.apply_migrations(con)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _j(o) -> str:
    return json.dumps(o, default=_default)


def _default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, pd.DataFrame):
        return json.loads(o.to_json(orient="split", date_format="iso"))
    if isinstance(o, pd.Series):
        return json.loads(o.to_json(orient="split"))
    raise TypeError(type(o))


def frame(obj) -> pd.DataFrame:
    """Rebuild a DataFrame stored with orient='split'."""
    if obj is None:
        return pd.DataFrame()
    return pd.DataFrame(obj["data"], columns=obj["columns"])


def save_dataset(dataset_hash: str, name: str, hourly: pd.DataFrame) -> None:
    with connect() as con:
        con.execute("INSERT OR IGNORE INTO datasets VALUES (?,?,?)",
                    (dataset_hash, name, hourly.reset_index().to_json(orient="split", date_format="iso")))


def load_dataset(dataset_hash: str) -> pd.DataFrame | None:
    with connect() as con:
        r = con.execute("SELECT hourly FROM datasets WHERE dataset_hash=?", (dataset_hash,)).fetchone()
    if not r:
        return None
    d = json.loads(r["hourly"])
    df = pd.DataFrame(d["data"], columns=d["columns"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.set_index("timestamp")


def save_run(run: dict) -> str:
    from src.agents_core import migrations

    payload_json = _j(run.get("payload", {}))
    with connect() as con:
        prev_hash = migrations.latest_chain_hash(con, exclude_run_id=run["run_id"])
        row_for_hash = {
            "run_id": run["run_id"],
            "parent_run_id": run.get("parent_run_id"),
            "created_utc": run["created_utc"],
            "source": run["source"],
            "dataset_name": run.get("dataset_name"),
            "dataset_hash": run.get("dataset_hash"),
            "dataset_days": run.get("dataset_days"),
            "forecast_date": run.get("forecast_date"),
            "status": run["status"],
            "status_detail": run.get("status_detail"),
            "model_version": run.get("model_version"),
            "payload": payload_json,
        }
        row_hash = migrations.compute_run_hash(row_for_hash, prev_hash)
        con.execute(
            """INSERT OR REPLACE INTO runs (
                run_id, parent_run_id, created_utc, source,
                dataset_name, dataset_hash, dataset_days, forecast_date,
                status, status_detail, model_version,
                approval_status, approval_note, reviewer, reviewed_utc,
                payload, prev_hash, row_hash
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run["run_id"], run.get("parent_run_id"), run["created_utc"], run["source"], run.get("dataset_name"),
                run.get("dataset_hash"), run.get("dataset_days"), run.get("forecast_date"), run["status"],
                run.get("status_detail"), run.get("model_version"), run.get("approval_status"), run.get("approval_note"),
                run.get("reviewer"), run.get("reviewed_utc"), payload_json, prev_hash, row_hash,
            ),
        )
    return row_hash


def save_steps(run_id: str, steps: list[dict]) -> None:
    with connect() as con:
        for i, s in enumerate(steps):
            con.execute("INSERT OR REPLACE INTO agent_steps VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                run_id, i + 1, s["agent"], ", ".join(s.get("depends_on", [])), s["status"], s.get("started_utc"),
                s.get("finished_utc"), s.get("seconds"), s.get("inputs", ""), s.get("outputs", ""), s.get("error", "")))


def list_runs(limit: int = 200) -> pd.DataFrame:
    with connect() as con:
        rows = con.execute("""SELECT run_id, parent_run_id, created_utc, source, dataset_name, forecast_date, status,
                              status_detail, approval_status, reviewer, reviewed_utc, model_version
                              FROM runs ORDER BY created_utc DESC LIMIT ?""", (limit,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_run(run_id: str) -> dict | None:
    with connect() as con:
        r = con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["payload"] = json.loads(d["payload"] or "{}")
    return d


def get_steps(run_id: str) -> pd.DataFrame:
    with connect() as con:
        rows = con.execute("SELECT * FROM agent_steps WHERE run_id=? ORDER BY step", (run_id,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def validate_approval_eligibility(
    run: dict | None,
    candidate_id: str | None = None,
    verdict_fingerprint: str | None = None,
) -> tuple[bool, str]:
    """Verify that a run (and candidate) is strictly eligible for human approval (Ground rule 4).

    Enforces:
    - HOLD, BLOCKED, and FAILED runs can never be approved.
    - On `agent_assisted` runs, only the active candidate (`active_candidate_id`) with fresh,
      fingerprint-matched PASS Safety and Risk verdicts can be approved (no carry-over from P1 to P2).
    """
    if run is None:
        return False, "Run not found."
    status = str(run.get("status") or "")
    if status != "COMPLETED":
        return False, f"Run with status '{status}' cannot be approved (only COMPLETED / READY_FOR_REVIEW runs are eligible)."

    payload = run.get("payload") or {}
    if payload.get("mode") == "agent_assisted" or payload.get("candidates"):
        if payload.get("revision_outcome") == "HOLD":
            return False, f"HOLD run cannot be approved: {payload.get('hold_reason') or 'unresolved risk or infeasibility'}."
        active_id = payload.get("active_candidate_id")
        cands = payload.get("candidates") or []
        active = next((c for c in cands if c.get("candidate_id") == active_id), None)
        if active is None:
            return False, "No active candidate found for approval."
        if candidate_id is not None and candidate_id != active_id:
            return False, f"Candidate '{candidate_id}' is superseded; only active candidate '{active_id}' can be approved."
        cand_fp = active.get("fingerprint")
        sv = active.get("safety_verdict") or {}
        rv = active.get("risk_verdict") or {}
        if verdict_fingerprint is not None and verdict_fingerprint != cand_fp:
            return False, (
                f"Verdict fingerprint mismatch: provided verdict does not match active candidate '{active_id}' "
                f"fingerprint (no carry-over allowed)."
            )
        if not sv.get("passed") or sv.get("fingerprint") != cand_fp:
            return False, f"Active candidate '{active_id}' lacks a fresh passing Safety verdict matching its fingerprint."
        if not rv.get("passed") or rv.get("fingerprint") != cand_fp:
            return False, f"Active candidate '{active_id}' lacks a fresh passing Risk stress-test verdict matching its fingerprint."
    return True, "Eligible for approval."


def set_approval(
    run_id: str,
    status: str,
    note: str,
    reviewer: str,
    candidate_id: str | None = None,
    verdict_fingerprint: str | None = None,
) -> None:
    from src.agents_core.types import new_id

    if status == "APPROVED":
        run = get_run(run_id)
        ok, reason = validate_approval_eligibility(
            run, candidate_id=candidate_id, verdict_fingerprint=verdict_fingerprint
        )
        if not ok:
            raise ValueError(reason)

    ts = now()
    with connect() as con:
        con.execute(
            "UPDATE runs SET approval_status=?, approval_note=?, reviewer=?, reviewed_utc=? WHERE run_id=?",
            (status, note, reviewer, ts, run_id),
        )
        r = con.execute("SELECT payload FROM runs WHERE run_id=?", (run_id,)).fetchone()
        settings = {}
        if r and r["payload"]:
            try:
                settings = json.loads(r["payload"]).get("config") or {}
            except (ValueError, TypeError):
                settings = {}
        con.execute(
            "INSERT INTO feedback (feedback_id, run_id, reviewer, decision, reason, settings_json, simulated, created_utc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (new_id("FB"), run_id, reviewer, status, note, _j(settings), 0, ts),
        )


def verify_audit_chain() -> dict:
    """Verify the SHA-256 tamper-evident hash chain across all rows in `runs` (6.7, Q4b)."""
    from src.agents_core import migrations

    with connect() as con:
        return migrations.verify_chain(con)


def get_episodes(run_id: str | None = None, agent: str | None = None, limit: int = 200) -> pd.DataFrame:
    sql = "SELECT * FROM agent_episodes WHERE 1=1"
    params: list = []
    if run_id is not None:
        sql += " AND run_id=?"
        params.append(run_id)
    if agent is not None:
        sql += " AND agent=?"
        params.append(agent)
    sql += " ORDER BY created_utc DESC LIMIT ?"
    params.append(limit)
    with connect() as con:
        rows = con.execute(sql, params).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_messages(run_id: str) -> pd.DataFrame:
    with connect() as con:
        rows = con.execute("SELECT * FROM agent_messages WHERE run_id=? ORDER BY seq ASC", (run_id,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_rewards(agent: str | None = None, limit: int = 200) -> pd.DataFrame:
    if agent is not None:
        sql = """SELECT r.*, e.run_id, e.agent, e.policy_version
                 FROM agent_rewards r JOIN agent_episodes e ON e.episode_id = r.episode_id
                 WHERE e.agent=? ORDER BY r.computed_utc DESC LIMIT ?"""
        params: list = [agent, limit]
    else:
        sql = """SELECT r.*, e.run_id, e.agent, e.policy_version
                 FROM agent_rewards r JOIN agent_episodes e ON e.episode_id = r.episode_id
                 ORDER BY r.computed_utc DESC LIMIT ?"""
        params = [limit]
    with connect() as con:
        rows = con.execute(sql, params).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_policies(agent: str | None = None) -> pd.DataFrame:
    with connect() as con:
        if agent is not None:
            rows = con.execute(
                "SELECT * FROM agent_policies WHERE agent=? ORDER BY created_utc ASC, version ASC", (agent,)
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM agent_policies ORDER BY agent ASC, created_utc ASC, version ASC"
            ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_memory_facts(agent: str | None = None, plant_key: str | None = None) -> pd.DataFrame:
    sql = "SELECT * FROM agent_memory_facts WHERE 1=1"
    params: list = []
    if agent is not None:
        sql += " AND agent=?"
        params.append(agent)
    if plant_key is not None:
        sql += " AND plant_key=?"
        params.append(plant_key)
    sql += " ORDER BY updated_utc DESC"
    with connect() as con:
        rows = con.execute(sql, params).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_outcomes(run_id: str | None = None, limit: int = 200) -> pd.DataFrame:
    with connect() as con:
        if run_id is not None:
            rows = con.execute("SELECT * FROM outcomes WHERE run_id=?", (run_id,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM outcomes ORDER BY recorded_utc DESC LIMIT ?", (limit,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_feedback(run_id: str | None = None, limit: int = 200) -> pd.DataFrame:
    with connect() as con:
        if run_id is not None:
            rows = con.execute(
                "SELECT * FROM feedback WHERE run_id=? ORDER BY created_utc DESC", (run_id,)
            ).fetchall()
        else:
            rows = con.execute(
                "SELECT * FROM feedback ORDER BY created_utc DESC LIMIT ?", (limit,)
            ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def save_experiment(
    exp_id: str,
    name: str,
    config: dict,
    seed: int,
    started_utc: str,
    finished_utc: str | None = None,
    results_path: str | None = None,
) -> None:
    with connect() as con:
        con.execute(
            "INSERT OR REPLACE INTO experiments "
            "(exp_id, name, config_json, seed, started_utc, finished_utc, results_path) "
            "VALUES (?,?,?,?,?,?,?)",
            (exp_id, name, _j(config), int(seed), started_utc, finished_utc, results_path),
        )


def list_experiments(limit: int = 100) -> pd.DataFrame:
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM experiments ORDER BY started_utc DESC LIMIT ?", (limit,)
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def counts() -> dict:
    with connect() as con:
        r = con.execute("""SELECT COUNT(*) n,
                           SUM(approval_status='AWAITING_REVIEW') waiting,
                           SUM(approval_status='APPROVED') approved,
                           SUM(approval_status='REJECTED') rejected,
                           SUM(status='BLOCKED') blocked, SUM(status='FAILED') failed FROM runs""").fetchone()
    return {k: int(r[k] or 0) for k in r.keys()}

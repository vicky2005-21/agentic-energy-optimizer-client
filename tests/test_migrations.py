"""SQLite migration, hash-chain tamper detection, and restart persistence tests (T-8, Q4b)."""
from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest

from src.agents_core import migrations
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.memory import AgentMemory
from src.agents_core.policy import PolicyStore
from src.agents_core.rewards import record_feedback, record_outcome, save_reward
from src.agents_core.types import Episode, Message, MessageType, RewardRecord, utc_now
from src.product import store
from src.utils import config as C

REAL_DB = C.ROOT / "data" / "app" / "energy_assistant.db"
EXPECTED_NEW_TABLES = {
    "schema_migrations",
    "agent_episodes",
    "agent_rewards",
    "agent_policies",
    "agent_messages",
    "agent_memory_facts",
    "outcomes",
    "feedback",
    "experiments",
}


def test_migration_preserves_existing_db_and_backfills_hash_chain(tmp_path):
    """Migrate a copy of the current DB without losing runs; backfill & verify SHA-256 hash chain."""
    if not REAL_DB.exists():
        pytest.skip("data/app/energy_assistant.db not present")

    copy_db = tmp_path / "migrated.db"
    shutil.copy2(REAL_DB, copy_db)

    # Read pre-migration snapshot directly
    con_before = sqlite3.connect(copy_db)
    before_rows = con_before.execute(
        "SELECT run_id, created_utc, status, payload FROM runs ORDER BY created_utc ASC, run_id ASC"
    ).fetchall()
    con_before.close()
    assert len(before_rows) >= 1

    old_db = store.DB_PATH
    store.DB_PATH = copy_db
    try:
        # Trigger automatic migration via store.connect()
        with store.connect() as con:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            assert EXPECTED_NEW_TABLES.issubset(tables)
            # Idempotency: re-running apply_migrations applies nothing new
            assert migrations.apply_migrations(con) == []

        # All pre-existing runs preserved verbatim
        con_after = sqlite3.connect(copy_db)
        after_rows = con_after.execute(
            "SELECT run_id, created_utc, status, payload, prev_hash, row_hash "
            "FROM runs ORDER BY created_utc ASC, run_id ASC"
        ).fetchall()
        con_after.close()

        assert len(after_rows) == len(before_rows)
        for b, a in zip(before_rows, after_rows, strict=True):
            assert a[:4] == b
            assert a[4] is not None and a[5] is not None
        assert after_rows[0][4] == migrations.GENESIS_HASH

        # Verify hash chain over all backfilled runs
        ver = store.verify_audit_chain()
        assert ver["ok"] is True
        assert ver["checked"] == len(before_rows)
        assert ver["errors"] == []

        # Adding a new run extends the hash chain cleanly
        new_run = {
            "run_id": "RUN-99991231-235959-abcd",
            "parent_run_id": None,
            "created_utc": "2099-12-31T23:59:59.000Z",
            "source": "migration-test",
            "dataset_name": "test_plant",
            "dataset_hash": "deadbeef",
            "dataset_days": 60,
            "forecast_date": "2099-12-31",
            "status": "COMPLETED",
            "status_detail": "ok",
            "model_version": "v1",
            "approval_status": "AWAITING_REVIEW",
            "payload": {"test": True},
        }
        store.save_run(new_run)
        ver2 = store.verify_audit_chain()
        assert ver2["ok"] is True
        assert ver2["checked"] == len(before_rows) + 1

        # Human approval updates runs + logs immutable feedback without breaking hash chain
        store.set_approval(new_run["run_id"], "APPROVED", "Looks safe", "shift_eng")
        ver3 = store.verify_audit_chain()
        assert ver3["ok"] is True
        fb = store.get_feedback(run_id=new_run["run_id"])
        assert len(fb) == 1 and fb.iloc[0]["decision"] == "APPROVED" and int(fb.iloc[0]["simulated"]) == 0
    finally:
        store.DB_PATH = old_db


def test_verify_chain_detects_tampered_row(tmp_path):
    """Mutating a stored run's status/payload or prev_hash must fail verify_chain() (Q4b)."""
    db_path = tmp_path / "tamper.db"
    old_db = store.DB_PATH
    store.DB_PATH = db_path
    try:
        for i in range(3):
            store.save_run(
                {
                    "run_id": f"RUN-2026010{i + 1}-000000-000{i}",
                    "created_utc": f"2026-01-0{i + 1}T00:00:00.000Z",
                    "source": "test",
                    "dataset_name": "steel",
                    "status": "COMPLETED",
                    "payload": {"day": i + 1, "cost_savings_usd": 100.0 + i},
                }
            )
        assert store.verify_audit_chain()["ok"] is True

        # Tamper directly with row 2's payload in SQLite
        con = sqlite3.connect(db_path)
        con.execute(
            "UPDATE runs SET payload = '{\"day\": 2, \"cost_savings_usd\": 99999.0}' "
            "WHERE run_id = 'RUN-20260102-000000-0001'"
        )
        con.commit()
        con.close()

        res = store.verify_audit_chain()
        assert res["ok"] is False
        assert any(
            e["run_id"] == "RUN-20260102-000000-0001" and e["reason"] == "row_hash_mismatch"
            for e in res["errors"]
        )

        # Also check tampering with prev_hash on row 3
        con = sqlite3.connect(db_path)
        con.execute(
            "UPDATE runs SET prev_hash = '0000bad' WHERE run_id = 'RUN-20260103-000000-0002'"
        )
        con.commit()
        con.close()
        res2 = store.verify_audit_chain()
        assert res2["ok"] is False
        assert any(
            e["run_id"] == "RUN-20260103-000000-0002" and e["reason"] == "prev_hash_mismatch"
            for e in res2["errors"]
        )
    finally:
        store.DB_PATH = old_db


def test_restart_persistence_across_all_new_tables(tmp_path):
    """Rows in all 8 new tables must survive a fresh SQLite connection (T-8)."""
    db_path = tmp_path / "restart.db"
    old_db = store.DB_PATH
    store.DB_PATH = db_path
    try:
        mem = AgentMemory("Forecasting Agent")
        ep = Episode(
            run_id="RUN-TEST-1",
            agent="Forecasting Agent",
            policy_version="v1",
            observation={"plant_key": "steel"},
            options=[{"name": "xgb"}],
            decision={"chosen": {"name": "xgb"}},
            confidence=0.9,
        )
        mem.save_episode(ep)
        mem.remember_fact("steel", "peak_hour", 18, confidence=0.95)
        save_reward(RewardRecord(episode_id=ep.episode_id, reward=-0.05, components={"nmae": 0.05}))
        PolicyStore().get_active("Forecasting Agent", default_params={"alpha": 0.5})
        bus = InMemoryMessageBus(persist=True)
        bus.publish(
            Message(
                run_id="RUN-TEST-1",
                sender="Forecasting Agent",
                receivers=["Optimization Agent"],
                msg_type=MessageType.INFORM,
                payload={"wape": 4.2},
            )
        )
        record_outcome("RUN-TEST-1", "2018-11-01", [100.0] * 24, 250.0, 400.0, {"clipped": 0})
        record_feedback("RUN-TEST-1", "engineer", "APPROVED", "ok", {"flexible_pct": 20.0}, simulated=False)
        store.save_experiment("EXP-1", "phase1_smoke", {"days": 30}, 42, utc_now(), utc_now(), "outputs/exp1")
    finally:
        store.DB_PATH = old_db

    # Fresh connection as after server restart
    con = sqlite3.connect(db_path)
    for tbl in (
        "agent_episodes",
        "agent_rewards",
        "agent_policies",
        "agent_messages",
        "agent_memory_facts",
        "outcomes",
        "feedback",
        "experiments",
    ):
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        assert n == 1, f"Expected 1 row in {tbl} after restart, found {n}"
    con.close()

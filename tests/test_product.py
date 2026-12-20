"""Release acceptance tests for the Energy Scheduling Assistant product (roadmap checklist).

Each test runs the real orchestrator on a real sample dataset with a throw-away database.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.product import forecast as F
from src.product import pipeline as P
from src.product import report as R
from src.product import scheduler as S
from src.product import store
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"
MAP = {"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"}
DAY = "2018-11-01"


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.db"
    old = store.DB_PATH
    store.DB_PATH = path
    yield path
    store.DB_PATH = old


@pytest.fixture(scope="module")
def base_run(db):
    if not STEEL.exists():
        pytest.skip("sample data missing (python scripts/build_samples.py)")
    return P.run(P.Request(raw=pd.read_csv(STEEL), mapping=MAP, dataset_name="steel", forecast_day=DAY))


def test_valid_upload_runs_all_nine_agents(base_run):
    assert base_run["status"] == "COMPLETED"
    assert [s["status"] for s in base_run["steps"]] == ["SUCCESS"] * 9
    assert all(s["started_utc"] and s["finished_utc"] for s in base_run["steps"])
    run = store.get_run(base_run["run_id"])
    assert run["approval_status"] == "AWAITING_REVIEW"
    assert len(store.get_steps(base_run["run_id"])) == 9


def test_malformed_csv_fails_cleanly(db):
    bad = pd.DataFrame({"when": ["not a date", "x"], "kwh": [1, 2]})
    res = P.run(P.Request(raw=bad, mapping={"time_col": "when", "load_col": "kwh", "unit": "kWh"}, dataset_name="bad"))
    st = {s["agent"]: s["status"] for s in res["steps"]}
    assert res["status"] == "FAILED" and st["Data Agent"] == "FAILED"
    assert all(st[a] == "SKIPPED" for a in ("Feature Agent", "Forecasting Agent", "Optimization Agent",
                                            "Carbon Accounting Agent", "Constraint Safety Agent"))
    assert store.get_run(res["run_id"])["approval_status"] == "NOT_RELEASED"


def test_failed_agent_blocks_dependents(db):
    res = P.run(P.Request(raw=pd.read_csv(STEEL), mapping=MAP, dataset_name="steel", forecast_day=DAY,
                          fail_agent="Forecasting Agent"))
    st = {s["agent"]: s["status"] for s in res["steps"]}
    assert st["Forecasting Agent"] == "FAILED"
    assert st["Optimization Agent"] == st["Carbon Accounting Agent"] == st["Constraint Safety Agent"] == "SKIPPED"
    assert st["Audit Log Agent"] == "SUCCESS"            # the failure itself is recorded
    assert "result" not in store.get_run(res["run_id"])["payload"]


def test_exports_match_run_id(base_run):
    run = store.get_run(base_run["run_id"])
    rec = json.loads(R.build_json(run))
    assert rec["run_id"] == run["run_id"]
    csv = pd.read_csv(pd.io.common.BytesIO(R.build_csv(run)))
    assert (csv["run_id"] == run["run_id"]).all() and len(csv) == 24
    assert R.build_pdf(run)[:4] == b"%PDF"


def test_changing_flexibility_re_solves(base_run):
    cfg = store.get_run(base_run["run_id"])["payload"]["config"]
    a = P.revise(base_run["run_id"], {**cfg, "flexible_pct": 10.0})
    b = P.revise(base_run["run_id"], {**cfg, "flexible_pct": 30.0})
    xa = np.array(store.get_run(a["run_id"])["payload"]["result"]["x"])
    xb = np.array(store.get_run(b["run_id"])["payload"]["result"]["x"])
    assert not np.allclose(xa, xb)
    sa = store.get_run(a["run_id"])["payload"]["accounting"]["cost_savings_usd"]
    sb = store.get_run(b["run_id"])["payload"]["accounting"]["cost_savings_usd"]
    assert sb >= sa - 1e-6                               # more flexibility never saves less


def test_zero_flexibility_returns_baseline(base_run):
    cfg = store.get_run(base_run["run_id"])["payload"]["config"]
    res = P.revise(base_run["run_id"], {**cfg, "flexible_pct": 0.0, "batch_movable": False, "energy_tolerance_pct": 0.0})
    p = store.get_run(res["run_id"])["payload"]
    assert res["status"] == "COMPLETED"
    assert np.allclose(p["result"]["x"], p["signals"]["X0"], atol=1e-3)


def test_energy_and_cost_reconcile(base_run):
    p = store.get_run(base_run["run_id"])["payload"]
    acc, cfg = p["accounting"], p["config"]
    assert acc["reconciled"]
    h = store.frame(p["hourly"])
    assert abs((h["optimized_kwh"] * h["price_usd_kwh"]).sum() - acc["optimized_cost_usd"]) < 1e-6
    assert abs((h["optimized_kwh"] * h["carbon_g_kwh"]).sum() / 1000 - acc["optimized_co2_kg"]) < 1e-6
    assert abs(acc["energy_change_pct"]) <= cfg["energy_tolerance_pct"] + 1e-6
    assert abs(acc["cost_from_shifting_usd"] + acc["cost_from_less_energy_usd"] - acc["cost_savings_usd"]) < 1e-9


def test_infeasible_limits_block_approval(base_run):
    cfg = store.get_run(base_run["run_id"])["payload"]["config"]
    res = P.revise(base_run["run_id"], {**cfg, "min_load_kwh": 1200.0, "max_load_kwh": 1000.0}, source="safety-test")
    run = store.get_run(res["run_id"])
    assert res["status"] == "BLOCKED" and run["approval_status"] == "NOT_RELEASED"
    assert "accounting" not in run["payload"]


def test_every_check_passes_and_batch_completes(base_run):
    ck = store.frame(store.get_run(base_run["run_id"])["payload"]["checks"])
    applied = ck[ck.status != "N/A"]
    assert (applied.status == "PASS").all() and "batch_completion" in set(applied.constraint)


def test_unavailable_hours_respected(base_run):
    cfg = store.get_run(base_run["run_id"])["payload"]["config"]
    res = P.revise(base_run["run_id"], {**cfg, "unavailable_hours": list(range(0, 8))})
    p = store.get_run(res["run_id"])["payload"]
    y, N, b = (np.array(p["result"][k]) for k in ("y", "y", "b"))
    N = np.array(p["signals"]["N"])
    assert (y[:8] <= N[:8] + 1e-6).all() and np.allclose(b[:8], 0)


def test_records_survive_restart(base_run, db):
    import sqlite3
    con = sqlite3.connect(db)                             # a fresh connection, as after a restart
    n = con.execute("SELECT COUNT(*) FROM runs WHERE run_id=?", (base_run["run_id"],)).fetchone()[0]
    con.close()
    assert n == 1


def test_forecast_uses_no_information_from_the_forecast_day(db):
    from src.product import validation as V
    raw = pd.read_csv(STEEL)
    rep = V.validate(raw, "timestamp", "load_kwh", "kWh")
    ds, _ = V.assemble(rep["hourly"])
    day = pd.Timestamp(DAY)
    a = F.run(ds, day, False)["forecast"]["forecast_kwh"].values
    ds2 = ds.copy()
    ds2.loc[ds2["timestamp"].dt.normalize() == day, C.TARGET_COL] *= 7.0   # tamper with the day being forecast
    b = F.run(ds2, day, False)["forecast"]["forecast_kwh"].values
    assert np.allclose(a, b)


def test_precheck_catches_impossible_configurations():
    cfg = S.FacilityConfig(min_load_kwh=1200, max_load_kwh=1000, peak_cap_kwh=900, batch_duration_h=6,
                           batch_earliest_start=1, batch_latest_finish=4, batch_power_kw=10)
    msgs = " ".join(S.precheck(cfg))
    assert "above the maximum" in msgs and "below the minimum" in msgs and "window" in msgs

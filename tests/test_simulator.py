"""Closed-loop simulator tests: reproducibility, T-5 learning, leakage, isolation, and CLI (AG-4, T-3, T-5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents_core import simulate as SIM
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"


def test_simulated_engineer_config_disclosure():
    cfg = SIM.load_engineer_config()
    assert cfg["simulated"] is True
    assert "SIMULATED" in cfg["disclosure"].upper()
    eng = SIM.SimulatedEngineer.from_config()
    assert eng.simulated is True
    assert eng.max_flexible_pct == 20.0
    # Aggressive flexibility rejected cleanly
    p_hi, _ = eng.approval_probability(30.0, "balanced", False, 25.0, 5.0)
    p_ok, _ = eng.approval_probability(20.0, "balanced", False, 15.0, 5.0)
    assert p_ok > 0.8 and p_hi < 0.2


def test_simulator_same_seed_reproducible(tmp_path):
    """Extra b: Same seed must give identical learning curves and summary metrics."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")

    r1 = SIM.run_simulation(
        plant="steel",
        days=8,
        warmup_days=60,
        seed=7,
        db_path=tmp_path / "run1.db",
        save_artifacts=False,
    )
    r2 = SIM.run_simulation(
        plant="steel",
        days=8,
        warmup_days=60,
        seed=7,
        db_path=tmp_path / "run2.db",
        save_artifacts=False,
    )
    a1, a2 = r1["summary"]["adaptive"], r2["summary"]["adaptive"]
    assert a1["mean_wape_pct"] == a2["mean_wape_pct"]
    assert a1["cov80_pct"] == a2["cov80_pct"]
    assert a1["calibrated_promise_mae_usd"] == a2["calibrated_promise_mae_usd"]
    assert a1["approval_rate_pct"] == a2["approval_rate_pct"]
    assert a1["cumulative_regret"] == a2["cumulative_regret"]
    assert a1["final_weights"] == a2["final_weights"]
    assert list(r1["daily"]["chosen_arm"]) == list(r2["daily"]["chosen_arm"])


def test_simulator_seeded_30day_learning_and_isolation(tmp_path):
    """T-5 & Q4e: 30-day seeded simulation updates all 3 learning policies in an isolated DB."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")

    op_db = C.ROOT / "data" / "app" / "energy_assistant.db"
    op_mtime_before = op_db.stat().st_mtime if op_db.exists() else None

    sim_db = tmp_path / "sim30.db"
    res = SIM.run_simulation(
        plant="steel",
        days=30,
        warmup_days=60,
        seed=1,
        db_path=sim_db,
        save_artifacts=False,
    )
    sm = res["summary"]
    a = sm["adaptive"]

    # Operational DB untouched (Q4e)
    if op_mtime_before is not None:
        assert op_db.stat().st_mtime == op_mtime_before

    # Every learning agent updated its policy version beyond v1
    for ag_name in ("Forecasting Agent", "Accountability Agent", "Preference Learning Agent"):
        assert a["final_policy_versions"][ag_name] != "v1"

    # Conformal 80% coverage near nominal (within +-5 points)
    assert abs(a["cov80_pct"] - 80.0) <= 5.0
    # Calibrated promise error beats raw promise error
    assert a["calibrated_promise_mae_usd"] < a["raw_promise_mae_usd"]
    # Preference bandit approval rate improves or matches in 2nd half and beats or matches baseline
    assert a["approval_second_half_pct"] >= a["approval_first_half_pct"]
    assert a["cumulative_regret"] <= sm["baseline"]["cumulative_regret"]


def test_simulator_zero_leakage_day_d(tmp_path):
    """T-3: Tampering with day D's actual load must not change day D's forecast, arm, or promise."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")

    raw = pd.read_csv(STEEL)
    r_clean = SIM.run_simulation(
        plant="steel",
        days=5,
        warmup_days=60,
        seed=1,
        db_path=tmp_path / "clean.db",
        raw_df=raw,
        save_artifacts=False,
    )
    day5 = r_clean["daily"].iloc[-1]["date"]

    raw_tampered = raw.copy()
    ts = pd.to_datetime(raw_tampered["timestamp"])
    raw_tampered.loc[ts.dt.strftime("%Y-%m-%d") == day5, "load_kwh"] *= 7.0

    r_tamp = SIM.run_simulation(
        plant="steel",
        days=5,
        warmup_days=60,
        seed=1,
        db_path=tmp_path / "tampered.db",
        raw_df=raw_tampered,
        save_artifacts=False,
    )
    # Day 5 decision-time outputs (forecast via MAE check? No, actual changed! Check arm & raw promised saving!)
    row_c = r_clean["daily"].iloc[-1]
    row_t = r_tamp["daily"].iloc[-1]
    assert row_c["chosen_arm"] == row_t["chosen_arm"]
    assert abs(float(row_c["adapt_raw_promised_usd"]) - float(row_t["adapt_raw_promised_usd"])) <= 1e-6
    assert abs(float(row_c["adapt_calibrated_promised_usd"]) - float(row_t["adapt_calibrated_promised_usd"])) <= 1e-6


def test_simulator_cli_output(capsys, tmp_path, monkeypatch):
    """Extra b: CLI entrypoint runs cleanly and prints the Adaptive vs Fixed Phase 1 summary table."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")

    orig_run = SIM.run_simulation

    def _wrapped(**kwargs):
        kwargs["db_path"] = tmp_path / "cli.db"
        return orig_run(**kwargs)

    monkeypatch.setattr(SIM, "run_simulation", _wrapped)
    rc = SIM.main(["--plant", "steel", "--days", "5", "--seed", "1", "--no-save"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Fixed Phase 1" in out
    assert "Adaptive Agents" in out
    assert "SIMULATED" in out

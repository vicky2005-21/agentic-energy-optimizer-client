"""Unit & benchmark tests for RL Scheduling Agent (Sec 7.5, GR-2, GR-5, GR-6, T-2, T-3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.agents_core.agents.rl_agent import (
    EnergyShiftEnv,
    RLSchedulingAgent,
    benchmark_schedulers,
    project_to_feasible_set,
    rollout_raw_rl,
    solve_rule_of_thumb,
    train_tabular_q,
)
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.simulate import make_isolated_connect
from src.agents_core.types import Observation
from src.product import scheduler as S
from src.product import validation as V
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"


def _synthetic_day(seed: int = 0) -> tuple[S.FacilityConfig, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    hrs = np.arange(24)
    load = 120.0 + 40.0 * np.sin(2.0 * np.pi * (hrs - 6) / 24.0) + rng.normal(0.0, 3.0, 24)
    load = np.clip(load, 40.0, None)
    price = 0.06 + 0.05 * np.sin(2.0 * np.pi * (hrs - 14) / 24.0)
    carbon = 340.0 + 110.0 * np.cos(2.0 * np.pi * (hrs - 3) / 24.0)
    cfg = S.FacilityConfig(
        mode="balanced",
        flexible_pct=20.0,
        energy_tolerance_pct=2.0,
        min_load_kwh=30.0,
        max_load_kwh=220.0,
        peak_cap_kwh=200.0,
        ramp_kwh=90.0,
        batch_enabled=True,
        batch_movable=True,
        batch_power_kw=25.0,
        batch_duration_h=3,
        batch_usual_start=18,
    )
    return cfg, load, price, carbon


def test_env_step_reset_and_reproducible_q_learning():
    """EnergyShiftEnv runs 24 steps cleanly; train_tabular_q is 100% deterministic with fixed seed (GR-5)."""
    train_days = [_synthetic_day(i) for i in range(5)]
    cfg, load, price, carbon = train_days[0]
    env = EnergyShiftEnv(cfg, load, price, carbon)
    st = env.reset()
    assert len(st) == 4
    total_r = 0.0
    for h in range(24):
        st, r, done, info = env.step(2)
        total_r += r
        assert "y_h" in info and "x_h" in info
        assert done == (h == 23)
    assert np.isfinite(total_r)

    q1 = train_tabular_q(train_days, n_episodes=60, seed=7)
    q2 = train_tabular_q(train_days, n_episodes=60, seed=7)
    assert q1 == q2 and len(q1) >= 10


def test_qp_projection_enforces_deterministic_safety_on_unsafe_raw_rl():
    """GR-2: An intentionally unsafe raw RL vector is projected onto the exact feasible set and passes safety_check."""
    cfg, load, price, carbon = _synthetic_day(11)
    s = S.day_signals(cfg, load, price, carbon)

    # Deliberately unsafe raw RL vector: breaks peak_cap, min_load, ramp, and energy balance!
    unsafe_raw_y = np.where(np.arange(24) % 2 == 0, 400.0, 2.0)
    raw_res = {"status": "OPTIMAL", "y": unsafe_raw_y, "b": s["B0"], "x": unsafe_raw_y + s["B0"]}
    raw_ck = S.safety_check(cfg, s, raw_res)
    assert not (raw_ck[raw_ck.status != "N/A"].status == "PASS").all()

    proj = project_to_feasible_set(cfg, s, unsafe_raw_y)
    assert proj["status"] == "OPTIMAL"
    proj_ck = S.safety_check(cfg, s, proj)
    applied = proj_ck[proj_ck.status != "N/A"]
    assert (applied.status == "PASS").all()

    # Fixed batch overlapping unavailable hour must be BLOCKED (never released)
    cfg_bad = S.FacilityConfig(
        min_load_kwh=10.0,
        max_load_kwh=300.0,
        peak_cap_kwh=300.0,
        ramp_kwh=200.0,
        batch_enabled=True,
        batch_movable=False,
        batch_power_kw=30.0,
        batch_duration_h=3,
        batch_usual_start=18,
        unavailable_hours=[19],
    )
    s_bad = S.day_signals(cfg_bad, load, price, carbon)
    assert project_to_feasible_set(cfg_bad, s_bad, s_bad["N"])["status"] == "BLOCKED"


def test_rl_agent_decide_act_reward_learn(tmp_path):
    """T-2: RLSchedulingAgent decide(), act(), reward(), learn() lifecycle with isolated policy store."""
    conn = make_isolated_connect(tmp_path / "rl.db")
    agent = RLSchedulingAgent(connect_fn=conn)
    bus = InMemoryMessageBus(persist=True, connect_fn=conn)
    cfg, load, price, carbon = _synthetic_day(3)

    obs = Observation(run_id="RUN-RL-1", agent=agent.name, context={"plant_key": "steel", "q_states": 0})
    dec = agent.decide(obs)
    assert dec.chosen.name == "tabular_q_with_qp_safety_projection"
    assert dec.safety_bounds["qp_projection_mandatory"] is True

    ctx = {
        "run_id": "RUN-RL-1",
        "cfg": cfg,
        "load": load,
        "price": price,
        "carbon": carbon,
        "round": 1,
    }
    res = agent.act(dec, ctx, bus=bus)
    assert res.status == "SUCCESS"
    assert "rl_proposal" in ctx and ctx["rl_proposal"]["projected_status"] == "OPTIMAL"
    assert len(res.messages) == 1

    # Reward and policy learning
    rec_ok = agent.reward({"episode_id": "EP-RL-1"}, {"realised_cost_savings_usd": 8.5, "limits_ok": True})
    rec_pen = agent.reward({"episode_id": "EP-RL-2"}, {"realised_cost_savings_usd": 8.5, "limits_ok": False})
    assert rec_ok is not None and rec_pen is not None
    assert rec_ok.reward == 8.5 and rec_pen.reward == 8.5 - 25.0

    upd = agent.learn([{"rl_day_tuple": _synthetic_day(i)} for i in range(4)])
    assert upd is not None
    assert len(upd.new_params["q_table"]) > 0
    assert upd.new_params["episodes_trained"] >= 80


def test_benchmark_schedulers_on_real_steel_days():
    """Sec 7.5 & T-3: Compare LP/MILP vs Raw RL vs RL+QP+Safety vs Rule of Thumb on strictly unseen real days."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")
    rep = V.validate(pd.read_csv(STEEL), "timestamp", "load_kwh", "kWh")
    ds, _ = V.assemble(rep["hourly"])
    days = sorted(ds["timestamp"].dt.normalize().unique())

    def _to_tuple(day_ts: pd.Timestamp) -> tuple[S.FacilityConfig, np.ndarray, np.ndarray, np.ndarray]:
        sub = ds[ds["timestamp"].dt.normalize() == day_ts]
        hist = ds[ds["timestamp"] < day_ts]
        lim = sub.iloc[0][["min_load_kwh", "max_load_kwh", "peak_cap_kwh", "ramp_limit_kwh"]].to_dict()
        cfg = S.default_config(hist[C.TARGET_COL].tail(24 * 28).values, lim)
        return (
            cfg,
            sub[C.TARGET_COL].values.astype(float),
            sub["electricity_price_usd_kwh"].values.astype(float),
            sub["carbon_intensity_gco2_kwh"].values.astype(float),
        )

    # Strictly train on earlier days (< test start, GR-6)
    train_days = [_to_tuple(d) for d in days[40:55] if len(ds[ds["timestamp"].dt.normalize() == d]) == 24]
    test_days = [_to_tuple(d) for d in days[60:66] if len(ds[ds["timestamp"].dt.normalize() == d]) == 24]
    rows = benchmark_schedulers(train_days, test_days, n_episodes=80, seed=42)
    by_method = {r["method"]: r for r in rows}

    assert set(by_method) == {
        "LP / MILP (exact)",
        "Tabular RL (raw, unchecked)",
        "Tabular RL + QP projection + Safety",
        "Rule of thumb (evening -> night)",
    }
    assert by_method["LP / MILP (exact)"]["hard_limits_pass_pct"] == 100.0
    assert by_method["Tabular RL + QP projection + Safety"]["hard_limits_pass_pct"] == 100.0
    assert by_method["Rule of thumb (evening -> night)"]["hard_limits_pass_pct"] == 100.0
    assert by_method["LP / MILP (exact)"]["median_runtime_ms"] > 0.0
    # Exact LP/MILP should achieve at least as much saving as projected tabular RL on average
    assert by_method["LP / MILP (exact)"]["mean_cost_saving_usd"] >= by_method["Tabular RL + QP projection + Safety"]["mean_cost_saving_usd"] - 1e-3

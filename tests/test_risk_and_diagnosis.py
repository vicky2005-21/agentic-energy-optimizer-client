"""Focused tests for Risk & Uncertainty Agent (7.2), Safety Risk Monitor (6.6), and Diagnosis Agent (7.6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents_core.agents.diagnosis_agent import DiagnosisAgent, propose_minimal_fixes
from src.agents_core.agents.risk_agent import (
    RiskUncertaintyAgent,
    generate_scenarios,
    price_of_robustness_curve,
    solve_robust,
)
from src.agents_core.agents.safety_agent import SafetyAgent, extract_risk_features
from src.agents_core.simulate import _derive_warmup_limits_and_calendar, load_plant_series, make_isolated_connect
from src.agents_core.types import Observation
from src.product import scheduler as S
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"


def test_risk_agent_fixes_phase2_low_load_real_day_limit_failures():
    """C3 & Fix (a): Conformal lower-tail batch guard keeps real-day limits on failed low-load weekend days."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")

    _, raw = load_plant_series("steel")
    udays = sorted(raw["timestamp"].dt.normalize().unique())
    fday = pd.Timestamp(udays[60])
    lim, _, cap = _derive_warmup_limits_and_calendar(raw, fday)
    raw[C.TARGET_COL] = raw[C.TARGET_COL].clip(upper=cap)
    warm_mean = float(raw.loc[raw["timestamp"] < fday, C.TARGET_COL].mean())
    cfg = S.default_config(np.full(24, warm_mean), lim)

    # Test on the exact weekend days where over-predicted evening load caused nominal batch moves to fail
    problem_days = ["2018-03-10", "2018-03-18", "2018-03-25", "2018-03-31", "2018-04-22", "2018-05-12", "2018-05-26"]
    nom_ok = 0
    rob_ok = 0
    for dstr in problem_days:
        d = raw[raw["timestamp"].dt.normalize() == pd.Timestamp(dstr)]
        actual = d[C.TARGET_COL].values
        price = d["electricity_price_usd_kwh"].values
        carbon = d["carbon_intensity_gco2_kwh"].values
        # Simulate an over-predicted point forecast (like early XGBoost/ensemble on low-load weekends)
        # with realistic conformal 80%/95% intervals spanning down toward low weekend load
        fc_over = np.maximum(actual * 1.45, 45.0)
        lo80 = np.clip(fc_over * 0.45, 0.0, None)
        hi80 = fc_over * 1.55
        sc = generate_scenarios(fc_over, lo80, hi80, price, carbon, n_scenarios=20, seed=42)

        s_fc = S.day_signals(cfg, fc_over, price, carbon)
        r_nom = solve_robust(cfg, fc_over, price, carbon, sc, risk_level=0.0)
        r_rob = solve_robust(cfg, fc_over, price, carbon, sc, risk_level=0.75)

        m_nom = S.apply_to_actual(cfg, s_fc, r_nom, actual, price, carbon) if r_nom["status"] == "OPTIMAL" else None
        m_rob = S.apply_to_actual(cfg, s_fc, r_rob, actual, price, carbon) if r_rob["status"] == "OPTIMAL" else None
        if m_nom and m_nom["limits_ok"]:
            nom_ok += 1
        if m_rob and m_rob["limits_ok"]:
            rob_ok += 1

    assert rob_ok > nom_ok
    assert rob_ok == len(problem_days)


def test_risk_agent_decide_reward_learn_and_por_curve(tmp_path):
    """T-2: RiskUncertaintyAgent UCB bandit learns higher risk level when nominal plans suffer limit penalties."""
    conn = make_isolated_connect(tmp_path / "risk.db")
    agent = RiskUncertaintyAgent(connect_fn=conn)

    # Train on episodes where rho=0.0 suffers limit failure (-15 reward) while rho=0.75 achieves +5 reward
    episodes = []
    for i in range(10):
        rho = 0.0 if i % 2 == 0 else 0.75
        ep = {
            "episode_id": f"EP-R-{i}",
            "observation": {"plant_key": "steel"},
            "outputs": {"risk_level": rho},
        }
        outcome = {
            "realised_cost_savings_usd": 6.0 if rho == 0.0 else 5.0,
            "correction_count": 1.0 if rho == 0.0 else 0.0,
            "near_miss_count": 1.0 if rho == 0.0 else 0.0,
            "limits_ok": rho != 0.0,
            "source": "simulated",
        }
        rec = agent.reward(ep, outcome)
        assert rec is not None
        ep["reward"] = rec.reward
        ep["reward_components"] = rec.components
        episodes.append(ep)

    upd = agent.learn(episodes)
    assert upd is not None and upd.new_version == "v2"
    assert agent.memory.facts("preferred_risk_level", plant_key="steel") == pytest.approx(0.75)

    # Price-of-robustness curve runs cleanly
    hrs = np.arange(24)
    load = 100.0 + 30.0 * np.sin(2 * np.pi * hrs / 24)
    price = 0.08 + 0.04 * np.sin(2 * np.pi * (hrs - 14) / 24)
    carbon = 350.0 + 100.0 * np.cos(2 * np.pi * hrs / 24)
    cfg = S.FacilityConfig(min_load_kwh=15.0, max_load_kwh=200.0, peak_cap_kwh=180.0, ramp_kwh=80.0, batch_power_kw=20.0)
    sc = generate_scenarios(load, load * 0.8, load * 1.2, price, carbon, n_scenarios=10, seed=1)
    curve = price_of_robustness_curve(cfg, load, price, carbon, sc)
    assert len(curve) == 5
    assert all(row["status"] == "OPTIMAL" for row in curve)


def test_safety_risk_monitor_reward_and_learn(tmp_path):
    """T-2 & Sec 6.6: Advisory risk monitor updates logistic weights while preserving deterministic_gate=True."""
    conn = make_isolated_connect(tmp_path / "saf_mon.db")
    agent = SafetyAgent(connect_fn=conn)

    # Positive stress examples have high uncertainty + low-load batch move; negative examples are calm
    hi_feats = [1.0, 1.0, 0.8, 1.0, 0.5]
    lo_feats = [1.0, 0.0, 0.1, 0.0, 0.25]
    episodes = []
    for i in range(12):
        stressed = i % 2 == 0
        feats = hi_feats if stressed else lo_feats
        ep = {
            "episode_id": f"EP-S-{i}",
            "outputs": {"warning_issued": stressed, "risk_features": feats},
        }
        rec = agent.reward(ep, {"limit_stressed_on_real_day": stressed, "source": "simulated"})
        assert rec is not None and rec.reward == 1.0
        ep["reward"] = rec.reward
        ep["reward_components"] = rec.components
        episodes.append(ep)

    upd = agent.learn(episodes)
    assert upd is not None and upd.new_params["deterministic_gate"] is True
    _, p_hi = agent.predict_risk_level(hi_feats)
    _, p_lo = agent.predict_risk_level(lo_feats)
    assert p_hi > p_lo


def test_diagnosis_agent_top_suggestion_fixes_every_infeasible_config(tmp_path):
    """Sec 7.6 acceptance: For every infeasible test configuration, top suggestion makes the plan feasible."""
    hrs = np.arange(24)
    load = 120.0 + 35.0 * np.sin(2 * np.pi * hrs / 24)
    price = 0.08 + 0.04 * np.sin(2 * np.pi * (hrs - 14) / 24)
    carbon = 350.0 + 100.0 * np.cos(2 * np.pi * hrs / 24)

    base = S.FacilityConfig(
        min_load_kwh=40.0,
        max_load_kwh=220.0,
        peak_cap_kwh=200.0,
        ramp_kwh=80.0,
        batch_enabled=True,
        batch_movable=True,
        batch_power_kw=20.0,
        batch_duration_h=3,
    )
    infeasible_cases = [
        ("min_above_max", S.FacilityConfig.from_dict({**base.to_dict(), "min_load_kwh": 260.0, "max_load_kwh": 200.0})),
        ("peak_below_min", S.FacilityConfig.from_dict({**base.to_dict(), "peak_cap_kwh": 20.0})),
        ("batch_window_too_short", S.FacilityConfig.from_dict({**base.to_dict(), "batch_duration_h": 6, "batch_earliest_start": 2, "batch_latest_finish": 5})),
        ("load_exceeds_peak_cap", S.FacilityConfig.from_dict({**base.to_dict(), "peak_cap_kwh": 90.0, "max_load_kwh": 90.0, "flexible_pct": 0.0})),
        ("unavailable_blocks_batch", S.FacilityConfig.from_dict({**base.to_dict(), "unavailable_hours": list(range(24))})),
    ]

    for name, bad_cfg in infeasible_cases:
        s_bad = S.day_signals(bad_cfg, load, price, carbon)
        assert S.solve(bad_cfg, s_bad)["status"] == "BLOCKED", f"{name} should be infeasible"
        fixes = propose_minimal_fixes(bad_cfg, load, price, carbon)
        assert len(fixes) >= 1, f"No fix proposed for {name}"
        top_cfg = S.FacilityConfig.from_dict(fixes[0]["config"])
        s_fix = S.day_signals(top_cfg, load, price, carbon)
        res_fix = S.solve(top_cfg, s_fix)
        assert res_fix["status"] == "OPTIMAL", f"Top fix for {name} was not OPTIMAL"
        ck = S.safety_check(top_cfg, s_fix, res_fix)
        assert (ck[ck.status != "N/A"].status == "PASS").all(), f"Top fix for {name} failed safety_check"

    # Also test DiagnosisAgent decide / reward / learn acceptability updates
    conn = make_isolated_connect(tmp_path / "diag.db")
    agent = DiagnosisAgent(connect_fn=conn)
    obs = Observation(run_id="R1", agent=agent.name, context={"blocked": True})
    assert agent.decide(obs).chosen.name == "slack_lp_minimal_relaxation"
    ep = {"episode_id": "EP-DG-1", "outputs": {"top_fix_type": "peak_cap_kwh"}}
    rec = agent.reward(ep, {"diagnosis_fix_accepted": True, "source": "simulated"})
    assert rec is not None and rec.reward == 1.0
    ep["reward"] = rec.reward
    ep["reward_components"] = rec.components
    upd = agent.learn([ep])
    assert upd is not None and upd.new_params["acceptability"]["peak_cap_kwh"] > upd.old_params["acceptability"]["peak_cap_kwh"]


def test_extended_pipeline_runs_all_20_phase5_agents(tmp_path):
    """End-to-end check that pipeline.run(enable_extended_agents=True) executes all 20 Phase 1–5 agents."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")
    from src.product import pipeline as P
    from src.product import store

    old_db = store.DB_PATH
    store.DB_PATH = tmp_path / "ext20.db"
    try:
        res = P.run(
            P.Request(
                raw=pd.read_csv(STEEL),
                mapping={"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"},
                dataset_name="steel",
                forecast_day="2018-11-01",
                enable_extended_agents=True,
            )
        )
        run = store.get_run(res["run_id"])
        eps = store.get_episodes(run_id=res["run_id"])
        msgs = store.get_messages(run_id=res["run_id"])
    finally:
        store.DB_PATH = old_db

    assert res["status"] == "COMPLETED"
    assert len(res["steps"]) == 20
    assert len(eps) == 20
    assert len(msgs) >= 20
    p = run["payload"]
    assert "market_signals" in p
    assert "risk_analysis" in p and p["risk_analysis"]["n_scenarios"] == 20
    assert "negotiation" in p and p["negotiation"]["vetoed"] is False
    assert "safety_risk_monitor" in p and p["safety_risk_monitor"]["advisory_only"] is True
    assert "data_quality" in p and p["data_quality"]["quality_score"] > 0
    assert "drift_health" in p
    assert "rl_proposal" in p and p["rl_proposal"]["projected_status"] == "OPTIMAL"

"""Focused unit, leakage, and acceptance tests for Phase 4 agents (6.1, 6.2, 6.7, 6.8, 6.9, 7.8)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.agents_core.agents.audit_memory_agent import AuditMemoryAgent, score_run_anomaly
from src.agents_core.agents.data_quality_agent import (
    REPAIR_METHODS,
    DataQualityAgent,
    compute_quality_score,
    detect_anomalies_isolation_forest,
    repair_gaps,
)
from src.agents_core.agents.drift_monitor_agent import (
    DriftHealthMonitorAgent,
    compute_psi,
    compute_system_health,
    detect_residual_concept_drift,
)
from src.agents_core.agents.feature_agent import (
    FEATURE_SETS,
    FeatureEngineeringAgent,
    build_candidate_features,
    select_best_feature_set_for_plant,
)
from src.agents_core.agents.insight_agent import DEFAULT_CARD_ORDER, InsightAgent
from src.agents_core.agents.report_agent import ReportAgent
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.simulate import load_plant_series, make_isolated_connect
from src.agents_core.types import Episode, MessageType, Observation
from src.product import pipeline as P
from src.product import report as R
from src.product import store
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"


def test_data_quality_repair_methods_iforest_and_bandit(tmp_path):
    """Sec 6.1: All 3 gap-repair methods, Isolation Forest, quality score, and bandit adaptation."""
    idx = pd.date_range("2020-01-01", periods=24 * 14, freq="h")
    vals = np.asarray(100.0 + 30.0 * np.sin(2 * np.pi * idx.hour / 24), dtype=float).copy()
    vals[50] = 900.0  # clear anomaly
    s = pd.Series(vals, index=idx, name=C.TARGET_COL)
    s.iloc[100:106] = np.nan

    for m in REPAIR_METHODS:
        repaired, log = repair_gaps(s, method=m)
        assert repaired.isna().sum() == 0
        assert log["repaired_hours"] == 6 and log["method"] == m

    df_h = pd.DataFrame({C.TARGET_COL: repair_gaps(s, "neighbour_interpolation")[0]})
    ifo = detect_anomalies_isolation_forest(df_h, contamination=0.02)
    assert ifo["anomaly_count"] >= 1
    assert 0.0 <= compute_quality_score([{"status": "PASS"}, {"status": "WARN"}], ifo["anomaly_pct"]) <= 100.0
    assert compute_quality_score([{"status": "FAIL"}], 0.0) == 0.0

    # Bandit shifts repair choice from neighbour_interpolation to weekday_hour_profile
    conn = make_isolated_connect(tmp_path / "dq.db")
    agent = DataQualityAgent(connect_fn=conn)
    episodes = []
    for i in range(9):
        m = REPAIR_METHODS[i % 3]
        rep_mae = 8.0 if m == "weekday_hour_profile" else 25.0
        ep = {"episode_id": f"EP-DQ-{i}", "observation": {"plant_key": "steel"}, "outputs": {"repair_method": m}}
        rec = agent.reward(ep, {"repaired_hours_mae": rep_mae, "clean_hours_mae": 10.0, "source": "simulated"})
        assert rec is not None
        ep["reward"] = rec.reward
        ep["reward_components"] = rec.components
        episodes.append(ep)
    upd = agent.learn(episodes)
    assert upd is not None and upd.new_version == "v2"
    obs = Observation(run_id="R1", agent=agent.name, summary={"dataset_name": "steel"})
    assert agent.decide(obs).chosen.name == "weekday_hour_profile"
    assert agent.memory.facts("best_repair_method", plant_key="steel") == "weekday_hour_profile"


def test_feature_candidate_library_zero_leakage_and_plant_differentiation(tmp_path):
    """Sec 6.2 & T-3: Every candidate feature is strictly >=24h old; plants select different feature sets."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")

    _, ds_steel = load_plant_series("steel")
    ds_steel["planned_shutdown"] = 0
    day = pd.Timestamp("2018-11-01")

    f_clean = build_candidate_features(ds_steel)
    ds_tamp = ds_steel.copy()
    mask = ds_tamp["timestamp"].dt.normalize() == day
    ds_tamp.loc[mask, C.TARGET_COL] *= 7.0
    ds_tamp.loc[mask, "electricity_price_usd_kwh"] *= 5.0
    f_tamp = build_candidate_features(ds_tamp)

    all_cols = sorted({c for cols in FEATURE_SETS.values() for c in cols})
    c_day = f_clean[f_clean["timestamp"].dt.normalize() == day][all_cols].values
    t_day = f_tamp[f_tamp["timestamp"].dt.normalize() == day][all_cols].values
    assert np.allclose(c_day, t_day, equal_nan=True, atol=1e-9)

    # Across real sample plants, verify feature selection picks sets with holdout evidence and differs across plants
    chosen_sets = {}
    for slug, fdate in (("steel", "2018-11-01"), ("cement_1", "2019-08-15"), ("paper", "2019-08-15"), ("forge_1", "2019-08-15")):
        _, ds_p = load_plant_series(slug)
        ds_p["planned_shutdown"] = 0
        sel = select_best_feature_set_for_plant(ds_p, pd.Timestamp(fdate))
        assert len(sel["scores"]) == 4
        chosen_sets[slug] = sel["selected"]
    assert len(set(chosen_sets.values())) >= 2, f"Expected >=2 distinct sets across plants, got {chosen_sets}"

    # Verify FeatureEngineeringAgent bandit learn() updates policy
    conn = make_isolated_connect(tmp_path / "fe.db")
    agent = FeatureEngineeringAgent(connect_fn=conn)
    ep = {"episode_id": "EP-FE-1", "observation": {"plant_key": "cement_1"}, "outputs": {"feature_set": "extended_lags"}}
    rec = agent.reward(ep, {"holdout_wape_pct": 8.5, "source": "actual"})
    assert rec is not None and rec.reward == pytest.approx(-0.085)
    ep["reward"] = rec.reward
    ep["reward_components"] = rec.components
    upd = agent.learn([ep])
    assert upd is not None and upd.new_version == "v2"


def test_audit_anomaly_memory_queries_and_learn(tmp_path):
    """Sec 6.7: Anomaly scoring, shared memory queries, and threshold learning."""
    conn = make_isolated_connect(tmp_path / "aud.db")
    agent = AuditMemoryAgent(connect_fn=conn)

    s_ok, _ = score_run_anomaly({"status": "COMPLETED", "wape_pct": 10.0, "cost_savings_pct": 5.0, "warning_count": 0}, [])
    s_bad, reasons = score_run_anomaly({"status": "FAILED", "wape_pct": 60.0, "warning_count": 4}, [{"wape_pct": 10.0}] * 5)
    assert s_bad > s_ok and s_bad >= 0.65 and len(reasons) >= 2

    # Shared memory query works for other agents
    agent.memory.save_episode(
        Episode(
            run_id="R1",
            agent=agent.name,
            policy_version="v1",
            observation={"plant_key": "steel"},
            options=[],
            decision={},
            confidence=0.9,
        )
    )
    q = agent.query_agent_memory(agent.name, plant_key="steel", k=5)
    assert len(q["episodes"]) == 1

    # False alarm raises threshold
    ep = {"episode_id": "EP-AU-1"}
    rec = agent.reward(ep, {"audit_flagged": True, "engineer_confirmed_flag": False, "source": "actual"})
    assert rec is not None and rec.reward == -0.5
    ep["reward"] = rec.reward
    ep["reward_components"] = rec.components
    upd = agent.learn([ep])
    assert upd is not None and upd.new_params["anomaly_threshold"] > upd.old_params["anomaly_threshold"]


def test_insight_agent_adapts_card_order_and_restores_fixed(tmp_path):
    """Sec 6.8: Card order adapts from reviewer rewards and restores default with one setting."""
    conn = make_isolated_connect(tmp_path / "ins.db")
    agent = InsightAgent(connect_fn=conn)

    episodes = []
    for i in range(8):
        ep = {"episode_id": f"EP-IN-{i}"}
        rec = agent.reward(
            ep,
            {
                "reviewer_decision_made": True,
                "outcome_agreed": True,
                "review_time_penalty": 0.05,
                "cards_opened": ["constraint_safety", "forecast_accuracy"],
                "source": "simulated",
            },
        )
        ep["reward"] = rec.reward
        ep["reward_components"] = rec.components
        episodes.append(ep)
    upd = agent.learn(episodes)
    assert upd is not None
    obs = Observation(run_id="R1", agent=agent.name, context={"status": "COMPLETED"})
    adapted_order = agent.decide(obs).chosen.params["card_order"]
    assert adapted_order[0] in ("constraint_safety", "forecast_accuracy")
    assert adapted_order != DEFAULT_CARD_ORDER

    # One setting restores fixed default order immediately
    agent.set_fixed_order(True)
    restored_order = agent.decide(obs).chosen.params["card_order"]
    assert restored_order == DEFAULT_CARD_ORDER


def test_report_variants_and_role_learning(tmp_path):
    """Sec 6.9: Executive 1-page PDF and hash-verified Audit Pack match run_id; ReportAgent learns role prefs."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")
    old_db = store.DB_PATH
    store.DB_PATH = tmp_path / "rep_var.db"
    try:
        res = P.run(
            P.Request(
                raw=pd.read_csv(STEEL),
                mapping={"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"},
                dataset_name="steel",
                forecast_day="2018-11-01",
            )
        )
        run = store.get_run(res["run_id"])
        exec_pdf = R.build_executive_pdf(run)
        assert exec_pdf[:4] == b"%PDF" and len(exec_pdf) > 500

        pack = json.loads(R.build_audit_pack(run))
        assert pack["report_variant"] == "audit_pack"
        assert pack["run_id"] == run["run_id"]
        assert pack["hash_chain"]["row_hash"] == run["row_hash"]
        assert pack["hash_chain"]["chain_verification"]["ok"] is True
        assert len(pack["agent_episodes"]) == 9
        assert len(pack["agent_messages"]) >= 9

        # Role-preference learning
        agent = ReportAgent()
        assert agent.decide(Observation(run_id="R1", agent=agent.name, context={"user_role": "executive"})).chosen.name == "executive"
        assert agent.decide(Observation(run_id="R1", agent=agent.name, context={"user_role": "auditor"})).chosen.name == "audit_pack"
        ep = {"episode_id": "EP-RP-1", "outputs": {"variant": "engineering", "user_role": "engineer"}}
        rec = agent.reward(ep, {"report_downloaded": True, "report_regenerated_other_variant": False})
        ep["reward"] = rec.reward
        ep["reward_components"] = rec.components
        upd = agent.learn([ep])
        assert upd is not None and upd.new_version == "v2"
    finally:
        store.DB_PATH = old_db


def test_drift_monitor_detects_injected_drift_within_7_days(tmp_path):
    """Sec 7.8 acceptance: Injected data & concept drift detected within <= 7 simulated days."""
    conn = make_isolated_connect(tmp_path / "drift.db")
    bus = InMemoryMessageBus(persist=True, connect_fn=conn)
    agent = DriftHealthMonitorAgent(connect_fn=conn)

    rng = np.random.default_rng(42)
    ref_load = 100.0 + 15.0 * rng.standard_normal(24 * 30)
    # Stable check -> PSI low
    assert compute_psi(ref_load, 100.0 + 15.0 * rng.standard_normal(24 * 7)) < 0.15

    # Inject +40% load shift starting at day 0 -> check detection day within 1..7 days
    detected_day = None
    for day_i in range(1, 8):
        recent = np.concatenate([ref_load[-(24 * (7 - day_i)) :] if day_i < 7 else np.array([]), 140.0 + 15.0 * rng.standard_normal(24 * day_i)])
        psi = compute_psi(ref_load, recent)
        if psi >= 0.25:
            detected_day = day_i
            break
    assert detected_day is not None and detected_day <= 7

    # Concept drift check on residuals + full agent WARN emission
    cdrift = detect_residual_concept_drift([5.0] * 14, [11.0] * 3)
    assert cdrift["drift"] is True and cdrift["ratio"] > 2.0

    idx = pd.date_range("2020-01-01", periods=24 * 37, freq="h")
    shifted_series = np.concatenate([ref_load, 145.0 + 15.0 * rng.standard_normal(24 * 7)])
    ds_shift = pd.DataFrame({"timestamp": idx, C.TARGET_COL: shifted_series})
    ctx = {
        "req": P.Request(raw=pd.DataFrame(), mapping={}, dataset_name="steel", forecast_day="2020-02-07"),
        "run_id": "RUN-DRIFT-1",
        "day": pd.Timestamp("2020-02-07"),
        "ds": ds_shift,
        "reference_residuals": [5.0] * 14,
        "recent_residuals": [12.0] * 4,
        "round": 1,
    }
    res, _ = agent.execute_step(bus=bus, ctx=ctx)
    assert res.data["trigger_retrain"] is True
    warns = bus.history("RUN-DRIFT-1", msg_type=MessageType.WARN)
    assert len(warns) == 1 and warns[0].payload["action"] == "trigger_retrain"

    health = compute_system_health(connect_fn=conn)
    assert "median_solve_ms" in health and "failure_rate_pct" in health

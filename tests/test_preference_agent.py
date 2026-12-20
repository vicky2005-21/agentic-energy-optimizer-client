"""Focused unit & leakage tests for PreferenceLearningAgent (Sec 7.4, T-2, T-3, AG-1.5)."""
from __future__ import annotations

import pytest

from src.agents_core.agents.preference_agent import (
    DEFAULT_ARMS,
    SAFETY_MAX_ENERGY_TOL_PCT,
    SAFETY_MAX_FLEX_PCT,
    PreferenceLearningAgent,
    build_context_vector,
)
from src.agents_core.simulate import make_isolated_connect
from src.agents_core.types import Observation


def test_preference_decide_respects_safety_envelope_and_exploration_flag(tmp_path):
    """AG-1.5: Every proposed arm stays within safety bounds; early rounds are flagged exploratory."""
    conn = make_isolated_connect(tmp_path / "pref_dec.db")
    agent = PreferenceLearningAgent(connect_fn=conn)

    summary = {
        "plant_key": "steel",
        "forecast_date": "2018-11-01",
        "is_weekend": 0,
        "month": 11,
        "forecast_uncertainty_ratio": 0.18,
        "price_spread_norm": 0.45,
    }
    summary["context_vector"] = build_context_vector(summary)
    obs = Observation(run_id="R1", agent=agent.name, summary=summary)
    dec = agent.decide(obs)

    assert len(dec.options) == len(DEFAULT_ARMS)
    for opt in dec.options:
        assert 0.0 <= opt.params["flexible_pct"] <= SAFETY_MAX_FLEX_PCT
        assert 0.0 <= opt.params["energy_tolerance_pct"] <= SAFETY_MAX_ENERGY_TOL_PCT
    assert dec.exploratory is True
    assert "bounded exploratory" in agent.explain(dec)


def test_preference_reward_approve_reject_and_bonus(tmp_path):
    conn = make_isolated_connect(tmp_path / "pref_rew.db")
    agent = PreferenceLearningAgent(connect_fn=conn)

    ep = {"episode_id": "EP-P1"}
    r_app = agent.reward(ep, {"approved": True, "realised_cost_savings_pct": 5.0, "source": "simulated"})
    assert r_app is not None and r_app.reward > 1.0
    assert r_app.components["approval"] == 1.0

    r_rej = agent.reward(ep, {"approved": False, "realised_cost_savings_pct": 5.0, "source": "simulated"})
    assert r_rej is not None and r_rej.reward == pytest.approx(0.0, abs=1e-9)

    assert agent.reward(ep, {}) is None


def test_preference_learn_converges_to_contextual_preferences(tmp_path):
    """LinUCB learns distinct weekday ('standard_cost') vs weekend ('standard_carbon') preferences."""
    conn = make_isolated_connect(tmp_path / "pref_learn.db")
    agent = PreferenceLearningAgent(connect_fn=conn)

    # Train deterministically over 36 contextual episodes (18 weekday, 18 weekend)
    for i in range(36):
        is_wknd = i % 2
        summary = {
            "plant_key": "steel",
            "forecast_date": f"2018-09-{1 + (i % 28):02d}",
            "is_weekend": is_wknd,
            "month": 9,
            "forecast_uncertainty_ratio": 0.15,
            "price_spread_norm": 0.40,
        }
        summary["context_vector"] = build_context_vector(summary)
        obs = Observation(run_id=f"R-{i}", agent=agent.name, summary=summary)
        dec = agent.decide(obs)
        chosen = dec.chosen.name

        # Synthetic ground truth: prefers standard_carbon on weekends, standard_cost on weekdays
        approved = (is_wknd == 1 and chosen == "standard_carbon") or (is_wknd == 0 and chosen == "standard_cost")
        ep_dict = {
            "episode_id": f"EP-PREF-{i}",
            "forecast_date": summary["forecast_date"],
            "observation": summary,
            "decision": dec.to_dict(),
        }
        rec = agent.reward(ep_dict, {"approved": approved, "realised_cost_savings_pct": 4.0 if approved else 0.0})
        ep_dict["reward"] = rec.reward
        ep_dict["reward_components"] = rec.components
        upd = agent.learn([ep_dict])
        assert upd is not None

    # After learning, evaluate greedy / low-uncertainty predictions on weekday vs weekend
    wkday_obs = Observation(
        run_id="EVAL-WD",
        agent=agent.name,
        summary={
            "plant_key": "steel",
            "is_weekend": 0,
            "month": 10,
            "forecast_uncertainty_ratio": 0.15,
            "price_spread_norm": 0.40,
            "context_vector": build_context_vector({"is_weekend": 0, "month": 10, "forecast_uncertainty_ratio": 0.15, "price_spread_norm": 0.40}),
        },
    )
    wknd_obs = Observation(
        run_id="EVAL-WE",
        agent=agent.name,
        summary={
            "plant_key": "steel",
            "is_weekend": 1,
            "month": 10,
            "forecast_uncertainty_ratio": 0.15,
            "price_spread_norm": 0.40,
            "context_vector": build_context_vector({"is_weekend": 1, "month": 10, "forecast_uncertainty_ratio": 0.15, "price_spread_norm": 0.40}),
        },
    )
    assert agent.decide(wkday_obs).chosen.name == "standard_cost"
    assert agent.decide(wknd_obs).chosen.name == "standard_carbon"
    assert agent.memory.facts("top_preferred_arm", plant_key="steel") in ("standard_cost", "standard_carbon")


def test_preference_context_no_leakage(tmp_path):
    """T-3: Context vector depends only on day-ahead features, never day-D actual load."""
    c1 = build_context_vector({"is_weekend": 0, "month": 11, "forecast_uncertainty_ratio": 0.2, "price_spread_norm": 0.5})
    c2 = build_context_vector(
        {"is_weekend": 0, "month": 11, "forecast_uncertainty_ratio": 0.2, "price_spread_norm": 0.5, "actual_load": [99999.0] * 24}
    )
    assert c1 == c2

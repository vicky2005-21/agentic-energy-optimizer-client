"""Focused unit & leakage tests for AccountabilityAgent (Sec 6.5, T-2, T-3)."""
from __future__ import annotations

import numpy as np
import pytest

from src.agents_core.agents.accountability_agent import AccountabilityAgent
from src.agents_core.simulate import make_isolated_connect
from src.agents_core.types import Episode, Observation


def test_accountability_decide_warns_when_trust_low(tmp_path):
    conn = make_isolated_connect(tmp_path / "acc_dec.db")
    agent = AccountabilityAgent(connect_fn=conn)
    pol = agent.refresh_policy()
    agent.policy_store.commit_update(
        agent.name,
        {**pol.params, "trust_factor": 0.55, "n_samples": 10},
        {"reason": "test_low_trust"},
        default_params=agent.default_policy_params(),
    )
    agent._cached_policy = None

    obs = Observation(
        run_id="R1",
        agent=agent.name,
        context={"uncertainty_ratio": 0.20, "is_weekend": 0},
        summary={"forecast_uncertainty_ratio": 0.20},
    )
    dec = agent.decide(obs)
    assert dec.chosen.name == "calibrated_accounting_with_warning"
    assert dec.chosen.params["warn_unreliable"] is True


def test_accountability_reward_formula(tmp_path):
    conn = make_isolated_connect(tmp_path / "acc_rew.db")
    agent = AccountabilityAgent(connect_fn=conn)

    ep = {
        "episode_id": "EP-A1",
        "outputs": {
            "promised_cost_savings_usd": 50.0,
            "calibrated_cost_savings_usd": 35.0,
            "baseline_cost_usd": 1000.0,
        },
    }
    rec = agent.reward(ep, {"realised_cost_savings_usd": 30.0, "baseline_cost_usd": 1000.0, "source": "simulated"})
    assert rec is not None
    assert rec.reward == pytest.approx(-5.0 / 1000.0, abs=1e-9)
    assert rec.components["raw_promise_gap_usd"] == pytest.approx(20.0, abs=1e-9)
    assert agent.reward(ep, {}) is None


def test_accountability_learn_calibrates_biased_promises(tmp_path):
    """When realised savings are systematically 60% of raw promises, calibrated error < raw error."""
    conn = make_isolated_connect(tmp_path / "acc_learn.db")
    agent = AccountabilityAgent(connect_fn=conn)

    raw_errors = []
    cal_errors = []
    rng = np.random.default_rng(42)

    for i in range(25):
        promised = float(20.0 + 15.0 * (i % 4))
        unc = 0.20
        wknd = int(i % 7 >= 5)
        realised = 0.60 * promised + float(rng.normal(0.0, 0.5))

        cal_pred, lo, hi = agent.predict_calibrated(promised, unc, wknd)
        assert lo <= hi
        raw_errors.append(abs(realised - promised))
        cal_errors.append(abs(realised - cal_pred))

        ep_id = f"EP-CAL-{i}"
        ep_dict = {
            "episode_id": ep_id,
            "forecast_date": f"2018-10-{1 + i:02d}",
            "observation": {"plant_key": "steel", "is_weekend": wknd, "forecast_uncertainty_ratio": unc},
            "outputs": {
                "promised_cost_savings_usd": promised,
                "calibrated_cost_savings_usd": cal_pred,
                "baseline_cost_usd": 1000.0,
                "forecast_uncertainty_ratio": unc,
                "is_weekend": wknd,
            },
        }
        r = agent.reward(ep_dict, {"realised_cost_savings_usd": realised, "baseline_cost_usd": 1000.0})
        ep_dict["reward"] = r.reward
        ep_dict["reward_components"] = r.components
        upd = agent.learn([ep_dict])
        assert upd is not None

    # After warm-up (last 15 days), calibrated error must beat raw error decisively
    assert np.mean(cal_errors[10:]) < np.mean(raw_errors[10:]) * 0.5
    pol = agent.refresh_policy()
    assert 0.50 <= pol.params["trust_factor"] <= 0.70
    assert agent.memory.facts("promise_trust_factor", plant_key="steel") == pytest.approx(
        pol.params["trust_factor"], abs=1e-4
    )


def test_accountability_memory_recall_no_leakage(tmp_path):
    """T-3: Episodic recall for day D never retrieves outcomes from day >= D."""
    conn = make_isolated_connect(tmp_path / "acc_leak.db")
    agent = AccountabilityAgent(connect_fn=conn)

    for day in ("2018-10-30", "2018-11-01", "2018-11-02"):
        agent.memory.save_episode(
            Episode(
                run_id=f"RUN-{day}",
                agent=agent.name,
                policy_version="v1",
                observation={"plant_key": "steel", "forecast_date": day, "is_weekend": 0},
                options=[],
                decision={"chosen": {"name": "calibrated_accounting"}},
                confidence=0.9,
            )
        )
    recalled = agent.memory.recall(similar_to={"plant_key": "steel"}, k=5, before_date="2018-11-01")
    assert [r["forecast_date"] for r in recalled] == ["2018-10-30"]

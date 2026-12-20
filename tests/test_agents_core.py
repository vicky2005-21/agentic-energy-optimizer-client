"""Unit tests for agents_core primitives, anti-leakage memory, policies, and all 9 ported agents (T-2, T-3, Q4c)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from src.agents_core.agents import CORE_LEGACY_NAMES, build_default_registry
from src.agents_core.base import BaseAgent
from src.agents_core.bus import InMemoryMessageBus, MessageBus
from src.agents_core.memory import AgentMemory
from src.agents_core.orchestrator import AdaptiveOrchestrator
from src.agents_core.policy import PolicyStore
from src.agents_core.rewards import run_learning_cycle, score_run_episodes
from src.agents_core.types import (
    ActionResult,
    Decision,
    Episode,
    Observation,
    Option,
    PolicyUpdate,
    RewardRecord,
)
from src.product import scheduler as S
from src.product import store


@pytest.fixture()
def isolated_db(tmp_path):
    old = store.DB_PATH
    store.DB_PATH = tmp_path / "core_unit.db"
    yield store.DB_PATH
    store.DB_PATH = old


def test_honest_agent_cards_phase5(isolated_db):
    """Q4c: Honest AgentCards in Phase 5 (20 registered agents; 14 learning + deterministic Safety core)."""
    from src.agents_core.agents import build_extended_registry

    core = build_default_registry()
    core_cards = core.cards()
    assert len(core_cards) == 9
    assert sorted(c.name for c in core_cards if c.learns) == [
        "Accountability Agent",
        "Audit & Memory Agent",
        "Data Quality Agent",
        "Feature Engineering Agent",
        "Forecasting Agent",
        "Insight Agent",
        "Report Agent",
        "Safety Agent",
    ]

    ext = build_extended_registry()
    ext_cards = ext.cards()
    assert len(ext_cards) == 20
    assert sorted(c.name for c in ext_cards if c.learns) == [
        "Accountability Agent",
        "Audit & Memory Agent",
        "Data Quality Agent",
        "Diagnosis Agent",
        "Feature Engineering Agent",
        "Forecasting Agent",
        "Insight Agent",
        "Market Signal Agent",
        "Mediator Agent",
        "Preference Learning Agent",
        "RL Scheduling Agent",
        "Report Agent",
        "Risk & Uncertainty Agent",
        "Safety Agent",
    ]
    copilot = next(c for c in ext_cards if c.name == "Copilot Agent")
    assert copilot.learns is False
    safety = next(c for c in ext_cards if c.name == "Safety Agent")
    assert safety.safety_deterministic is True
    for card in ext_cards:
        assert card.role and card.inputs and card.outputs and card.reward_spec
        assert card.uses_memory is True
        assert card.name in ext and card.legacy_name in ext


def test_policy_store_versioning_and_rollback(isolated_db):
    """AG-1.3 & GR-5: versioned policy commits with parent links, evidence, and rollback."""
    ps = PolicyStore()
    v1 = ps.get_active("Forecasting Agent", default_params={"weight_xgb": 1.0})
    assert v1.version == "v1" and v1.active is True and v1.parent_version is None

    upd2 = ps.commit_update("Forecasting Agent", {"weight_xgb": 0.7, "weight_rf": 0.3}, {"wape_delta": -0.4})
    assert upd2.old_version == "v1" and upd2.new_version == "v2"

    upd3 = ps.commit_update("Forecasting Agent", {"weight_xgb": 0.6, "weight_rf": 0.4}, {"wape_delta": -0.2})
    assert upd3.old_version == "v2" and upd3.new_version == "v3"
    assert ps.get_active("Forecasting Agent").version == "v3"

    restored = ps.rollback("Forecasting Agent", "v1")
    assert restored.version == "v1" and restored.params == {"weight_xgb": 1.0}
    assert ps.get_active("Forecasting Agent").version == "v1"

    hist = ps.history("Forecasting Agent")
    assert [p.version for p in hist] == ["v1", "v2", "v3"]
    assert [p.active for p in hist] == [True, False, False]

    with pytest.raises(KeyError):
        ps.rollback("Forecasting Agent", "v999")


def test_memory_recall_similarity_and_no_leakage(isolated_db):
    """AG-1.4 & GR-6: episodic recall ranks similar contexts highest and NEVER returns dates >= before_date."""
    mem = AgentMemory("Forecasting Agent")
    rows = [
        ("RUN-1", "2018-10-25", "steel", 0, 10),
        ("RUN-2", "2018-10-28", "cement", 1, 10),
        ("RUN-3", "2018-10-30", "steel", 0, 10),
        ("RUN-4", "2018-11-01", "steel", 0, 11),  # day D itself — must be excluded!
        ("RUN-5", "2018-11-03", "steel", 0, 11),  # future day — must be excluded!
    ]
    for run_id, fdate, plant, wknd, month in rows:
        mem.save_episode(
            Episode(
                run_id=run_id,
                agent="Forecasting Agent",
                policy_version="v1",
                observation={
                    "plant_key": plant,
                    "forecast_date": fdate,
                    "is_weekend": wknd,
                    "month": month,
                },
                options=[{"name": "xgb"}],
                decision={"chosen": {"name": "xgb"}},
                confidence=0.85,
            )
        )

    recalled = mem.recall(
        similar_to={"plant_key": "steel", "is_weekend": 0, "month": 10},
        k=5,
        before_date="2018-11-01",
    )
    recalled_dates = [r["forecast_date"] for r in recalled]
    assert all(d < "2018-11-01" for d in recalled_dates)
    assert "2018-11-01" not in recalled_dates and "2018-11-03" not in recalled_dates
    assert len(recalled) == 3
    # Steel weekday episodes rank ahead of cement weekend episode
    assert recalled[0]["observation"]["plant_key"] == "steel"
    assert recalled[-1]["observation"]["plant_key"] == "cement"

    # Semantic facts API
    mem.remember_fact("steel", "max_preferred_flex_pct", 25.0, confidence=0.9)
    assert mem.facts("max_preferred_flex_pct", plant_key="steel") == 25.0
    assert mem.facts(plant_key="steel") == {"max_preferred_flex_pct": 25.0}
    assert mem.facts("missing_key", plant_key="steel") is None
    assert len(mem.list_facts(plant_key="steel")) == 1


def test_every_ported_agent_decide_reward_learn_explain(isolated_db):
    """T-2: deterministic unit tests for decide(), reward(), learn(), and explain() across all 9 agents."""
    reg = build_default_registry()

    # Shared deterministic outcome fixture covering every agent's reward inputs
    full_outcome = {
        "source": "simulated",
        "repaired_hours_mae": 12.0,
        "clean_hours_mae": 10.0,
        "holdout_wape_pct": 6.5,
        "actual_load": [100.0] * 24,
        "realised_cost_savings_usd": 40.0,
        "realised_co2_avoided_kg": 100.0,
        "baseline_cost_usd": 1000.0,
        "rejected": False,
        "blocked": False,
        "risk_warning_issued": True,
        "limit_stressed_on_real_day": True,
        "audit_flagged": True,
        "engineer_confirmed_flag": True,
        "reviewer_decision_made": True,
        "outcome_agreed": True,
        "review_time_penalty": 0.1,
        "report_downloaded": True,
        "report_regenerated_other_variant": False,
    }

    cfg = S.FacilityConfig(mode="balanced", flexible_pct=20.0)
    obs_by_agent = {
        "Data Quality Agent": Observation(run_id="R1", agent="Data Quality Agent", summary={"dataset_name": "steel"}),
        "Feature Engineering Agent": Observation(run_id="R1", agent="Feature Engineering Agent", summary={"forecast_date": "2018-11-01"}),
        "Forecasting Agent": Observation(run_id="R1", agent="Forecasting Agent", summary={"forecast_date": "2018-11-01"}),
        "Optimization Agent": Observation(run_id="R1", agent="Optimization Agent", context={"cfg": cfg}, summary={"mode": "balanced"}),
        "Accountability Agent": Observation(run_id="R1", agent="Accountability Agent", context={"actual_known": True}),
        "Safety Agent": Observation(run_id="R1", agent="Safety Agent", context={"opt_status": "OPTIMAL"}),
        "Audit & Memory Agent": Observation(run_id="R1", agent="Audit & Memory Agent", context={"status": "COMPLETED"}),
        "Insight Agent": Observation(run_id="R1", agent="Insight Agent", context={"status": "COMPLETED"}),
        "Report Agent": Observation(run_id="R1", agent="Report Agent", context={"run_id": "R1", "status": "COMPLETED"}),
    }

    episode_outputs = {
        "Forecasting Agent": {
            "forecast_kwh": [95.0] * 24,
            "lower_kwh": [90.0] * 24,
            "upper_kwh": [110.0] * 24,
        },
        "Optimization Agent": {"status": "OPTIMAL"},
        "Accountability Agent": {"calibrated_cost_savings_usd": 50.0, "baseline_cost_usd": 1000.0},
    }

    # Save one synthetic episode per agent and verify decide/explain/reward/learn
    for agent in reg.all():
        obs = obs_by_agent[agent.name]
        dec = agent.decide(obs)
        assert dec.chosen.name and len(dec.options) >= 1 and 0.0 <= dec.confidence <= 1.0
        txt = agent.explain(dec)
        assert agent.name in txt and dec.chosen.name in txt

        ep = Episode(
            run_id="RUN-UNIT-1",
            agent=agent.name,
            policy_version=agent.policy.version,
            observation=obs.summary,
            options=[o.to_dict() for o in dec.options],
            decision=dec.to_dict(),
            confidence=dec.confidence,
            outputs=episode_outputs.get(agent.name, {}),
        )
        agent.memory.save_episode(ep)

        # Missing outcome returns None cleanly (except blocked check)
        assert agent.reward({"episode_id": ep.episode_id, "outputs": {}}, {}) is None

    # Score all 9 episodes via the delayed reward engine
    records = score_run_episodes("RUN-UNIT-1", full_outcome, reg.all())
    assert len(records) == 9
    by_agent = {}
    ep_df = store.get_episodes(run_id="RUN-UNIT-1").set_index("episode_id")
    for rec in records:
        by_agent[ep_df.loc[rec.episode_id, "agent"]] = rec.reward

    assert abs(by_agent["Data Quality Agent"] - (-0.2)) < 1e-6
    assert abs(by_agent["Feature Engineering Agent"] - (-0.065)) < 1e-6
    assert abs(by_agent["Forecasting Agent"] - (-0.05 + 0.075)) < 1e-6  # -5/100 + 0.1*(1 - |1.0-0.8|/0.8)
    assert abs(by_agent["Optimization Agent"] - (40.0 + 0.05 * 100.0)) < 1e-6
    assert abs(by_agent["Accountability Agent"] - (-10.0 / 1000.0)) < 1e-6
    assert abs(by_agent["Safety Agent"] - 1.0) < 1e-6
    assert abs(by_agent["Audit & Memory Agent"] - 1.0) < 1e-6
    assert abs(by_agent["Insight Agent"] - 1.9) < 1e-6
    assert abs(by_agent["Report Agent"] - 1.0) < 1e-6

    # Blocked optimization episode gets exactly 0.0 reward (Sec 6.4)
    opt_agent = reg.get("Optimization Agent")
    blocked_rec = opt_agent.reward({"episode_id": "EP-BLK", "outputs": {"status": "BLOCKED"}}, full_outcome)
    assert blocked_rec is not None and blocked_rec.reward == 0.0

    # All upgraded core learning agents update policies cleanly (Optimization remains non-learning LP core)
    updates = run_learning_cycle(reg.all())
    assert {u.agent for u in updates}.issubset(
        {
            "Data Quality Agent",
            "Feature Engineering Agent",
            "Forecasting Agent",
            "Accountability Agent",
            "Safety Agent",
            "Audit & Memory Agent",
            "Insight Agent",
            "Report Agent",
        }
    )


def test_extended_agents_toggle_preserves_nine_steps(isolated_db):
    """Q2: enable_extended_agents=False keeps 9-row steps; True exposes extended agents."""

    class _ExtraAgent(BaseAgent):
        name = "Auxiliary Test Agent"
        legacy_name = "Auxiliary Test Agent"
        depends_on = []
        role = "Extra agent for Q2 visibility check"

        def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
            return Observation(run_id=ctx["run_id"], agent=self.name)

        def decide(self, obs: Observation) -> Decision:
            opt = Option(name="noop")
            return Decision(chosen=opt, options=[opt], confidence=1.0, reason="Noop", exploratory=True)

        def act(
            self,
            decision: Decision,
            ctx: dict[str, Any],
            bus: MessageBus | None = None,
            progress: Callable[[str], None] | None = None,
        ) -> ActionResult:
            return ActionResult(status="SUCCESS", outputs="ok")

        def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
            return None

        def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
            return None

    reg = build_default_registry()
    extra = _ExtraAgent()
    reg.register(extra)

    o_compat = AdaptiveOrchestrator(
        reg, bus=InMemoryMessageBus(persist=True), enable_extended_agents=False, core_legacy_names=CORE_LEGACY_NAMES
    )
    assert len(o_compat.steps) == 9

    o_ext = AdaptiveOrchestrator(
        reg, bus=InMemoryMessageBus(persist=True), enable_extended_agents=True, core_legacy_names=CORE_LEGACY_NAMES
    )
    assert len(o_ext.steps) == 10
    o_ext.ctx["run_id"] = "RUN-EXPLORE-1"
    o_ext.run_agent(extra)
    eps = store.get_episodes(run_id="RUN-EXPLORE-1", agent="Auxiliary Test Agent")
    assert len(eps) == 1 and int(eps.iloc[0]["exploratory"]) == 1

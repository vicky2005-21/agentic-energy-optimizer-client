"""Delayed outcome ingestion, reward scoring, and policy learning cycle (AG-1.2, AG-1.3)."""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

from src.agents_core.base import BaseAgent
from src.agents_core.types import PolicyUpdate, RewardRecord, new_id, utc_now


def _connect(connect_fn: Callable[[], Any] | None = None):
    if connect_fn is not None:
        return connect_fn()
    from src.product import store

    return store.connect()


def record_outcome(
    run_id: str,
    forecast_date: str | None,
    actual_load: list[float] | Any,
    realised_cost: float | None,
    realised_co2: float | None,
    corrections: dict[str, Any] | list[Any] | None = None,
    source: str = "actual",
    connect_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Persist the realised day outcome into `outcomes` (Sec 12)."""
    from src.product import store

    recorded = utc_now()
    with _connect(connect_fn) as con:
        con.execute(
            "INSERT OR REPLACE INTO outcomes "
            "(run_id, forecast_date, actual_load_json, realised_cost, realised_co2, corrections, source, recorded_utc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                forecast_date,
                store._j(list(actual_load) if actual_load is not None else []),
                float(realised_cost) if realised_cost is not None else None,
                float(realised_co2) if realised_co2 is not None else None,
                store._j(corrections if corrections is not None else {}),
                source,
                recorded,
            ),
        )
    return {
        "run_id": run_id,
        "forecast_date": forecast_date,
        "actual_load": list(actual_load) if actual_load is not None else [],
        "realised_cost": realised_cost,
        "realised_co2": realised_co2,
        "corrections": corrections or {},
        "source": source,
        "recorded_utc": recorded,
    }


def record_feedback(
    run_id: str,
    reviewer: str,
    decision: str,
    reason: str = "",
    settings: dict[str, Any] | None = None,
    simulated: bool = False,
    connect_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Persist an engineer (or clearly tagged simulated) decision into `feedback`."""
    from src.product import store

    fid = new_id("FB")
    created = utc_now()
    with _connect(connect_fn) as con:
        con.execute(
            "INSERT INTO feedback "
            "(feedback_id, run_id, reviewer, decision, reason, settings_json, simulated, created_utc) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (
                fid,
                run_id,
                reviewer,
                decision,
                reason,
                store._j(settings or {}),
                int(bool(simulated)),
                created,
            ),
        )
    return {
        "feedback_id": fid,
        "run_id": run_id,
        "reviewer": reviewer,
        "decision": decision,
        "reason": reason,
        "settings": settings or {},
        "simulated": bool(simulated),
        "created_utc": created,
    }


def save_reward(record: RewardRecord, connect_fn: Callable[[], Any] | None = None) -> None:
    """Persist one delayed reward record into `agent_rewards` (AG-1.2)."""
    from src.product import store

    with _connect(connect_fn) as con:
        con.execute(
            "INSERT OR REPLACE INTO agent_rewards "
            "(episode_id, reward, components_json, outcome_source, computed_utc) "
            "VALUES (?,?,?,?,?)",
            (
                record.episode_id,
                float(record.reward),
                store._j(record.components),
                record.outcome_source,
                record.computed_utc,
            ),
        )


def load_run_episodes(run_id: str, connect_fn: Callable[[], Any] | None = None) -> list[dict[str, Any]]:
    """Load all persisted episodes belonging to `run_id`."""
    with _connect(connect_fn) as con:
        rows = con.execute(
            "SELECT episode_id, run_id, agent, policy_version, observation_json, options_json, "
            "decision_json, confidence, exploratory, outputs_json, created_utc "
            "FROM agent_episodes WHERE run_id = ? ORDER BY created_utc ASC",
            (run_id,),
        ).fetchall()
    return [
        {
            "episode_id": r["episode_id"],
            "run_id": r["run_id"],
            "agent": r["agent"],
            "policy_version": r["policy_version"],
            "observation": json.loads(r["observation_json"] or "{}"),
            "options": json.loads(r["options_json"] or "[]"),
            "decision": json.loads(r["decision_json"] or "{}"),
            "confidence": float(r["confidence"]),
            "exploratory": bool(r["exploratory"]),
            "outputs": json.loads(r["outputs_json"] or "{}"),
            "created_utc": r["created_utc"],
        }
        for r in rows
    ]


def score_run_episodes(
    run_id: str,
    outcome: dict[str, Any],
    agents: Iterable[BaseAgent],
    connect_fn: Callable[[], Any] | None = None,
) -> list[RewardRecord]:
    """Compute and store delayed rewards for every agent episode in `run_id` (AG-1.2)."""
    agent_map: dict[str, BaseAgent] = {}
    for a in agents:
        agent_map[a.name] = a
        if a.legacy_name:
            agent_map[a.legacy_name] = a

    episodes = load_run_episodes(run_id, connect_fn=connect_fn)
    saved: list[RewardRecord] = []
    for ep in episodes:
        agent = agent_map.get(ep["agent"])
        if agent is None:
            continue
        rec = agent.reward(ep, outcome)
        if rec is not None:
            save_reward(rec, connect_fn=connect_fn)
            saved.append(rec)
    return saved


def run_learning_cycle(
    agents: Iterable[BaseAgent],
    before_date: str | None = None,
    limit: int = 200,
) -> list[PolicyUpdate]:
    """Trigger `learn()` on each agent using its rewarded episodes (AG-1.3)."""
    updates: list[PolicyUpdate] = []
    for agent in agents:
        episodes = agent.memory.recall(similar_to=None, k=limit, before_date=before_date)
        rewarded = [ep for ep in episodes if ep.get("reward") is not None]
        if not rewarded:
            continue
        update = agent.learn(rewarded)
        if update is not None:
            updates.append(update)
    return updates

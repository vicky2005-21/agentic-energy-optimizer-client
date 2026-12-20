"""Episodic and semantic agent memory persisted in SQLite (AG-1.1, AG-1.4, GR-6)."""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from src.agents_core.types import Episode, utc_now


def _similarity_score(query: dict[str, Any], obs: dict[str, Any]) -> float:
    """Compute interpretable context similarity for episodic recall (AG-1.4)."""
    if not query:
        return 0.0
    score = 0.0
    weights = {
        "plant_key": 3.0,
        "dataset_name": 2.5,
        "shutdown": 1.5,
        "is_weekend": 1.5,
        "weekday": 1.0,
        "season": 1.0,
        "month": 0.75,
        "price_shape": 1.0,
        "mode": 0.5,
    }
    for key, w in weights.items():
        if key in query and key in obs and query[key] is not None and obs[key] is not None:
            if query[key] == obs[key]:
                score += w
    return score


class AgentMemory:
    """Per-agent episodic + semantic memory API backed by SQLite."""

    def __init__(self, agent: str, connect_fn: Callable[[], Any] | None = None) -> None:
        self.agent = agent
        self._connect_fn = connect_fn

    def _connect(self):
        if self._connect_fn is not None:
            return self._connect_fn()
        from src.product import store

        return store.connect()

    def save_episode(self, episode: Episode) -> None:
        """Persist one agent decision episode into `agent_episodes` (AG-1.1)."""
        from src.product import store

        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO agent_episodes "
                "(episode_id, run_id, agent, policy_version, observation_json, options_json, "
                "decision_json, confidence, exploratory, outputs_json, created_utc) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    episode.episode_id,
                    episode.run_id,
                    episode.agent,
                    episode.policy_version,
                    store._j(episode.observation),
                    store._j(episode.options),
                    store._j(episode.decision),
                    float(episode.confidence),
                    int(bool(episode.exploratory)),
                    store._j(episode.outputs),
                    episode.created_utc,
                ),
            )

    def recall(
        self,
        similar_to: dict[str, Any] | None = None,
        k: int = 5,
        before_date: str | None = None,
        exclude_run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the `k` nearest past episodes for this agent (AG-1.4).

        When `before_date` is supplied (`YYYY-MM-DD`), strictly excludes any episode
        whose run has `forecast_date >= before_date` to prevent data leakage (GR-6).
        """
        query = dict(similar_to or {})
        sql = """
            SELECT e.episode_id, e.run_id, e.agent, e.policy_version, e.observation_json,
                   e.options_json, e.decision_json, e.confidence, e.exploratory, e.outputs_json,
                   e.created_utc, r.reward, r.components_json, r.outcome_source,
                   runs.forecast_date, runs.dataset_name
            FROM agent_episodes e
            LEFT JOIN agent_rewards r ON r.episode_id = e.episode_id
            LEFT JOIN runs ON runs.run_id = e.run_id
            WHERE e.agent = ?
        """
        params: list[Any] = [self.agent]
        if exclude_run_id:
            sql += " AND e.run_id != ?"
            params.append(exclude_run_id)
        if before_date:
            sql += " AND (runs.forecast_date IS NULL OR runs.forecast_date < ?)"
            params.append(str(before_date))
        sql += " ORDER BY e.created_utc DESC LIMIT 500"

        with self._connect() as con:
            rows = con.execute(sql, params).fetchall()

        scored: list[tuple[float, str, dict[str, Any]]] = []
        for row in rows:
            obs = json.loads(row["observation_json"] or "{}")
            # Enforce before_date even if runs row was not yet committed or came from observation
            obs_date = obs.get("forecast_date") or row["forecast_date"]
            if before_date and obs_date and str(obs_date) >= str(before_date):
                continue
            sim = _similarity_score(query, obs)
            item = {
                "episode_id": row["episode_id"],
                "run_id": row["run_id"],
                "agent": row["agent"],
                "policy_version": row["policy_version"],
                "forecast_date": obs_date,
                "dataset_name": row["dataset_name"] or obs.get("dataset_name"),
                "observation": obs,
                "options": json.loads(row["options_json"] or "[]"),
                "decision": json.loads(row["decision_json"] or "{}"),
                "confidence": float(row["confidence"]),
                "exploratory": bool(row["exploratory"]),
                "outputs": json.loads(row["outputs_json"] or "{}"),
                "reward": float(row["reward"]) if row["reward"] is not None else None,
                "reward_components": json.loads(row["components_json"]) if row["components_json"] else None,
                "outcome_source": row["outcome_source"],
                "created_utc": row["created_utc"],
                "similarity": sim,
            }
            scored.append((sim, row["created_utc"], item))

        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [item for _, _, item in scored[: max(int(k), 0)]]

    def recent_episodes(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent episodes for this agent with optional rewards."""
        return self.recall(similar_to=None, k=limit)

    def remember_fact(
        self,
        plant_key: str,
        fact_key: str,
        value: Any,
        confidence: float = 1.0,
    ) -> None:
        """Store or update a semantic fact for `(agent, plant_key, fact_key)`."""
        from src.product import store

        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO agent_memory_facts "
                "(agent, plant_key, fact_key, value_json, confidence, updated_utc) "
                "VALUES (?,?,?,?,?,?)",
                (
                    self.agent,
                    str(plant_key),
                    str(fact_key),
                    store._j(value),
                    float(confidence),
                    utc_now(),
                ),
            )

    def facts(self, key: str | None = None, plant_key: str | None = None) -> Any:
        """Query semantic memory (AG-1.4).

        - `facts("max_flex", plant_key="steel")` -> stored value (or `None`).
        - `facts("max_flex")` -> most recent matching value across plants (or `None`).
        - `facts(plant_key="steel")` -> `{fact_key: value}` dict for that plant.
        - `facts()` -> `{fact_key: value}` dict of latest facts for this agent.
        """
        with self._connect() as con:
            if key is not None:
                if plant_key is not None:
                    row = con.execute(
                        "SELECT value_json FROM agent_memory_facts "
                        "WHERE agent = ? AND plant_key = ? AND fact_key = ?",
                        (self.agent, str(plant_key), str(key)),
                    ).fetchone()
                else:
                    row = con.execute(
                        "SELECT value_json FROM agent_memory_facts "
                        "WHERE agent = ? AND fact_key = ? ORDER BY updated_utc DESC LIMIT 1",
                        (self.agent, str(key)),
                    ).fetchone()
                return json.loads(row["value_json"]) if row is not None else None

            if plant_key is not None:
                rows = con.execute(
                    "SELECT fact_key, value_json FROM agent_memory_facts "
                    "WHERE agent = ? AND plant_key = ? ORDER BY updated_utc ASC",
                    (self.agent, str(plant_key)),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT fact_key, value_json FROM agent_memory_facts "
                    "WHERE agent = ? ORDER BY updated_utc ASC",
                    (self.agent,),
                ).fetchall()
            return {r["fact_key"]: json.loads(r["value_json"]) for r in rows}

    def list_facts(self, plant_key: str | None = None) -> list[dict[str, Any]]:
        """Return full semantic-memory rows (including confidence and timestamps) for UI display."""
        with self._connect() as con:
            if plant_key is not None:
                rows = con.execute(
                    "SELECT agent, plant_key, fact_key, value_json, confidence, updated_utc "
                    "FROM agent_memory_facts WHERE agent = ? AND plant_key = ? ORDER BY updated_utc DESC",
                    (self.agent, str(plant_key)),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT agent, plant_key, fact_key, value_json, confidence, updated_utc "
                    "FROM agent_memory_facts WHERE agent = ? ORDER BY updated_utc DESC",
                    (self.agent,),
                ).fetchall()
        return [
            {
                "agent": r["agent"],
                "plant_key": r["plant_key"],
                "fact_key": r["fact_key"],
                "value": json.loads(r["value_json"]),
                "confidence": float(r["confidence"]),
                "updated_utc": r["updated_utc"],
            }
            for r in rows
        ]

"""Versioned policy persistence with rollback support (AG-1.3, GR-5)."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from src.agents_core.types import Policy, PolicyUpdate, utc_now


def _next_version(versions: list[str]) -> str:
    nums = []
    for v in versions:
        m = re.fullmatch(r"v(\d+)", str(v).strip())
        if m:
            nums.append(int(m.group(1)))
    return f"v{(max(nums) + 1) if nums else 1}"


class PolicyStore:
    """SQLite-backed versioned store for learnable agent policies."""

    def __init__(self, connect_fn: Callable[[], Any] | None = None) -> None:
        self._connect_fn = connect_fn

    def _connect(self):
        if self._connect_fn is not None:
            return self._connect_fn()
        from src.product import store

        return store.connect()

    def get_active(self, agent: str, default_params: dict[str, Any] | None = None) -> Policy:
        """Return the active policy for `agent`, seeding `v1` if none exists."""
        with self._connect() as con:
            row = con.execute(
                "SELECT agent, version, params_json, parent_version, evidence_json, created_utc, active "
                "FROM agent_policies WHERE agent = ? AND active = 1 LIMIT 1",
                (agent,),
            ).fetchone()
            if row is not None:
                return self._row_to_policy(row)
            params = dict(default_params or {})
            created = utc_now()
            evidence = {"reason": "initial_default"}
            con.execute(
                "INSERT OR REPLACE INTO agent_policies "
                "(agent, version, params_json, parent_version, evidence_json, created_utc, active) "
                "VALUES (?,?,?,?,?,?,?)",
                (agent, "v1", json.dumps(params, sort_keys=True), None, json.dumps(evidence), created, 1),
            )
            return Policy(
                agent=agent,
                version="v1",
                params=params,
                parent_version=None,
                evidence=evidence,
                created_utc=created,
                active=True,
            )

    def commit_update(
        self,
        agent: str,
        new_params: dict[str, Any],
        evidence: dict[str, Any],
        default_params: dict[str, Any] | None = None,
    ) -> PolicyUpdate:
        """Persist a new active policy version linked to the previous active version."""
        current = self.get_active(agent, default_params=default_params)
        with self._connect() as con:
            existing_versions = [
                r[0]
                for r in con.execute(
                    "SELECT version FROM agent_policies WHERE agent = ?",
                    (agent,),
                ).fetchall()
            ]
            new_ver = _next_version(existing_versions)
            created = utc_now()
            con.execute("UPDATE agent_policies SET active = 0 WHERE agent = ?", (agent,))
            con.execute(
                "INSERT INTO agent_policies "
                "(agent, version, params_json, parent_version, evidence_json, created_utc, active) "
                "VALUES (?,?,?,?,?,?,?)",
                (
                    agent,
                    new_ver,
                    json.dumps(new_params, sort_keys=True),
                    current.version,
                    json.dumps(evidence, sort_keys=True),
                    created,
                    1,
                ),
            )
        return PolicyUpdate(
            agent=agent,
            old_version=current.version,
            new_version=new_ver,
            old_params=dict(current.params),
            new_params=dict(new_params),
            evidence=dict(evidence),
            created_utc=created,
        )

    def rollback(self, agent: str, target_version: str) -> Policy:
        """Activate a previously saved policy version without deleting history."""
        with self._connect() as con:
            row = con.execute(
                "SELECT agent, version, params_json, parent_version, evidence_json, created_utc, active "
                "FROM agent_policies WHERE agent = ? AND version = ?",
                (agent, target_version),
            ).fetchone()
            if row is None:
                raise KeyError(f"Policy version '{target_version}' not found for agent '{agent}'.")
            con.execute("UPDATE agent_policies SET active = 0 WHERE agent = ?", (agent,))
            con.execute(
                "UPDATE agent_policies SET active = 1 WHERE agent = ? AND version = ?",
                (agent, target_version),
            )
            pol = self._row_to_policy(row)
            pol.active = True
            return pol

    def history(self, agent: str) -> list[Policy]:
        """Return all saved policy versions for `agent` ordered chronologically."""
        with self._connect() as con:
            rows = con.execute(
                "SELECT agent, version, params_json, parent_version, evidence_json, created_utc, active "
                "FROM agent_policies WHERE agent = ? ORDER BY created_utc ASC, version ASC",
                (agent,),
            ).fetchall()
        return [self._row_to_policy(r) for r in rows]

    @staticmethod
    def _row_to_policy(row: Any) -> Policy:
        return Policy(
            agent=row["agent"],
            version=row["version"],
            params=json.loads(row["params_json"] or "{}"),
            parent_version=row["parent_version"],
            evidence=json.loads(row["evidence_json"] or "{}"),
            created_utc=row["created_utc"],
            active=bool(row["active"]),
        )

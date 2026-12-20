"""Audit & Memory Agent — hash-chained storage, memory queries, run anomaly monitor (Sec 6.7).

Upgrades the Phase 1 Audit Log Agent with:
- Tamper-evident SHA-256 hash chain over `runs` (`prev_hash`, `row_hash`, `verify_audit_chain()`).
- Shared memory query service (`query_agent_memory`) usable by other agents and UI-1.
- Run-summary anomaly scorer over recent run metrics (WAPE, promised saving %, blocked/failed
  status, warning count) that flags anomalous runs for human attention and learns its alert
  threshold from engineer confirmations (`+1` confirmed, `-0.5` false alarm).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from src.agents_core.base import BaseAgent
from src.agents_core.bus import MessageBus
from src.agents_core.types import (
    ActionResult,
    Decision,
    MessageType,
    Observation,
    Option,
    PolicyUpdate,
    RewardRecord,
)
from src.product import store


def score_run_anomaly(run_summary: dict[str, Any], history_summaries: list[dict[str, Any]]) -> tuple[float, list[str]]:
    """Compute a deterministic [0, 1] anomaly score and reasons over run-level indicators."""
    reasons: list[str] = []
    score = 0.0

    status = str(run_summary.get("status", "COMPLETED"))
    if status == "FAILED":
        score += 0.65
        reasons.append("Run failed with an exception")
    elif status == "BLOCKED":
        score += 0.45
        reasons.append("Schedule blocked by deterministic safety or infeasibility")

    wape = run_summary.get("wape_pct")
    if wape is not None:
        hist_wapes = [float(h["wape_pct"]) for h in history_summaries if h.get("wape_pct") is not None]
        if len(hist_wapes) >= 3:
            mu, sd = float(np.mean(hist_wapes)), max(float(np.std(hist_wapes)), 1.0)
            z = (float(wape) - mu) / sd
            if z > 2.0:
                score += min(0.45, 0.15 * z)
                reasons.append(f"Forecast WAPE ({float(wape):.1f}%) is {z:.1f} SD above recent baseline ({mu:.1f}%)")
        elif float(wape) > 45.0:
            score += 0.25
            reasons.append(f"High forecast WAPE ({float(wape):.1f}%)")

    sav_pct = run_summary.get("cost_savings_pct")
    if sav_pct is not None and (float(sav_pct) < -2.0 or float(sav_pct) > 35.0):
        score += 0.30
        reasons.append(f"Unusual promised cost saving ({float(sav_pct):.1f}%)")

    if int(run_summary.get("warning_count", 0)) >= 3:
        score += 0.20
        reasons.append(f"{int(run_summary['warning_count'])} upstream warnings emitted")

    return round(float(np.clip(score, 0.0, 1.0)), 4), reasons


class AuditMemoryAgent(BaseAgent):
    """Persists hash-chained run records, serves memory queries, and flags anomalous runs."""

    name = "Audit & Memory Agent"
    legacy_name = "Audit Log Agent"
    version = "2.0.0"
    depends_on = []
    role = "Record hash-chained runs, serve episodic/semantic memory queries, and flag anomalous runs"
    inputs = ["all agent outputs", "run status", "dataset fingerprint", "recent run history"]
    outputs = ["hash-chained SQLite run record", "anomaly score & attention flag", "audit trail"]
    learns = True
    uses_memory = True
    reward_spec = "+1 when a flagged run is confirmed by the engineer; -0.5 false alarm"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "hash_chain_enabled": True,
            "anomaly_threshold": 0.45,
            "threshold_lr": 0.05,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def query_agent_memory(self, target_agent: str, plant_key: str | None = None, k: int = 5) -> dict[str, Any]:
        """Serve episodic & semantic memory queries to other agents or UI-1 (Sec 6.7)."""
        from src.agents_core.memory import AgentMemory

        mem = AgentMemory(target_agent, connect_fn=self.memory._connect_fn)
        return {
            "agent": target_agent,
            "episodes": mem.recall(similar_to={"plant_key": plant_key} if plant_key else None, k=k),
            "facts": mem.list_facts(plant_key=plant_key),
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        record = ctx["record"]
        inbox = bus.inbox(run_id, self.name)
        warn_count = sum(1 for m in bus.history(run_id) if m.msg_type in (MessageType.WARN, MessageType.REJECT))
        fc = ctx.get("fc") or {}
        wape_pct = None
        if isinstance(fc.get("day_metrics"), dict) and fc["day_metrics"].get("WAPE_pct") is not None:
            wape_pct = float(fc["day_metrics"]["WAPE_pct"])
        acc = ctx.get("accounting") or {}
        run_summary = {
            "status": record["status"],
            "wape_pct": wape_pct,
            "cost_savings_pct": acc.get("cost_savings_pct"),
            "warning_count": warn_count,
        }
        recalled = self.memory.recall(
            similar_to={"plant_key": record.get("dataset_name")},
            k=20,
            before_date=record.get("forecast_date"),
            exclude_run_id=run_id,
        )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"status": record["status"], "dataset_hash": ctx.get("dataset_hash"), "run_summary": run_summary},
            messages=inbox,
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=record.get("dataset_name")),
            summary={
                "plant_key": record.get("dataset_name"),
                "forecast_date": record.get("forecast_date"),
                "status": record["status"],
                "dataset_hash": ctx.get("dataset_hash"),
                **run_summary,
            },
        )

    def decide(self, obs: Observation) -> Decision:
        thresh = float(self.policy.params.get("anomaly_threshold", 0.45))
        run_summary = obs.context.get("run_summary") or {"status": obs.context.get("status", "COMPLETED")}
        hist_summaries = [ep.get("observation") or {} for ep in obs.recalled_episodes]
        score, reasons = score_run_anomaly(run_summary, hist_summaries)
        flagged = score >= thresh

        chosen = Option(
            name="persist_and_flag_anomaly" if flagged else "persist_hash_chained_record",
            params={"hash_chain_enabled": True, "anomaly_score": score, "flagged": flagged, "reasons": reasons},
            score=1.0,
            rationale=(
                f"Anomaly score {score:.2f} >= threshold {thresh:.2f}: flag run for engineer review."
                if flagged
                else f"Anomaly score {score:.2f} < threshold {thresh:.2f}: persist normally."
            ),
        )
        return Decision(
            chosen=chosen,
            options=[chosen],
            confidence=0.95,
            reason=f"Persist run {obs.run_id} ({obs.context['status']}) with SHA-256 hash chain (anomaly={score:.2f}).",
            exploratory=False,
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        record = ctx["record"]
        payload_builder = ctx["payload_builder"]
        p_params = decision.chosen.params
        ctx["audit_anomaly"] = {
            "score": float(p_params.get("anomaly_score", 0.0)),
            "flagged": bool(p_params.get("flagged", False)),
            "reasons": list(p_params.get("reasons") or []),
        }
        record["payload"] = payload_builder(ctx, ctx["req"])
        row_hash = store.save_run(record)
        ctx["row_hash"] = row_hash
        summary = (
            f"Run {record['run_id']} recorded ({record['status']}); "
            f"input fingerprint {ctx.get('dataset_hash', 'n/a')}."
        )
        round_num = int(ctx.get("round", 1))
        messages = [
            self.make_message(
                run_id=ctx["run_id"],
                receivers=["Insight Agent", "Report Agent"],
                msg_type=MessageType.INFORM,
                payload={
                    "run_id": record["run_id"],
                    "status": record["status"],
                    "dataset_hash": ctx.get("dataset_hash"),
                    "row_hash": row_hash,
                    "anomaly_score": ctx["audit_anomaly"]["score"],
                    "flagged": ctx["audit_anomaly"]["flagged"],
                },
                round_num=round_num,
            )
        ]
        if ctx["audit_anomaly"]["flagged"]:
            messages.append(
                self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["Insight Agent", "AdaptiveOrchestrator"],
                    msg_type=MessageType.WARN,
                    payload={
                        "reason": "run_anomaly_flagged",
                        "score": ctx["audit_anomaly"]["score"],
                        "details": ctx["audit_anomaly"]["reasons"],
                    },
                    round_num=round_num,
                )
            )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                "run_id": record["run_id"],
                "status": record["status"],
                "row_hash": row_hash,
                "anomaly_score": ctx["audit_anomaly"]["score"],
                "flagged": ctx["audit_anomaly"]["flagged"],
            },
            messages=messages,
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        flagged = outcome.get("audit_flagged")
        confirmed = outcome.get("engineer_confirmed_flag")
        if flagged is None or confirmed is None:
            return None
        score = 1.0 if (bool(flagged) and bool(confirmed)) else (-0.5 if bool(flagged) else 0.0)
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=score,
            components={"flagged": float(bool(flagged)), "confirmed": float(bool(confirmed))},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Tune anomaly-flagging threshold from confirmed alerts vs false alarms (Sec 6.7)."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        thresh = float(params.get("anomaly_threshold", 0.45))
        lr = float(params.get("threshold_lr", 0.05))
        new_count = 0
        new_seen = list(seen)

        for ep in episodes:
            ep_id = ep.get("episode_id")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or ep.get("reward") is None:
                continue
            if comp.get("flagged", 0.0) >= 0.5:
                # Confirmed alert -> keep or slightly sensitize; false alarm -> raise threshold
                thresh += -0.5 * lr if comp.get("confirmed", 0.0) >= 0.5 else lr
                thresh = float(np.clip(thresh, 0.20, 0.85))
                new_count += 1
            seen.add(ep_id)
            new_seen.append(ep_id)

        if new_count == 0:
            return None

        new_params = {
            **params,
            "anomaly_threshold": round(thresh, 4),
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "anomaly_threshold": new_params["anomaly_threshold"]},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        return upd

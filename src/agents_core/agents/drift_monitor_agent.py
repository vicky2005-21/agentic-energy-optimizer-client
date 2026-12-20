"""Drift & Health Monitor Agent — PSI data drift, residual concept drift, solver & agent health (Sec 7.8)."""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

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
from src.utils import config as C


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and recent distributions."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 24 or len(cur) < 12:
        return 0.0
    quantiles = np.linspace(0.0, 1.0, int(n_bins) + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_p = np.clip(ref_counts / max(len(ref), 1), 1e-4, 1.0)
    cur_p = np.clip(cur_counts / max(len(cur), 1), 1e-4, 1.0)
    psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
    return round(max(psi, 0.0), 4)


def detect_residual_concept_drift(
    reference_errors: list[float] | np.ndarray,
    recent_errors: list[float] | np.ndarray,
    ratio_threshold: float = 1.35,
) -> dict[str, Any]:
    """Detect concept drift when recent forecast residuals spike above reference baseline."""
    ref = np.asarray(reference_errors, dtype=float)
    rec = np.asarray(recent_errors, dtype=float)
    ref = np.abs(ref[np.isfinite(ref)])
    rec = np.abs(rec[np.isfinite(rec)])
    if len(ref) == 0 or len(rec) == 0:
        return {"drift": False, "ratio": 1.0, "ref_mae": 0.0, "recent_mae": 0.0}
    ref_mae = float(np.mean(ref))
    rec_mae = float(np.mean(rec))
    ratio = rec_mae / max(ref_mae, 1e-6)
    return {
        "drift": bool(ratio >= float(ratio_threshold)),
        "ratio": round(ratio, 3),
        "ref_mae": round(ref_mae, 4),
        "recent_mae": round(rec_mae, 4),
    }


def compute_system_health(connect_fn: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Aggregate solver health, agent failure rates, hash-chain status, and recent policy retrains (UI-7)."""
    conn = connect_fn or store.connect
    with conn() as con:
        runs = con.execute(
            "SELECT run_id, created_utc, status, payload FROM runs ORDER BY created_utc DESC LIMIT 200"
        ).fetchall()
        steps = con.execute(
            "SELECT agent, status, seconds FROM agent_steps"
        ).fetchall()
        policies = con.execute(
            "SELECT agent, version, created_utc, active FROM agent_policies WHERE active = 1 ORDER BY agent ASC"
        ).fetchall()

    total_runs = len(runs)
    failed_runs = sum(1 for r in runs if r["status"] == "FAILED")
    blocked_runs = sum(1 for r in runs if r["status"] == "BLOCKED")
    completed_runs = sum(1 for r in runs if r["status"] == "COMPLETED")

    solve_ms: list[float] = []
    for r in runs:
        if r["payload"]:
            try:
                ms = (json.loads(r["payload"]).get("result") or {}).get("solve_ms")
                if ms is not None and float(ms) > 0:
                    solve_ms.append(float(ms))
            except (ValueError, TypeError):
                pass

    agent_stats: dict[str, dict[str, Any]] = {}
    for st in steps:
        ag = st["agent"]
        d = agent_stats.setdefault(ag, {"runs": 0, "failed": 0, "blocked": 0, "durations": []})
        d["runs"] += 1
        if st["status"] == "FAILED":
            d["failed"] += 1
        elif st["status"] == "BLOCKED":
            d["blocked"] += 1
        if st["seconds"] is not None:
            d["durations"].append(float(st["seconds"]))

    agent_table = [
        {
            "agent": ag,
            "executions": v["runs"],
            "failure_rate_pct": round(v["failed"] / max(v["runs"], 1) * 100.0, 2),
            "blocked_rate_pct": round(v["blocked"] / max(v["runs"], 1) * 100.0, 2),
            "mean_seconds": round(float(np.mean(v["durations"])), 3) if v["durations"] else 0.0,
        }
        for ag, v in sorted(agent_stats.items())
    ]

    active_policies = [
        {"agent": p["agent"], "version": p["version"], "updated_utc": p["created_utc"]}
        for p in policies
    ]

    chain = store.verify_audit_chain() if connect_fn is None else {"ok": True, "checked": total_runs, "errors": []}
    return {
        "total_runs": total_runs,
        "completed_runs": completed_runs,
        "blocked_runs": blocked_runs,
        "failed_runs": failed_runs,
        "failure_rate_pct": round(failed_runs / max(total_runs, 1) * 100.0, 2),
        "blocked_rate_pct": round(blocked_runs / max(total_runs, 1) * 100.0, 2),
        "median_solve_ms": round(float(np.median(solve_ms)), 2) if solve_ms else 0.0,
        "max_solve_ms": round(float(np.max(solve_ms)), 2) if solve_ms else 0.0,
        "agent_table": agent_table,
        "active_policies": active_policies,
        "hash_chain_ok": bool(chain["ok"]),
        "hash_chain_checked": int(chain["checked"]),
    }


class DriftHealthMonitorAgent(BaseAgent):
    """Monitors PSI data drift, residual concept drift, solver health, and triggers retraining (Sec 7.8)."""

    name = "Drift & Health Monitor Agent"
    legacy_name = "Drift & Health Monitor Agent"
    version = "1.0.0"
    depends_on = ["Data Agent", "Forecasting Agent"]
    role = "Compute PSI data drift, residual concept drift, and solver/agent health; emit retrain alerts"
    inputs = ["cleaned hourly load history", "recent forecast residuals", "SQLite run & step logs"]
    outputs = ["PSI score", "concept drift verdict", "retrain INFORM/WARN message", "health report"]
    learns = False
    uses_memory = True
    reward_spec = "+1 when emitted drift alert precedes a real error spike; -1 false alarm"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "psi_warn_threshold": 0.15,
            "psi_drift_threshold": 0.25,
            "residual_ratio_threshold": 1.35,
            "recent_window_days": 7,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        req = ctx.get("req")
        plant = req.dataset_name if req is not None else "facility"
        ds = ctx.get("ds")
        win_h = int(self.policy.params.get("recent_window_days", 7)) * 24

        psi = 0.0
        if ds is not None and len(ds) >= win_h * 2:
            vals = ds[C.TARGET_COL].astype(float).values
            psi = compute_psi(vals[:-win_h], vals[-win_h:])

        ref_err = ctx.get("reference_residuals") or []
        rec_err = ctx.get("recent_residuals") or []
        cdrift = detect_residual_concept_drift(
            ref_err, rec_err, ratio_threshold=float(self.policy.params.get("residual_ratio_threshold", 1.35))
        )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"psi": psi, "concept_drift": cdrift, "plant_key": plant},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=[],
            facts=self.memory.facts(plant_key=plant),
            summary={
                "plant_key": plant,
                "forecast_date": str(ctx["day"].date()) if "day" in ctx else None,
                "psi": psi,
                "concept_drift": cdrift["drift"],
                "residual_ratio": cdrift["ratio"],
            },
        )

    def decide(self, obs: Observation) -> Decision:
        pol = self.policy.params
        psi = float(obs.context.get("psi", 0.0))
        cdrift = obs.context.get("concept_drift") or {"drift": False, "ratio": 1.0}
        data_drift = psi >= float(pol.get("psi_drift_threshold", 0.25))
        concept_drift = bool(cdrift.get("drift", False))
        trigger_retrain = data_drift or concept_drift

        chosen = Option(
            name="trigger_retrain_alert" if trigger_retrain else "healthy_status",
            params={
                "psi": psi,
                "data_drift": data_drift,
                "concept_drift": concept_drift,
                "residual_ratio": float(cdrift.get("ratio", 1.0)),
                "trigger_retrain": trigger_retrain,
            },
            score=1.0,
            rationale=(
                f"Drift detected (PSI={psi:.3f}, residual ratio={cdrift.get('ratio', 1.0):.2f}); request retrain."
                if trigger_retrain
                else f"System healthy (PSI={psi:.3f}, residual ratio={cdrift.get('ratio', 1.0):.2f})."
            ),
        )
        return Decision(
            chosen=chosen,
            options=[chosen],
            confidence=0.95,
            reason=chosen.rationale,
            exploratory=False,
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        p = decision.chosen.params
        report = {
            "psi": float(p["psi"]),
            "data_drift": bool(p["data_drift"]),
            "concept_drift": bool(p["concept_drift"]),
            "residual_ratio": float(p["residual_ratio"]),
            "trigger_retrain": bool(p["trigger_retrain"]),
        }
        ctx["drift_health"] = report
        msg_type = MessageType.WARN if report["trigger_retrain"] else MessageType.INFORM
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Forecasting Agent", "AdaptiveOrchestrator", "Audit & Memory Agent"],
            msg_type=msg_type,
            payload={**report, "action": "trigger_retrain" if report["trigger_retrain"] else "monitor_ok"},
            round_num=int(ctx.get("round", 1)),
        )
        summary = (
            f"DRIFT ALERT (PSI={report['psi']:.3f}, residual ratio={report['residual_ratio']:.2f}) -> retrain requested."
            if report["trigger_retrain"]
            else f"Health OK (PSI={report['psi']:.3f}, residual ratio={report['residual_ratio']:.2f})."
        )
        return ActionResult(status="SUCCESS", outputs=summary, data=report, messages=[msg])

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        true_drift = outcome.get("true_drift_occurred")
        if true_drift is None:
            return None
        alerted = bool((episode.get("outputs") or {}).get("trigger_retrain", False))
        score = 1.0 if alerted == bool(true_drift) else -1.0
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=score,
            components={"alerted": float(alerted), "true_drift": float(bool(true_drift))},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        return None

"""Central orchestrator: runs the agents for one analysis, live.

Each agent is a `BaseAgent` subclass from `src/agents_core` with declared dependencies,
episodic/semantic SQLite memory, versioned policies, and typed pub/sub messaging.
An agent runs only when every agent it depends on finished successfully; otherwise it is
marked SKIPPED with the reason, so a failed forecast can never be replaced silently by an
old one. Every step records its inputs, outputs, start and finish time, duration and any
error under one run id, plus an Episode in `agent_episodes` and Messages in `agent_messages`.

Agent statuses: PENDING, RUNNING, SUCCESS, REUSED, BLOCKED (ran correctly and refused to
release a recommendation), FAILED (error), SKIPPED (dependency not met).
"""
from __future__ import annotations

import secrets
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.agents_core.agents import CORE_LEGACY_NAMES, build_default_registry, build_extended_registry
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.orchestrator import AdaptiveOrchestrator, InjectedFailure, OK_STATUSES
from src.product import store

AGENTS = [
    ("Data Agent", [], "Validate, clean and combine the facility data"),
    ("Feature Agent", ["Data Agent"], "Build model inputs that are at least 24 hours old"),
    ("Forecasting Agent", ["Feature Agent"], "Benchmark models and forecast the next 24 hours"),
    ("Optimization Agent", ["Forecasting Agent"], "Find the best schedule within every operating limit"),
    ("Carbon Accounting Agent", ["Optimization Agent"], "Compute cost and CO2 before and after"),
    ("Constraint Safety Agent", ["Optimization Agent"], "Recompute every limit independently; block unsafe plans"),
    ("Audit Log Agent", [], "Record the run, its inputs and its outcome"),
    ("Dashboard Agent", ["Audit Log Agent"], "Prepare the result views"),
    ("Report Agent", ["Audit Log Agent"], "Generate the engineering report"),
]
OK = OK_STATUSES


@dataclass
class Request:
    raw: pd.DataFrame
    mapping: dict
    dataset_name: str
    forecast_day: str | None = None          # 'YYYY-MM-DD'; None = the day after the data (true day-ahead)
    shutdown: bool | None = None             # None = from the production calendar
    config: dict | None = None
    fail_agent: str | None = None
    source: str = "pipeline"
    parent: dict | None = None               # parent run (for studio revisions)
    reuse: set = field(default_factory=set)
    enable_extended_agents: bool = False     # Q2: False preserves 9-row agent_steps summary; True includes extended agents
    max_rounds: int = 3                      # AG-3.2: bounded conditional re-planning / negotiation rounds
    mode: str = "standard"                   # "standard" (default, unchanged) | "agent_assisted" (revision loop)
    min_scenario_pass_rate: float = 0.80     # Pre-run stress-test criterion for agent_assisted mode
    revision_seed: int = 42                  # Fixed seed for deterministic scenario generation (GR-5)
    frozen_scenarios: dict | None = None     # Optional frozen scenario set for deterministic testing


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("RUN-%Y%m%d-%H%M%S-") + secrets.token_hex(2)


class Orchestrator:
    """Backward-compatible wrapper preserving the original Orchestrator interface."""

    def __init__(self, on_update=None):
        self.on_update = on_update or (lambda steps: None)
        self.steps = [
            {
                "agent": a,
                "depends_on": d,
                "purpose": p,
                "status": "PENDING",
                "inputs": "",
                "outputs": "",
                "error": "",
                "started_utc": None,
                "finished_utc": None,
                "seconds": None,
            }
            for a, d, p in AGENTS
        ]
        self.ctx: dict = {}

    def _step(self, name):
        return next(s for s in self.steps if s["agent"] == name)

    def run_agent(self, name, fn, reused: bool = False, inputs: str = ""):
        st = self._step(name)
        st["inputs"] = inputs
        unmet = [d for d in st["depends_on"] if self._step(d)["status"] not in OK]
        if name == "Constraint Safety Agent" and self._step("Optimization Agent")["status"] == "BLOCKED":
            unmet = []
        if unmet:
            st.update(status="SKIPPED", error=f"Not run: {', '.join(unmet)} did not complete successfully.")
            self.on_update(self.steps)
            return
        if reused:
            st.update(
                status="REUSED",
                started_utc=store.now(),
                finished_utc=store.now(),
                seconds=0.0,
                outputs="Reused from the parent run " + self.ctx.get("parent_id", ""),
            )
            self.on_update(self.steps)
            return
        st.update(status="RUNNING", started_utc=store.now())
        self.on_update(self.steps)
        t0 = time.perf_counter()
        try:
            if self.ctx.get("fail_agent") == name:
                raise InjectedFailure(f"Test failure injected into the {name} (fault-injection test).")
            status, outputs = fn(lambda msg: self._progress(st, msg))
            st.update(status=status, outputs=outputs)
        except Exception as e:  # noqa: BLE001
            st.update(status="FAILED", error=f"{type(e).__name__}: {e}")
            st["trace"] = traceback.format_exc(limit=3)
        st.update(finished_utc=store.now(), seconds=round(time.perf_counter() - t0, 3))
        self.on_update(self.steps)

    def _progress(self, st, msg):
        st["outputs"] = msg
        self.on_update(self.steps)


# --------------------------------------------------------------------------- #
def _run_agent_assisted(req: Request, on_update=None) -> dict:
    """Execute one `agent_assisted` run with real challenge -> revise -> recheck loop (Task 1)."""
    from src.agents_core.agents import (
        AccountabilityAgent,
        AuditMemoryAgent,
        DataQualityAgent,
        DiagnosisAgent,
        FeatureEngineeringAgent,
        ForecastingAgent,
        InsightAgent,
        OptimizationAgent,
        ReportAgent,
        RiskUncertaintyAgent,
        SafetyAgent,
    )
    from src.agents_core.agents.risk_agent import generate_scenarios
    from src.agents_core.registry import AgentRegistry

    registry = AgentRegistry(
        [
            DataQualityAgent(),
            FeatureEngineeringAgent(),
            ForecastingAgent(),
            OptimizationAgent(),
            SafetyAgent(),
            AccountabilityAgent(),
            RiskUncertaintyAgent(),
            AuditMemoryAgent(),
            InsightAgent(),
            ReportAgent(),
        ]
    )
    bus = InMemoryMessageBus(persist=True)
    visible_names = list(CORE_LEGACY_NAMES) + ["Risk & Uncertainty Agent"]
    o = AdaptiveOrchestrator(
        registry=registry,
        bus=bus,
        on_update=on_update,
        max_rounds=req.max_rounds,
        enable_extended_agents=False,
        core_legacy_names=visible_names,
        append_round_steps=True,
    )
    ctx = o.ctx
    run_id = new_run_id()
    created = store.now()
    parent = req.parent
    m = req.mapping

    ctx["req"] = req
    ctx["fail_agent"] = req.fail_agent
    ctx["run_id"] = run_id
    ctx["payload_builder"] = _payload
    ctx["steps_ref"] = o.steps
    ctx["adaptive_forecast"] = False
    ctx["revision_mode"] = True
    ctx["min_scenario_pass_rate"] = float(req.min_scenario_pass_rate)
    ctx["candidates"] = []
    ctx["revision_config"] = {
        "mode": "agent_assisted",
        "min_scenario_pass_rate": float(req.min_scenario_pass_rate),
        "max_rounds": int(req.max_rounds),
        "revision_seed": int(req.revision_seed),
    }
    if parent:
        ctx["parent_id"] = parent["run_id"]
        _restore_parent(ctx, parent)

    # 1..3 Data -> Feature -> Forecasting (with B4 HOLD/RESTRICT & max-1 feature retry)
    dq_out = o.run_agent(
        registry.get("Data Agent"),
        reused=bool(parent),
        inputs=f"{req.dataset_name}; columns {m.get('time_col')} / {m.get('load_col')} ({m.get('unit')})",
    )
    if dq_out["status"] != "BLOCKED":
        fe_out = o.run_agent(
            registry.get("Feature Agent"),
            reused=bool(parent),
            inputs="Cleaned hourly table & Data Quality release decision",
        )
        if fe_out["status"] != "BLOCKED":
            fc_out = o.run_agent(
                registry.get("Forecasting Agent"),
                reused=bool(parent),
                inputs="Approved feature set; 14 held-out days for validation",
            )
            # B4: At most 1 feature retry if Forecasting requests an alternative valid set
            if ctx.get("feature_retry_requested") and not parent:
                ctx["feature_retry_count"] = 1
                ctx["feature_retry_requested"] = False
                fe_retry = o.run_agent(
                    registry.get("Feature Agent"),
                    reused=False,
                    inputs="Forecasting REQUEST for alternative valid feature set (retry 1/1)",
                    round_num=2,
                )
                if fe_retry["status"] != "BLOCKED":
                    o.run_agent(
                        registry.get("Forecasting Agent"),
                        reused=False,
                        inputs="Alternative feature set (retry 1/1)",
                        round_num=2,
                    )

    upstream_hold_reason = None
    if (ctx.get("data_release") or {}).get("decision") == "HOLD":
        upstream_hold_reason = ctx["data_release"]["reason"]
    elif ctx.get("feature_unable_to_supply"):
        upstream_hold_reason = "Feature Engineering Agent unable to supply a valid uncontaminated feature set."
    elif ctx.get("forecast_abstained"):
        upstream_hold_reason = "Forecasting Agent abstained after feature retry (validation failed; no forecast invented)."

    # Freeze scenario set ONCE from calibrated intervals for this run only (no future data, GR-6)
    if upstream_hold_reason is None and "fc" in ctx and "ext" in ctx and "day" in ctx:
        if req.frozen_scenarios is not None:
            ctx["revision_scenarios"] = req.frozen_scenarios
        else:
            fc_df = ctx["fc"]["forecast"]
            day_rows = ctx["ext"][ctx["ext"]["timestamp"].dt.normalize() == ctx["day"]]
            load_fc = fc_df["forecast_kwh"].values.astype(float)
            lo80 = fc_df["lower_kwh"].values.astype(float)
            hi80 = fc_df["upper_kwh"].values.astype(float)
            lo95 = fc_df["lower_95_kwh"].values.astype(float) if "lower_95_kwh" in fc_df else None
            hi95 = fc_df["upper_95_kwh"].values.astype(float) if "upper_95_kwh" in fc_df else None
            price_d = day_rows["electricity_price_usd_kwh"].values.astype(float)
            carbon_d = day_rows["carbon_intensity_gco2_kwh"].values.astype(float)
            ctx["revision_scenarios"] = generate_scenarios(
                load_fc, lo80, hi80, price_d, carbon_d, lo95=lo95, hi95=hi95, n_scenarios=20, seed=int(req.revision_seed)
            )

    # 4..7 Bounded revision loop: Optimization -> Safety -> Accountability -> Risk
    loop_agents = [
        registry.get("Optimization Agent"),
        registry.get("Constraint Safety Agent"),
        registry.get("Carbon Accounting Agent"),
        registry.get("Risk & Uncertainty Agent"),
    ]
    loop_inputs = {
        "Optimization Agent": "24-hour forecast, prices, carbon intensity, facility config & any Risk critique restrictions",
        "Constraint Safety Agent": "Candidate schedule and configured limits (fresh deterministic verification)",
        "Carbon Accounting Agent": "Candidate schedule, prices, carbon intensity (fresh accounting)",
        "Risk & Uncertainty Agent": f"Exact candidate stress-test across frozen scenarios (criterion >= {req.min_scenario_pass_rate:.0%})",
    }

    stop_reason_holder: dict[str, str] = {"reason": ""}

    def _on_replan(round_num: int, reason: str, loop_ctx: dict) -> bool:
        cands = loop_ctx.get("candidates") or []
        if not cands:
            stop_reason_holder["reason"] = "No candidate schedule was produced."
            return False
        latest = cands[-1]
        # Stop if infeasible / safety-vetoed
        if latest["solver_status"] != "OPTIMAL" or not (latest.get("safety_verdict") or {}).get("passed", False):
            stop_reason_holder["reason"] = latest.get("decision_reason") or "Candidate failed nominal feasibility or safety."
            return False
        # Stop if identical fingerprint to an earlier candidate (no progress possible)
        prior_fps = {c["fingerprint"] for c in cands[:-1]}
        if latest["fingerprint"] in prior_fps:
            stop_reason_holder["reason"] = f"Candidate {latest['candidate_id']} is identical to an earlier candidate; further tightening cannot change the schedule."
            return False
        # Stop immediately if the unshifted baseline itself fails the stress criterion (no further revisions)
        rv = latest.get("risk_verdict") or {}
        if rv.get("baseline_only_infeasible"):
            stop_reason_holder["reason"] = "Baseline itself fails stress test — shifting cannot fix this"
            return False
        # Mark current candidate as superseded before next round
        latest["status"] = "SUPERSEDED"
        if latest.get("safety_verdict"):
            latest["safety_verdict"]["superseded"] = True
        if latest.get("risk_verdict"):
            latest["risk_verdict"]["superseded"] = True
        return True

    if upstream_hold_reason is None and "fc" in ctx:
        o.run_bounded_loop(loop_agents, inputs_by_agent=loop_inputs, on_replan=_on_replan)

    # Determine final run outcome & HOLD handling
    statuses = {s["agent"]: s["status"] for s in o.steps}
    cands = ctx.get("candidates") or []
    active = cands[-1] if cands else None

    if upstream_hold_reason is not None:
        status = "HOLD"
        approval = "NOT_RELEASED"
        ctx["revision_outcome"] = "HOLD"
        ctx["hold_reason"] = upstream_hold_reason
        detail = f"HOLD: {upstream_hold_reason}"
    elif any(v == "FAILED" for v in statuses.values()):
        status = "FAILED"
        failed = next(s for s in o.steps if s["status"] == "FAILED")
        detail = f"{failed['agent']} failed: {failed['error']}"
        approval = "NOT_RELEASED"
        ctx["revision_outcome"] = "FAILED"
    elif active is not None:
        sv = active.get("safety_verdict") or {}
        rv = active.get("risk_verdict") or {}
        if active["solver_status"] == "OPTIMAL" and sv.get("passed") and rv.get("passed"):
            active["status"] = "READY_FOR_REVIEW"
            status = "COMPLETED"
            approval = "AWAITING_REVIEW"
            ctx["revision_outcome"] = "READY_FOR_REVIEW"
            detail = (
                f"Candidate {active['candidate_id']} passed nominal safety ({sv['passed_count']}/{sv['total_count']}) "
                f"and stress-test ({rv['passed_scenarios']}/{rv['n_scenarios']} scenarios >= "
                f"{req.min_scenario_pass_rate:.0%}). Ready for engineer review."
            )
        else:
            active["status"] = "HOLD"
            status = "HOLD"
            approval = "NOT_RELEASED"
            ctx["revision_outcome"] = "HOLD"
            prior_fps = {c["fingerprint"] for c in cands[:-1]}
            if active["solver_status"] != "OPTIMAL":
                hold_reason = f"Infeasible schedule on {active['candidate_id']}: {active.get('decision_reason') or 'operating limits conflict.'}"
            elif not sv.get("passed"):
                hold_reason = f"Nominal Safety check failed on {active['candidate_id']}: {', '.join(sv.get('failed_constraints') or [])}."
            elif active["fingerprint"] in prior_fps:
                hold_reason = f"Repeated candidate: {active['candidate_id']} matched an earlier candidate fingerprint without resolving stress-test failures."
            elif stop_reason_holder["reason"]:
                hold_reason = stop_reason_holder["reason"]
            else:
                hold_reason = (
                    f"Maximum {len(cands)} candidate(s) reached without meeting stress-test criterion "
                    f"({rv.get('passed_scenarios', 0)}/{rv.get('n_scenarios', 0)} scenarios < {req.min_scenario_pass_rate:.0%}). "
                    f"{rv.get('summary', '')}"
                ).strip()
            ctx["hold_reason"] = hold_reason
            detail = f"HOLD: {hold_reason}"

            # Run Diagnosis Agent on HOLD so the engineer sees minimal feasible fixes (never approvable!)
            diag_agent = DiagnosisAgent()
            registry.register(diag_agent)
            # Only pre-append a round-1 step row; for round > 1, o._step() creates "Diagnosis Agent (P{r})" directly
            if o.rounds_executed == 1:
                o.steps.append(
                    {
                        "agent": diag_agent.name,
                        "canonical_agent": diag_agent.name,
                        "depends_on": list(diag_agent.depends_on),
                        "purpose": diag_agent.role,
                        "status": "PENDING",
                        "inputs": "",
                        "outputs": "",
                        "error": "",
                        "started_utc": None,
                        "finished_utc": None,
                        "seconds": None,
                        "round": 1,
                    }
                )
            o.run_agent(diag_agent, inputs="HOLD run safety & risk verdict", round_num=o.rounds_executed)
    elif upstream_hold_reason is not None:
        status = "HOLD"
        approval = "NOT_RELEASED"
        ctx["revision_outcome"] = "HOLD"
        ctx["hold_reason"] = upstream_hold_reason
        detail = f"HOLD: {upstream_hold_reason}"
    else:
        status = "HOLD"
        approval = "NOT_RELEASED"
        ctx["revision_outcome"] = "HOLD"
        ctx["hold_reason"] = "No candidate schedule was generated."
        detail = "HOLD: No candidate schedule was generated."

    # Build stored decision timeline strictly from real episodes & messages (Ground rule 5)
    include_upstream = bool(
        (ctx.get("data_release") or {}).get("decision") in ("RESTRICT", "HOLD")
        or ctx.get("feature_retry_count", 0) > 0
        or ctx.get("forecast_abstained")
    )
    ctx["decision_timeline"] = _build_decision_timeline(
        o.episodes, bus.history(run_id), cands, include_upstream=include_upstream
    )

    record = {
        "run_id": run_id,
        "parent_run_id": parent["run_id"] if parent else None,
        "created_utc": created,
        "source": req.source,
        "dataset_name": req.dataset_name,
        "dataset_hash": ctx.get("dataset_hash"),
        "dataset_days": (ctx.get("data_report") or {}).get("summary", {}).get("days"),
        "forecast_date": str(ctx["day"].date()) if "day" in ctx else req.forecast_day,
        "status": status,
        "status_detail": detail,
        "model_version": ctx.get("fc", {}).get("model_version"),
        "approval_status": approval,
    }
    ctx["record"] = record

    # Final Audit -> Dashboard -> Report
    o.run_agent(registry.get("Audit Log Agent"), inputs="All agent outputs & candidate history")
    o.run_agent(registry.get("Dashboard Agent"), inputs=f"Run {run_id}")
    o.run_agent(registry.get("Report Agent"), inputs=f"Stored run {run_id}")

    store.save_steps(run_id, o.steps)
    return {
        "run_id": run_id,
        "status": status,
        "detail": detail,
        "steps": o.steps,
        "revision_outcome": ctx.get("revision_outcome"),
        "candidates": cands,
    }


def _build_decision_timeline(
    episodes: list,
    messages: list,
    candidates: list[dict],
    include_upstream: bool = False,
) -> list[dict]:
    """Construct a plain, strictly stored-data decision timeline for the Plan history view."""
    cand_by_round = {int(c["round"]): c for c in candidates}
    msgs_by_sender_round: dict[tuple[str, int], list[dict]] = {}
    for m in messages:
        md = m.to_dict() if hasattr(m, "to_dict") else dict(m)
        msgs_by_sender_round.setdefault((md["sender"], int(md["round"])), []).append(md)

    timeline: list[dict] = []
    loop_agents = {"Optimization Agent", "Safety Agent", "Accountability Agent", "Risk & Uncertainty Agent", "Diagnosis Agent"}
    if include_upstream:
        loop_agents |= {"Data Quality Agent", "Feature Engineering Agent", "Forecasting Agent"}
    for ep in episodes:
        if ep.agent not in loop_agents:
            continue
        obs = ep.observation or {}
        rd = int(obs.get("round") or (ep.decision or {}).get("round") or 1)
        # Infer round from outputs candidate_id when available
        cid = (ep.outputs or {}).get("candidate_id") or obs.get("candidate_id")
        if cid and str(cid).startswith("P") and str(cid)[1:].isdigit():
            rd = int(str(cid)[1:])
        cand = cand_by_round.get(rd)
        if not cid and cand is not None:
            cid = cand["candidate_id"]

        sent = msgs_by_sender_round.get((ep.agent, rd), [])
        primary_msg = sent[0] if sent else None
        receivers = primary_msg["receivers"] if primary_msg else []
        msg_type = primary_msg["type"] if primary_msg else ""
        ev_id = (primary_msg.get("payload") or {}).get("event_id") if primary_msg else None
        parent_ev = (primary_msg.get("payload") or {}).get("parent_event_id") if primary_msg else None

        chosen = (ep.decision or {}).get("chosen") or {}
        timeline.append(
            {
                "candidate_id": cid or f"P{rd}",
                "round": rd,
                "agent": ep.agent,
                "policy_version": ep.policy_version,
                "event_id": ev_id,
                "parent_event_id": parent_ev,
                "msg_type": msg_type,
                "saw": obs,
                "options": [o.get("name") for o in (ep.options or []) if isinstance(o, dict)],
                "choice": chosen.get("name", ""),
                "reason": (ep.decision or {}).get("reason", ""),
                "told": receivers,
                "what_changed": (ep.outputs or {}).get("summary", ""),
                "created_utc": ep.created_utc,
            }
        )
    return timeline


def run(req: Request, on_update=None) -> dict:
    """Execute one full analysis run through `AdaptiveOrchestrator` and registered `BaseAgent`s."""
    if req.mode == "agent_assisted":
        return _run_agent_assisted(req, on_update=on_update)
    registry = build_extended_registry() if req.enable_extended_agents else build_default_registry()
    bus = InMemoryMessageBus(persist=True)
    o = AdaptiveOrchestrator(
        registry=registry,
        bus=bus,
        on_update=on_update,
        max_rounds=req.max_rounds,
        enable_extended_agents=req.enable_extended_agents,
        core_legacy_names=CORE_LEGACY_NAMES,
    )
    ctx = o.ctx
    run_id = new_run_id()
    created = store.now()
    parent = req.parent
    m = req.mapping

    ctx["req"] = req
    ctx["fail_agent"] = req.fail_agent
    ctx["run_id"] = run_id
    ctx["payload_builder"] = _payload
    ctx["steps_ref"] = o.steps
    ctx["adaptive_forecast"] = bool(req.enable_extended_agents)
    if parent:
        ctx["parent_id"] = parent["run_id"]
        _restore_parent(ctx, parent)

    # 1..3 Data -> Feature -> Forecasting (reused on studio/safety revisions)
    o.run_agent(
        registry.get("Data Agent"),
        reused=bool(parent),
        inputs=f"{req.dataset_name}; columns {m.get('time_col')} / {m.get('load_col')} ({m.get('unit')})",
    )
    o.run_agent(
        registry.get("Feature Agent"),
        reused=bool(parent),
        inputs="Cleaned hourly table",
    )
    o.run_agent(
        registry.get("Forecasting Agent"),
        reused=bool(parent),
        inputs="Model inputs; 14 held-out days for the benchmark",
    )
    if req.enable_extended_agents:
        o.run_agent(registry.get("Market Signal Agent"), inputs="Historical German market signals & calendar")
        o.run_agent(registry.get("Drift & Health Monitor Agent"), inputs="Cleaned hourly history & residual drift stats")
        o.run_agent(registry.get("Risk & Uncertainty Agent"), inputs="Conformal forecast intervals & market signals")
        o.run_agent(
            registry.get("Preference Learning Agent"),
            inputs="Day context, forecast uncertainty, price spread, engineer feedback memory",
        )

    # 4..6 Optimization -> Carbon Accounting -> Constraint Safety
    o.run_agent(
        registry.get("Optimization Agent"),
        inputs="24-hour forecast, prices, carbon intensity, facility configuration",
    )
    if req.enable_extended_agents and "cfg" in ctx:
        o.run_agent(registry.get("Cost Agent"), inputs="24h forecast, prices, facility config")
        o.run_agent(registry.get("Carbon Agent"), inputs="24h forecast, carbon intensity, facility config")
        o.run_agent(registry.get("Production Agent"), inputs="24h forecast, facility config")
        o.run_agent(registry.get("RL Scheduling Agent"), inputs="24h forecast, Q-table policy, QP safety projection")
        o.run_agent(registry.get("Mediator Agent"), inputs="Stakeholder proposals & Pareto front")
    o.run_agent(
        registry.get("Carbon Accounting Agent"),
        inputs="Original and optimized schedule, price, carbon intensity",
    )
    o.run_agent(
        registry.get("Constraint Safety Agent"),
        inputs="Schedule and configured limits",
    )
    if req.enable_extended_agents:
        o.run_agent(registry.get("Diagnosis Agent"), inputs="Safety verification verdict & facility config")

    # overall status ----------------------------------------------------------------------
    statuses = {s["agent"]: s["status"] for s in o.steps}
    if any(v == "FAILED" for v in statuses.values()):
        status = "FAILED"
        failed = next(s for s in o.steps if s["status"] == "FAILED")
        detail = f"{failed['agent']} failed: {failed['error']}"
    elif statuses.get("Optimization Agent") == "BLOCKED" or statuses.get("Constraint Safety Agent") == "BLOCKED":
        status = "BLOCKED"
        safety_step = o._step_by_name("Constraint Safety Agent")
        opt_step = o._step_by_name("Optimization Agent")
        detail = (safety_step["outputs"] if safety_step else "") or (opt_step["outputs"] if opt_step else "")
    else:
        status, detail = "COMPLETED", "Recommendation ready for review."
    approval = "AWAITING_REVIEW" if status == "COMPLETED" else "NOT_RELEASED"

    record = {
        "run_id": run_id,
        "parent_run_id": parent["run_id"] if parent else None,
        "created_utc": created,
        "source": req.source,
        "dataset_name": req.dataset_name,
        "dataset_hash": ctx.get("dataset_hash"),
        "dataset_days": (ctx.get("data_report") or {}).get("summary", {}).get("days"),
        "forecast_date": str(ctx["day"].date()) if "day" in ctx else req.forecast_day,
        "status": status,
        "status_detail": detail,
        "model_version": ctx.get("fc", {}).get("model_version"),
        "approval_status": approval,
    }
    ctx["record"] = record

    # 7..9 Audit -> Copilot (if extended) -> Dashboard -> Report
    o.run_agent(registry.get("Audit Log Agent"), inputs="All agent outputs")
    if req.enable_extended_agents:
        o.run_agent(registry.get("Copilot Agent"), inputs=f"Stored run {run_id}, messages & number-checker")
    o.run_agent(registry.get("Dashboard Agent"), inputs=f"Run {run_id}")
    o.run_agent(registry.get("Report Agent"), inputs=f"Stored run {run_id}")

    store.save_steps(run_id, o.steps)
    return {"run_id": run_id, "status": status, "detail": detail, "steps": o.steps}


def _payload(ctx: dict, req: Request) -> dict:
    p = {
        "config": ctx["cfg"].to_dict() if "cfg" in ctx else req.config,
        "signal_source": ctx.get("signal_source"),
        "shutdown": ctx.get("shutdown"),
        "mapping": req.mapping,
        "fail_agent": req.fail_agent,
    }
    if req.mode == "agent_assisted":
        p["mode"] = "agent_assisted"
        p["revision_config"] = ctx.get("revision_config")
        p["candidates"] = ctx.get("candidates") or []
        p["active_candidate_id"] = ctx.get("active_candidate_id")
        p["revision_outcome"] = ctx.get("revision_outcome")
        p["hold_reason"] = ctx.get("hold_reason")
        p["decision_timeline"] = ctx.get("decision_timeline") or []
        if "data_release" in ctx:
            p["data_release"] = ctx["data_release"]
    rep = ctx.get("data_report")
    if rep:
        p["data_report"] = {
            "checks": rep["checks"],
            "provenance": rep["provenance"],
            "summary": rep["summary"],
            "clean_report": rep["clean_report"],
        }
    if "fc" in ctx:
        fc = ctx["fc"]
        p["forecast"] = {
            k: fc[k]
            for k in (
                "forecast",
                "benchmark",
                "by_daytype",
                "beats_baseline",
                "best_simple",
                "interval",
                "contrib",
                "bias",
                "importance",
                "day_metrics",
                "actual_known",
                "train_hours",
                "holdout",
                "model_version",
            )
        }
    if "load" in ctx:
        p["day"] = {"load": ctx["load"], "price": ctx["price"], "carbon": ctx["carbon"], "limits": ctx["limits"]}
    if "result" in ctx:
        r = ctx["result"]
        p["result"] = {k: r.get(k) for k in ("status", "reasons", "batch_start", "solve_ms", "solver", "objective")}
        p["signals"] = {k: v for k, v in ctx["signals"].items()}
        if r["status"] == "OPTIMAL":
            p["result"].update(x=r["x"], y=r["y"], b=r["b"])
    for k in (
        "accounting",
        "hourly",
        "checks",
        "sensitivity",
        "calibrated_promise",
        "preference_proposal",
        "safety_risk_monitor",
        "diagnosis_fixes",
        "data_quality",
        "feature_selection",
        "audit_anomaly",
        "insight_card_order",
        "drift_health",
    ):
        if k in ctx:
            p[k] = ctx[k]
    if "market_signals" in ctx:
        ms = ctx["market_signals"]
        p["market_signals"] = {
            "price_source": ms.get("price_source"),
            "carbon_source": ms.get("carbon_source"),
            "method": ms.get("method"),
        }
    if "risk_analysis" in ctx:
        ra = ctx["risk_analysis"]
        sc = ra["scenarios"]
        p["risk_analysis"] = {
            "risk_level": ra["risk_level"],
            "high_uncertainty": ra["high_uncertainty"],
            "n_scenarios": sc["n_scenarios"],
            "p05_load": sc["p05_load"],
            "p10_load": sc["p10_load"],
            "p50_load": sc["p50_load"],
            "p90_load": sc["p90_load"],
            "p95_load": sc["p95_load"],
            "scenario_pass_rate_pct": ra["robust_result"].get("scenario_pass_rate_pct"),
            "batch_locked_for_risk": ra["robust_result"].get("batch_locked_for_risk"),
            "price_of_robustness": ra.get("price_of_robustness", []),
        }
    if "rl_proposal" in ctx:
        rlp = ctx["rl_proposal"]
        p["rl_proposal"] = {
            "raw_limits_ok": bool(rlp.get("raw_limits_ok")),
            "projected_status": rlp.get("projected_status"),
            "projected_accounting": rlp.get("projected_accounting"),
            "solve_ms": rlp.get("solve_ms"),
        }
    if "negotiation" in ctx:
        neg = ctx["negotiation"]
        p["negotiation"] = {
            "status": neg["status"],
            "pareto_front": neg["pareto_front"],
            "transcript": neg["transcript"],
            "agreed": neg["agreed"],
            "vetoed": neg["vetoed"],
            "rounds": neg["rounds"],
        }
    if ctx.get("measured"):
        mm = ctx["measured"]
        p["measured"] = {
            "real": mm["real"],
            "ideal": mm["ideal"],
            "real_x": mm["real_x"],
            "actual_x0": mm["actual_x0"],
            "limits_ok": mm["limits_ok"],
        }
    if ctx.get("parent_id"):
        p["parent_run_id"] = ctx["parent_id"]
    return p


def _restore_parent(ctx: dict, parent: dict) -> None:
    """For a studio revision: reuse the parent's data and forecast, re-run optimization onward."""
    pp = parent["payload"]
    fc = pp["forecast"]
    f = store.frame(fc["forecast"])
    f["timestamp"] = pd.to_datetime(f["timestamp"])
    ctx["fc"] = {**fc, "forecast": f}
    ctx["dataset_hash"] = parent.get("dataset_hash")
    ctx["day"] = pd.Timestamp(parent["forecast_date"])
    ctx["shutdown"] = pp.get("shutdown")
    ctx["signal_source"] = pp.get("signal_source")
    day = pp["day"]
    ctx["ext"] = pd.DataFrame(
        {
            "timestamp": f["timestamp"],
            "electricity_price_usd_kwh": day["price"],
            "carbon_intensity_gco2_kwh": day["carbon"],
            **{k: v for k, v in day["limits"].items()},
        }
    )


def revise(parent_run_id: str, config: dict, on_update=None, source: str = "studio") -> dict:
    """Re-solve a stored run with a new configuration (Optimization studio / what-if / safety test)."""
    parent = store.get_run(parent_run_id)
    req = Request(
        raw=pd.DataFrame(),
        mapping=parent["payload"].get("mapping", {}),
        dataset_name=parent["dataset_name"],
        forecast_day=parent["forecast_date"],
        config=config,
        source=source,
        parent=parent,
    )
    return run(req, on_update)


def day_inputs(run: dict) -> dict:
    """Load, price, carbon, limits and actual for the run's forecast day (for live re-solves)."""
    p = run["payload"]
    fc = store.frame(p["forecast"]["forecast"])
    return {
        "load": np.asarray(p["day"]["load"], float),
        "price": np.asarray(p["day"]["price"], float),
        "carbon": np.asarray(p["day"]["carbon"], float),
        "limits": p["day"]["limits"],
        "actual": fc["actual_kwh"].astype(float).values,
        "forecast": fc,
    }

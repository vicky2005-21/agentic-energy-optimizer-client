"""Diagnosis Agent — slack-variable minimal relaxation for infeasible configurations (Sec 7.6).

When Optimization or Safety blocks a run, this agent computes the smallest change(s)
that make the configuration feasible (using precheck conflict resolution + a CVXPY LP
with non-negative slack variables), verifies every candidate fix against `S.solve()` and
deterministic `S.safety_check()`, and ranks fixes by learned engineering acceptability.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cvxpy as cp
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
from src.product import scheduler as S

DEFAULT_ACCEPTABILITY = {
    "batch_window": 0.90,
    "unavailable_hours": 0.85,
    "energy_tolerance_pct": 0.82,
    "flexible_pct": 0.78,
    "peak_cap_kwh": 0.72,
    "ramp_kwh": 0.68,
    "min_load_kwh": 0.65,
    "max_load_kwh": 0.55,
    "combined_slack_relaxation": 0.50,
}


def _verify_fix(cfg: S.FacilityConfig, load: np.ndarray, price: np.ndarray, carbon: np.ndarray) -> bool:
    """Confirm that a proposed config passes precheck, LP/MILP solve, AND deterministic safety_check."""
    if S.precheck(cfg):
        return False
    s = S.day_signals(cfg, load, price, carbon)
    res = S.solve(cfg, s)
    if res["status"] != "OPTIMAL":
        return False
    ck = S.safety_check(cfg, s, res)
    applied = ck[ck.status != "N/A"]
    return bool((applied.status == "PASS").all())


def _slack_lp_relaxation(
    cfg: S.FacilityConfig,
    load: np.ndarray,
    price: np.ndarray,
    carbon: np.ndarray,
) -> dict[str, float]:
    """Solve a minimum-weighted-slack LP to quantify exact minimal bound relaxations."""
    s = S.day_signals(cfg, load, price, carbon)
    N = s["N"]
    b = s["B0"] if cfg.batch_enabled else np.zeros(24)
    f, tol = cfg.flexible_pct / 100.0, cfg.energy_tolerance_pct / 100.0

    y = cp.Variable(24, nonneg=True)
    x = y + b
    s_min = cp.Variable(nonneg=True)
    s_max = cp.Variable(nonneg=True)
    s_peak = cp.Variable(nonneg=True)
    s_ramp = cp.Variable(nonneg=True)
    s_flex = cp.Variable(nonneg=True)
    s_eband = cp.Variable(nonneg=True)

    cons = [
        x >= cfg.min_load_kwh - s_min,
        x <= cfg.max_load_kwh + s_max,
        x <= cfg.peak_cap_kwh + s_peak,
        x[1:] - x[:-1] <= cfg.ramp_kwh + s_ramp,
        x[:-1] - x[1:] <= cfg.ramp_kwh + s_ramp,
        y >= (1.0 - f) * N - s_flex,
        y <= (1.0 + f) * N + s_flex,
        cp.sum(y) <= (1.0 + tol) * N.sum() + s_eband,
        cp.sum(y) >= (1.0 - tol) * N.sum() - s_eband,
    ]
    scale = max(float(np.mean(load)), 1.0)
    obj = cp.Minimize(
        (2.0 * s_max + 1.5 * s_min + 1.2 * s_peak + 1.2 * s_ramp + 1.0 * s_flex + 0.5 * s_eband) / scale
    )
    prob = cp.Problem(obj, cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        prob.solve(solver=cp.SCS)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        return {}
    return {
        "min_load_drop": float(max(s_min.value or 0.0, 0.0)),
        "max_load_raise": float(max(s_max.value or 0.0, 0.0)),
        "peak_cap_raise": float(max(s_peak.value or 0.0, 0.0)),
        "ramp_raise": float(max(s_ramp.value or 0.0, 0.0)),
        "flex_kwh": float(max(s_flex.value or 0.0, 0.0)),
        "eband_kwh": float(max(s_eband.value or 0.0, 0.0)),
    }


def propose_minimal_fixes(
    cfg: S.FacilityConfig,
    load: np.ndarray,
    price: np.ndarray,
    carbon: np.ndarray,
    acceptability: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Generate and verify minimal feasible fixes ranked by engineering acceptability (Sec 7.6)."""
    acc = dict(DEFAULT_ACCEPTABILITY)
    if acceptability:
        acc.update(acceptability)

    base_d = cfg.to_dict()
    L = np.asarray(load, dtype=float)
    candidates: list[dict[str, Any]] = []

    # 1. Resolve hard precheck contradictions cleanly first
    pre_fixed = dict(base_d)
    pre_changes: dict[str, Any] = {}
    if pre_fixed["min_load_kwh"] > pre_fixed["max_load_kwh"]:
        target_min = round(min(float(L.min()) * 0.95, float(pre_fixed["max_load_kwh"]) * 0.8), 2)
        pre_changes["min_load_kwh"] = max(0.0, target_min)
        pre_fixed["min_load_kwh"] = pre_changes["min_load_kwh"]
    if pre_fixed["peak_cap_kwh"] < pre_fixed["min_load_kwh"]:
        pre_changes["peak_cap_kwh"] = round(max(float(pre_fixed["min_load_kwh"]) * 1.1, float(L.max()) * 1.05), 2)
        pre_fixed["peak_cap_kwh"] = pre_changes["peak_cap_kwh"]
    if pre_fixed["ramp_kwh"] <= 0:
        pre_changes["ramp_kwh"] = round(max(float(np.max(np.abs(np.diff(L)))) * 1.1, 10.0), 2)
        pre_fixed["ramp_kwh"] = pre_changes["ramp_kwh"]
    if pre_fixed["batch_enabled"]:
        dur = int(pre_fixed["batch_duration_h"])
        if pre_fixed["batch_latest_finish"] - pre_fixed["batch_earliest_start"] < dur:
            pre_changes["batch_earliest_start"] = 0
            pre_changes["batch_latest_finish"] = 24
            pre_fixed["batch_earliest_start"] = 0
            pre_fixed["batch_latest_finish"] = 24
        if pre_fixed["batch_power_kw"] > min(pre_fixed["max_load_kwh"], pre_fixed["peak_cap_kwh"]):
            cap_needed = round(max(float(pre_fixed["batch_power_kw"]), float(L.max())) * 1.05, 2)
            pre_changes["max_load_kwh"] = max(float(pre_fixed["max_load_kwh"]), cap_needed)
            pre_changes["peak_cap_kwh"] = max(float(pre_fixed["peak_cap_kwh"]), cap_needed)
            pre_fixed["max_load_kwh"] = pre_changes["max_load_kwh"]
            pre_fixed["peak_cap_kwh"] = pre_changes["peak_cap_kwh"]
        if pre_fixed["batch_movable"] and not S.allowed_starts(S.FacilityConfig.from_dict(pre_fixed)):
            pre_changes["unavailable_hours"] = []
            pre_fixed["unavailable_hours"] = []

    if pre_changes:
        c_try = S.FacilityConfig.from_dict(pre_fixed)
        if _verify_fix(c_try, L, price, carbon):
            key = next(iter(pre_changes))
            candidates.append(
                {
                    "fix_type": key if key in acc else "batch_window",
                    "changes": pre_changes,
                    "config": c_try.to_dict(),
                    "acceptability": float(acc.get(key, 0.75)),
                    "feasible": True,
                    "description": "Resolve configuration contradiction: " + ", ".join(f"{k}={v}" for k, v in pre_changes.items()),
                }
            )

    # 2. Slack-LP minimal relaxation from pre_fixed
    work_cfg = S.FacilityConfig.from_dict(pre_fixed)
    slacks = _slack_lp_relaxation(work_cfg, L, price, carbon)

    # Try targeted single-family fixes based on slack LP
    single_trials: list[tuple[str, dict[str, Any], str]] = []
    if slacks.get("peak_cap_raise", 0.0) > 1e-4:
        new_pk = round(work_cfg.peak_cap_kwh + slacks["peak_cap_raise"] + 1.0, 2)
        single_trials.append(("peak_cap_kwh", {"peak_cap_kwh": new_pk}, f"Raise peak demand cap to {new_pk:,.1f} kWh"))
    if slacks.get("max_load_raise", 0.0) > 1e-4:
        new_mx = round(work_cfg.max_load_kwh + slacks["max_load_raise"] + 1.0, 2)
        new_pk = max(work_cfg.peak_cap_kwh, new_mx) if slacks.get("peak_cap_raise", 0.0) > 1e-4 else work_cfg.peak_cap_kwh
        upd = {"max_load_kwh": new_mx, **({"peak_cap_kwh": new_pk} if new_pk != work_cfg.peak_cap_kwh else {})}
        single_trials.append(("max_load_kwh", upd, f"Raise maximum operating load to {new_mx:,.1f} kWh"))
    if slacks.get("min_load_drop", 0.0) > 1e-4:
        new_mn = round(max(0.0, work_cfg.min_load_kwh - slacks["min_load_drop"] - 1.0), 2)
        single_trials.append(("min_load_kwh", {"min_load_kwh": new_mn}, f"Lower minimum operating load to {new_mn:,.1f} kWh"))
    if slacks.get("ramp_raise", 0.0) > 1e-4:
        new_rp = round(work_cfg.ramp_kwh + slacks["ramp_raise"] + 1.0, 2)
        single_trials.append(("ramp_kwh", {"ramp_kwh": new_rp}, f"Raise ramp limit to {new_rp:,.1f} kWh/h"))
    if work_cfg.flexible_pct < 35.0:
        single_trials.append(("flexible_pct", {"flexible_pct": 35.0}, "Increase hourly flexibility allowance to 35%"))
    if work_cfg.unavailable_hours:
        single_trials.append(("unavailable_hours", {"unavailable_hours": []}, "Clear conflicting unavailable-equipment hours"))

    for fix_type, delta, desc in single_trials:
        merged = {**pre_fixed, **delta}
        c_try = S.FacilityConfig.from_dict(merged)
        if _verify_fix(c_try, L, price, carbon):
            candidates.append(
                {
                    "fix_type": fix_type,
                    "changes": {**pre_changes, **delta},
                    "config": c_try.to_dict(),
                    "acceptability": float(acc.get(fix_type, 0.65)),
                    "feasible": True,
                    "description": desc,
                }
            )

    # 3. Combined minimal slack relaxation (guaranteed feasible fallback whenever load is finite)
    if not candidates:
        comb = dict(pre_fixed)
        comb["min_load_kwh"] = round(min(float(comb["min_load_kwh"]), float(L.min()) * 0.95), 2)
        comb["max_load_kwh"] = round(max(float(comb["max_load_kwh"]), float(L.max()) * 1.05 + float(comb["batch_power_kw"])), 2)
        comb["peak_cap_kwh"] = round(max(float(comb["peak_cap_kwh"]), float(L.max()) * 1.05 + float(comb["batch_power_kw"])), 2)
        comb["ramp_kwh"] = round(max(float(comb["ramp_kwh"]), float(np.max(np.abs(np.diff(L)))) * 1.15 + float(comb["batch_power_kw"])), 2)
        comb["batch_earliest_start"] = 0
        comb["batch_latest_finish"] = 24
        comb["unavailable_hours"] = []
        c_try = S.FacilityConfig.from_dict(comb)
        if _verify_fix(c_try, L, price, carbon):
            diff_keys = {k: comb[k] for k in comb if comb[k] != base_d.get(k)}
            candidates.append(
                {
                    "fix_type": "combined_slack_relaxation",
                    "changes": diff_keys,
                    "config": c_try.to_dict(),
                    "acceptability": float(acc.get("combined_slack_relaxation", 0.50)),
                    "feasible": True,
                    "description": "Combined minimal relaxation to restore feasibility: "
                    + ", ".join(f"{k}={v}" for k, v in diff_keys.items()),
                }
            )

    # Rank highest engineering acceptability first, fewer changed keys as tie-breaker
    candidates.sort(key=lambda c: (c["acceptability"], -len(c["changes"])), reverse=True)
    return candidates


class DiagnosisAgent(BaseAgent):
    """Computes minimum-relaxation feasible fixes for blocked/infeasible schedules (Sec 7.6)."""

    name = "Diagnosis Agent"
    legacy_name = "Diagnosis Agent"
    version = "1.0.0"
    depends_on = ["Safety Agent"]
    role = "Diagnose infeasibility with slack LP and rank minimal feasible fixes by acceptability"
    inputs = ["infeasible facility config", "24h load/price/carbon", "past engineer fix acceptances"]
    outputs = ["ranked feasible relaxation suggestions", "minimal-fix REQUEST message"]
    learns = True
    uses_memory = True
    reward_spec = "+1 when engineer accepts the top suggested fix, -1 when rejected"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "acceptability": dict(DEFAULT_ACCEPTABILITY),
            "step_size": 0.08,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        req = ctx.get("req")
        plant = req.dataset_name if req is not None else "facility"
        res = ctx.get("result") or {}
        blocked = res.get("status") != "OPTIMAL" or bool(ctx.get("safety_vetoed", False))
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"blocked": blocked, "reasons": list(res.get("reasons") or [])},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=self.memory.recall(similar_to={"plant_key": plant}, k=3, exclude_run_id=run_id),
            facts=self.memory.facts(plant_key=plant),
            summary={"plant_key": plant, "blocked": blocked},
        )

    def decide(self, obs: Observation) -> Decision:
        if not obs.context.get("blocked", False):
            opt = Option(name="no_diagnosis_needed", params={}, score=1.0, rationale="Schedule is feasible.")
            return Decision(chosen=opt, options=[opt], confidence=1.0, reason="Plan passed; no relaxation needed.")
        opt = Option(
            name="slack_lp_minimal_relaxation",
            params={"acceptability": dict(self.policy.params.get("acceptability") or DEFAULT_ACCEPTABILITY)},
            score=1.0,
            rationale="Solve slack-variable LP and verify candidate minimal fixes.",
        )
        return Decision(
            chosen=opt,
            options=[opt],
            confidence=0.90,
            reason="Plan is infeasible/blocked; compute and verify minimal feasible relaxation.",
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        if decision.chosen.name == "no_diagnosis_needed":
            return ActionResult(status="SUCCESS", outputs="Plan feasible; no diagnosis required.", data={"fixes": []})

        cfg = ctx["cfg"]
        load = ctx["load"]
        price = ctx["price"]
        carbon = ctx["carbon"]
        fixes = propose_minimal_fixes(cfg, load, price, carbon, acceptability=decision.chosen.params.get("acceptability"))
        ctx["diagnosis_fixes"] = fixes

        if not fixes:
            return ActionResult(status="SUCCESS", outputs="No feasible relaxation found.", data={"fixes": []})

        top = fixes[0]
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["AdaptiveOrchestrator", "Mediator Agent", "Optimization Agent"],
            msg_type=MessageType.REQUEST,
            payload={"top_fix": top, "n_fixes": len(fixes)},
            round_num=int(ctx.get("round", 1)),
        )
        return ActionResult(
            status="SUCCESS",
            outputs=f"Proposed {len(fixes)} verified fix(es); top: {top['description']}.",
            data={"top_fix_type": top["fix_type"], "n_fixes": len(fixes), "top_changes": top["changes"]},
            messages=[msg],
            request_replan=bool(ctx.get("allow_diagnosis_replan", False)),
            replan_reason=f"Apply minimal relaxation ({top['fix_type']})",
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        accepted = outcome.get("diagnosis_fix_accepted")
        if accepted is None:
            return None
        fix_type = outcome.get("diagnosis_fix_type") or (episode.get("outputs") or {}).get("top_fix_type")
        score = 1.0 if bool(accepted) else -1.0
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=score,
            components={"accepted": float(bool(accepted)), "fix_type": fix_type or "unknown"},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update engineering acceptability ranking weights from accepted/rejected fixes."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        acc = dict(params.get("acceptability") or DEFAULT_ACCEPTABILITY)
        lr = float(params.get("step_size", 0.08))
        new_count = 0
        new_seen = list(seen)

        for ep in episodes:
            ep_id = ep.get("episode_id")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or ep.get("reward") is None:
                continue
            ft = comp.get("fix_type")
            if not ft or ft == "unknown":
                continue
            delta = lr if float(ep["reward"]) > 0 else -lr
            acc[ft] = round(float(np.clip(acc.get(ft, 0.5) + delta, 0.05, 0.99)), 4)
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1

        if new_count == 0:
            return None

        new_params = {
            **params,
            "acceptability": acc,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "acceptability": acc},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        return upd

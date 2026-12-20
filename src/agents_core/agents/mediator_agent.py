"""Mediator Agent — Pareto front & safety-vetoed Nash bargaining protocol (Sec 7.3, C2).

Replaces a single fixed 50/50 weighting with explicit multi-agent negotiation between
Cost (finance), Carbon (sustainability), and Production (operations):
1. Computes a ~10-point Pareto front across cost saving, CO2 reduction, and production
   stability via epsilon-constraint / multi-objective sweeps (every point verified by
   deterministic `scheduler.safety_check` per GR-2).
2. Runs weighted Nash bargaining (`disagreement point = unoptimized baseline`) over up to
   3 bounded rounds of PROPOSAL / CRITIQUE / ACCEPT messages on the MessageBus (AG-3.2).
3. Submits the agreed plan to the deterministic Safety Agent (`REQUEST`); Safety holds
   an absolute veto (`REJECT`, GR-2).
4. Learns per-plant stakeholder bargaining weights `(w_cost, w_carbon, w_production)`
   from which compromises the engineer approves.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import cvxpy as cp
import numpy as np

from src.agents_core.agents.carbon_agent import CarbonAgent
from src.agents_core.agents.cost_agent import CostAgent
from src.agents_core.agents.production_agent import ProductionAgent, production_score
from src.agents_core.base import BaseAgent
from src.agents_core.bus import MessageBus
from src.agents_core.types import (
    ActionResult,
    Decision,
    Message,
    MessageType,
    Observation,
    Option,
    PolicyUpdate,
    RewardRecord,
)
from src.product import scheduler as S


def _solve_tradeoff_point(
    cfg: S.FacilityConfig,
    s: dict[str, Any],
    w_cost: float,
    w_carbon: float,
    w_stab: float,
    energy_neutral: bool = False,
    lock_batch: bool = False,
) -> dict[str, Any] | None:
    """Solve one feasible point on the cost / carbon / production-stability frontier."""
    c_pt = S.FacilityConfig.from_dict(
        {
            **cfg.to_dict(),
            "mode": "custom",
            "cost_weight": float(np.clip(w_cost / max(w_cost + w_carbon, 1e-6), 0.0, 1.0)),
            "energy_tolerance_pct": 0.0 if energy_neutral else cfg.energy_tolerance_pct,
            "batch_movable": False if lock_batch else cfg.batch_movable,
        }
    )
    if S.precheck(c_pt):
        return None
    N, p, c, X0 = s["N"], s["p"], s["c"], s["X0"]
    f, tol = c_pt.flexible_pct / 100.0, c_pt.energy_tolerance_pct / 100.0
    y = cp.Variable(24)
    cons: list[Any] = []
    integer = False
    z = None
    starts: list[int] = []
    if c_pt.batch_enabled and c_pt.batch_movable:
        starts = S.allowed_starts(c_pt)
        if not starts:
            return None
        z = cp.Variable(len(starts), boolean=True)
        M = np.zeros((24, len(starts)))
        for j, k in enumerate(starts):
            M[k : k + c_pt.batch_duration_h, j] = c_pt.batch_power_kw
        b = M @ z
        cons.append(cp.sum(z) == 1)
        integer = True
    else:
        b = s["B0"]

    x = y + b
    cons += [
        x >= c_pt.min_load_kwh,
        x <= c_pt.max_load_kwh,
        x <= c_pt.peak_cap_kwh,
        x[1:] - x[:-1] <= c_pt.ramp_kwh,
        x[:-1] - x[1:] <= c_pt.ramp_kwh,
        y >= (1.0 - f) * N,
        y <= (1.0 + f) * N,
        cp.sum(y) <= (1.0 + tol) * N.sum(),
        cp.sum(y) >= (1.0 - tol) * N.sum(),
    ]
    un = [h for h in c_pt.unavailable_hours if 0 <= h < 24]
    if un:
        cons.append(y[un] <= N[un])

    p_ref = max(float(X0.sum() * np.mean(np.abs(p))), 1e-9)
    c_ref = max(float(c @ X0), 1e-9)
    n_ref = max(float(N.sum()), 1e-9)
    obj = cp.Minimize(
        w_cost * (p @ x) / p_ref
        + w_carbon * (c @ x) / c_ref
        + w_stab * cp.norm1(y - N) / n_ref
    )
    prob = cp.Problem(obj, cons)
    status = S._solve(prob, integer)
    if status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return None

    yv = np.clip(np.asarray(y.value, dtype=float), 0.0, None)
    if z is not None:
        bstart = starts[int(np.argmax(z.value))]
        bv = S.batch_profile(c_pt, bstart)
    else:
        bstart = c_pt.batch_usual_start if c_pt.batch_enabled else None
        bv = np.asarray(s["B0"], dtype=float)
    res = {
        "status": "OPTIMAL",
        "y": yv,
        "b": bv,
        "x": yv + bv,
        "batch_start": bstart,
        "solve_ms": 0.0,
        "solver": "HiGHS (negotiation)" if integer else "Clarabel (negotiation)",
        "objective": float(prob.value),
        "reasons": [],
    }
    # Deterministic safety verification against ORIGINAL `cfg` (GR-2)
    ck = S.safety_check(cfg, s, res)
    applied = ck[ck.status != "N/A"]
    if not (applied.status == "PASS").all():
        return None
    acc = S.account(res["x"], X0, p, c)
    pscore = production_score(res["x"], X0, bstart, cfg.batch_usual_start, cfg.batch_enabled)
    return {
        "result": res,
        "accounting": acc,
        "cost_savings_usd": float(acc["cost_savings_usd"]),
        "cost_savings_pct": float(acc["cost_savings_pct"]),
        "co2_avoided_kg": float(acc["co2_avoided_kg"]),
        "co2_reduction_pct": float(acc["co2_reduction_pct"]),
        "production_score": pscore,
        "w_cost": float(w_cost),
        "w_carbon": float(w_carbon),
        "w_stab": float(w_stab),
        "energy_neutral": bool(energy_neutral),
        "lock_batch": bool(lock_batch),
    }


def _filter_pareto_nondominated(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep strictly non-dominated points over `(cost_savings_usd, co2_avoided_kg, production_score)`."""
    eps = 1e-4
    # Deduplicate near-identical points first
    uniq: list[dict[str, Any]] = []
    for pt in points:
        dup = False
        for u in uniq:
            if (
                abs(pt["cost_savings_usd"] - u["cost_savings_usd"]) < 1e-3
                and abs(pt["co2_avoided_kg"] - u["co2_avoided_kg"]) < 1e-2
                and abs(pt["production_score"] - u["production_score"]) < 1e-3
            ):
                dup = True
                break
        if not dup:
            uniq.append(pt)

    front: list[dict[str, Any]] = []
    for i, a in enumerate(uniq):
        dominated = False
        for j, b in enumerate(uniq):
            if i == j:
                continue
            ge_all = (
                b["cost_savings_usd"] >= a["cost_savings_usd"] - eps
                and b["co2_avoided_kg"] >= a["co2_avoided_kg"] - eps
                and b["production_score"] >= a["production_score"] - eps
            )
            gt_one = (
                b["cost_savings_usd"] > a["cost_savings_usd"] + eps
                or b["co2_avoided_kg"] > a["co2_avoided_kg"] + eps
                or b["production_score"] > a["production_score"] + eps
            )
            if ge_all and gt_one:
                dominated = True
                break
        if not dominated:
            front.append(a)
    front.sort(key=lambda pt: pt["cost_savings_usd"], reverse=True)
    return front


def compute_pareto_front(
    cfg: S.FacilityConfig,
    load: np.ndarray,
    price: np.ndarray,
    carbon: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute ~10 feasible Pareto-optimal schedules trading off cost, carbon, and production stability."""
    s = S.day_signals(cfg, load, price, carbon)
    grid = [
        # Pure & trade-off cost vs carbon points
        (1.00, 0.00, 0.00, False, False, "Cost ideal"),
        (0.85, 0.15, 0.00, False, False, "Cost-heavy"),
        (0.70, 0.30, 0.00, False, False, "Cost-lean"),
        (0.50, 0.50, 0.00, False, False, "Balanced 50/50"),
        (0.30, 0.70, 0.00, False, False, "Carbon-lean"),
        (0.15, 0.85, 0.00, False, False, "Carbon-heavy"),
        (0.00, 1.00, 0.00, False, False, "Carbon ideal"),
        # Production-protective & energy-neutral frontier points
        (0.50, 0.50, 0.08, True, False, "Energy-neutral balanced"),
        (0.45, 0.45, 0.25, True, True, "Low-disruption fixed batch"),
        (0.10, 0.10, 1.00, True, True, "Production ideal"),
    ]
    pts: list[dict[str, Any]] = []
    for wc, wcb, ws, en, lb, lbl in grid:
        pt = _solve_tradeoff_point(cfg, s, wc, wcb, ws, energy_neutral=en, lock_batch=lb)
        if pt is not None:
            pt["label"] = lbl
            pts.append(pt)
    return _filter_pareto_nondominated(pts)


def select_nash_bargaining_point(
    front: list[dict[str, Any]],
    weights: dict[str, float],
) -> dict[str, Any]:
    """Select the weighted Nash bargaining solution on the Pareto front (baseline = disagreement point)."""
    if not front:
        raise ValueError("Cannot run Nash bargaining on an empty Pareto front.")
    ideal_cost = max(max(pt["cost_savings_usd"] for pt in front), 1e-6)
    ideal_co2 = max(max(pt["co2_avoided_kg"] for pt in front), 1e-6)
    min_prod = min(pt["production_score"] for pt in front)
    max_prod = max(pt["production_score"] for pt in front)
    prod_span = max(max_prod - min_prod, 1e-3)

    wc = max(float(weights.get("cost", 1.0 / 3.0)), 0.05)
    wcb = max(float(weights.get("carbon", 1.0 / 3.0)), 0.05)
    wp = max(float(weights.get("production", 1.0 / 3.0)), 0.05)
    tot = wc + wcb + wp
    wc, wcb, wp = wc / tot, wcb / tot, wp / tot

    eps = 1e-3
    best_pt = front[0]
    best_log_nash = -1e18
    for pt in front:
        u_cost = float(np.clip(max(0.0, pt["cost_savings_usd"]) / ideal_cost, 0.0, 1.0))
        u_carbon = float(np.clip(max(0.0, pt["co2_avoided_kg"]) / ideal_co2, 0.0, 1.0))
        u_prod = float(np.clip((pt["production_score"] - min_prod) / prod_span, 0.0, 1.0)) if max_prod > min_prod else pt["production_score"]
        log_nash = wc * math.log(u_cost + eps) + wcb * math.log(u_carbon + eps) + wp * math.log(u_prod + eps)
        pt["utilities"] = {"cost": round(u_cost, 4), "carbon": round(u_carbon, 4), "production": round(u_prod, 4)}
        pt["nash_score"] = round(math.exp(log_nash), 4)
        if log_nash > best_log_nash:
            best_log_nash = log_nash
            best_pt = pt
    return best_pt


class MediatorAgent(BaseAgent):
    """Coordinates Pareto-front Nash bargaining across Cost, Carbon, and Production with Safety veto (7.3)."""

    name = "Mediator Agent"
    legacy_name = "Mediator Agent"
    version = "1.0.0"
    depends_on = ["Cost Agent", "Carbon Agent", "Production Agent"]
    role = "Compute Pareto front, run bounded Nash bargaining (<=3 rounds), respect Safety veto, learn weights"
    inputs = ["stakeholder proposals", "facility config", "24h forecast/price/carbon", "past compromise approvals"]
    outputs = ["Pareto front (~10 points)", "Nash-agreed schedule", "negotiation transcript", "learned stakeholder weights"]
    learns = True
    uses_memory = True
    reward_spec = "r = approve (1 or 0) + realised saving share when known"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "weights": {"cost": 0.40, "carbon": 0.35, "production": 0.25},
            "max_rounds": 3,
            "lr": 0.08,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        req = ctx.get("req")
        plant = req.dataset_name if req is not None else "facility"
        day_str = str(ctx["day"].date()) if "day" in ctx else None
        recalled = self.memory.recall(
            similar_to={"plant_key": plant},
            k=5,
            before_date=day_str,
            exclude_run_id=run_id,
        )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"plant_key": plant, "n_proposals": len(ctx.get("negotiation_proposals") or {})},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=plant),
            summary={"plant_key": plant, "forecast_date": day_str, "recalled_count": len(recalled)},
        )

    def decide(self, obs: Observation) -> Decision:
        w = dict(self.policy.params.get("weights") or {"cost": 0.40, "carbon": 0.35, "production": 0.25})
        max_r = int(self.policy.params.get("max_rounds", 3))
        opt = Option(
            name="nash_bargaining_pareto",
            params={"weights": w, "max_rounds": max_r},
            score=1.0,
            rationale=f"Run <= {max_r}-round Nash bargaining on Pareto front with weights {w}.",
        )
        return Decision(
            chosen=opt,
            options=[opt],
            confidence=0.90,
            reason=f"Mediate Pareto Nash bargaining (cost={w['cost']:.2f}, carbon={w['carbon']:.2f}, prod={w['production']:.2f}).",
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        cfg: S.FacilityConfig = ctx["cfg"]
        load = ctx["load"]
        price = ctx["price"]
        carbon = ctx["carbon"]
        run_id = ctx["run_id"]
        max_rounds = min(int(decision.chosen.params.get("max_rounds", 3)), 3)

        front = compute_pareto_front(cfg, load, price, carbon)
        if not front:
            msg = self.make_message(
                run_id=run_id,
                receivers=["Safety Agent", "Diagnosis Agent", "AdaptiveOrchestrator"],
                msg_type=MessageType.WARN,
                payload={"reason": "empty_pareto_front"},
                round_num=1,
            )
            ctx["negotiation"] = {"status": "BLOCKED", "pareto_front": [], "transcript": [], "agreed": None, "vetoed": True}
            return ActionResult(status="BLOCKED", outputs="No feasible Pareto schedule found.", data={"n_pareto": 0}, messages=[msg])

        ideal_cost = max(pt["cost_savings_usd"] for pt in front)
        ideal_co2 = max(pt["co2_avoided_kg"] for pt in front)

        cost_ag = CostAgent(connect_fn=self.memory._connect_fn)
        carb_ag = CarbonAgent(connect_fn=self.memory._connect_fn)
        prod_ag = ProductionAgent(connect_fn=self.memory._connect_fn)

        round_weights = dict(decision.chosen.params["weights"])
        transcript: list[dict[str, Any]] = []
        messages: list[Message] = []
        agreed = front[0]

        for rnum in range(1, max_rounds + 1):
            cand = select_nash_bargaining_point(front, round_weights)
            agreed = cand
            messages.append(
                self.make_message(
                    run_id=run_id,
                    receivers=["Cost Agent", "Carbon Agent", "Production Agent"],
                    msg_type=MessageType.PROPOSAL,
                    payload={
                        "round": rnum,
                        "label": cand["label"],
                        "cost_savings_usd": round(cand["cost_savings_usd"], 3),
                        "co2_avoided_kg": round(cand["co2_avoided_kg"], 2),
                        "production_score": cand["production_score"],
                        "nash_score": cand["nash_score"],
                    },
                    round_num=rnum,
                )
            )
            c_ok, c_txt = cost_ag.critique(cand, ideal_cost)
            cb_ok, cb_txt = carb_ag.critique(cand, ideal_co2)
            p_ok, p_txt = prod_ag.critique(cand)

            round_entry = {
                "round": rnum,
                "candidate_label": cand["label"],
                "weights": {k: round(v, 3) for k, v in round_weights.items()},
                "cost_savings_usd": round(cand["cost_savings_usd"], 3),
                "co2_avoided_kg": round(cand["co2_avoided_kg"], 2),
                "production_score": cand["production_score"],
                "nash_score": cand["nash_score"],
                "responses": {
                    "Cost Agent": {"accepted": c_ok, "detail": c_txt},
                    "Carbon Agent": {"accepted": cb_ok, "detail": cb_txt},
                    "Production Agent": {"accepted": p_ok, "detail": p_txt},
                },
            }
            transcript.append(round_entry)

            for ag_name, ok_flag, txt in (
                ("Cost Agent", c_ok, c_txt),
                ("Carbon Agent", cb_ok, cb_txt),
                ("Production Agent", p_ok, p_txt),
            ):
                messages.append(
                    Message(
                        run_id=run_id,
                        sender=ag_name,
                        receivers=[self.name],
                        msg_type=MessageType.ACCEPT if ok_flag else MessageType.CRITIQUE,
                        payload={"round": rnum, "detail": txt},
                        round=rnum,
                    )
                )

            if c_ok and cb_ok and p_ok:
                break
            # Adjust round weights gently toward dissenting stakeholder(s)
            if not c_ok:
                round_weights["cost"] += 0.12
            if not cb_ok:
                round_weights["carbon"] += 0.12
            if not p_ok:
                round_weights["production"] += 0.12
            s_w = sum(round_weights.values())
            round_weights = {k: v / s_w for k, v in round_weights.items()}

        # Mandatory deterministic Safety verification / veto (GR-2)
        s_nom = S.day_signals(cfg, load, price, carbon)
        ck = S.safety_check(cfg, s_nom, agreed["result"])
        applied = ck[ck.status != "N/A"]
        vetoed = not bool((applied.status == "PASS").all())
        messages.append(
            self.make_message(
                run_id=run_id,
                receivers=["Safety Agent"],
                msg_type=MessageType.REQUEST,
                payload={"action": "verify_negotiated_schedule", "label": agreed["label"]},
                round_num=len(transcript),
            )
        )
        messages.append(
            Message(
                run_id=run_id,
                sender="Safety Agent",
                receivers=[self.name],
                msg_type=MessageType.REJECT if vetoed else MessageType.ACCEPT,
                payload={"veto": vetoed, "label": agreed["label"]},
                round=len(transcript),
            )
        )

        # Serialize light Pareto front summary for UI-3
        front_summary = [
            {
                "label": pt["label"],
                "cost_savings_usd": round(pt["cost_savings_usd"], 3),
                "cost_savings_pct": round(pt["cost_savings_pct"], 3),
                "co2_avoided_kg": round(pt["co2_avoided_kg"], 2),
                "co2_reduction_pct": round(pt["co2_reduction_pct"], 3),
                "production_score": pt["production_score"],
                "nash_score": pt.get("nash_score", 0.0),
                "utilities": pt.get("utilities", {}),
                "is_nash": pt is agreed,
            }
            for pt in front
        ]
        ctx["negotiation"] = {
            "status": "BLOCKED" if vetoed else "OPTIMAL",
            "pareto_front": front_summary,
            "transcript": transcript,
            "agreed": {
                "label": agreed["label"],
                "cost_savings_usd": round(agreed["cost_savings_usd"], 3),
                "co2_avoided_kg": round(agreed["co2_avoided_kg"], 2),
                "production_score": agreed["production_score"],
                "nash_score": agreed["nash_score"],
                "utilities": agreed["utilities"],
                "weights_used": {k: round(v, 3) for k, v in round_weights.items()},
            },
            "agreed_result": None if vetoed else agreed["result"],
            "vetoed": vetoed,
            "rounds": len(transcript),
        }

        summary = (
            f"Negotiated '{agreed['label']}' on {len(front)}-point Pareto front in {len(transcript)} round(s): "
            f"cost ${agreed['cost_savings_usd']:,.2f}, CO2 {agreed['co2_avoided_kg']:,.1f} kg, "
            f"stability {agreed['production_score']:.2f}, Safety: {'VETOED' if vetoed else 'ACCEPT'}."
        )
        return ActionResult(
            status="BLOCKED" if vetoed else "SUCCESS",
            outputs=summary,
            data={
                "n_pareto": len(front),
                "rounds": len(transcript),
                "agreed_label": agreed["label"],
                "utilities": agreed["utilities"],
                "vetoed": vetoed,
            },
            messages=messages,
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        approved = outcome.get("approved")
        if approved is None:
            return None
        base = 1.0 if bool(approved) else 0.0
        sav_pct = float(outcome.get("realised_cost_savings_pct", 0.0))
        bonus = 0.2 * float(np.clip(sav_pct / 10.0, -0.5, 0.5)) if base > 0 else 0.0
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=base + bonus,
            components={
                "approved": base,
                "saving_bonus": bonus,
                "utilities": (episode.get("outputs") or {}).get("utilities") or {},
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update stakeholder bargaining weights from approved/rejected compromises."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        w = dict(params.get("weights") or {"cost": 0.40, "carbon": 0.35, "production": 0.25})
        lr = float(params.get("lr", 0.08))
        new_count = 0
        new_seen = list(seen)
        plant_key: str | None = None

        for ep in episodes:
            ep_id = ep.get("episode_id")
            comp = ep.get("reward_components") or {}
            utils = comp.get("utilities") or {}
            if not ep_id or ep_id in seen or not utils or ep.get("reward") is None:
                continue
            approved = float(comp.get("approved", 0.0)) > 0.5
            sign = 1.0 if approved else -1.0
            mean_u = float(np.mean([float(utils.get(k, 0.5)) for k in ("cost", "carbon", "production")]))
            for k in ("cost", "carbon", "production"):
                u_k = float(utils.get(k, 0.5))
                w[k] = max(0.08, float(w[k]) * math.exp(sign * lr * (u_k - mean_u)))
            tot = sum(w.values())
            w = {k: round(v / tot, 4) for k, v in w.items()}
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1
            if (ep.get("observation") or {}).get("plant_key"):
                plant_key = str(ep["observation"]["plant_key"])

        if new_count == 0:
            return None

        new_params = {
            **params,
            "weights": w,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "weights": w},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        if plant_key:
            self.memory.remember_fact(plant_key, "negotiation_weights", w, confidence=0.85)
        return upd

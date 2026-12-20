"""Optimization Agent (Phase 1 port; preference/negotiation learning added in Phases 2–3 — Sec 6.4)."""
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
    new_id,
)
from src.product import scheduler as S


class OptimizationAgent(BaseAgent):
    """Solves the day-ahead cost/carbon LP or MILP within all plant operating limits."""

    name = "Optimization Agent"
    legacy_name = "Optimization Agent"
    version = "1.0.0"
    depends_on = ["Forecasting Agent"]
    role = "Find the best schedule within every operating limit"
    inputs = ["24-hour forecast", "electricity prices", "carbon intensity", "facility configuration"]
    outputs = ["optimal schedule (x, y, b)", "batch start hour", "sensitivity table"]
    learns = False
    uses_memory = True
    reward_spec = "r = realised cost saving + lambda * realised CO2 saving - rejection penalty (0 if blocked)"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "default_mode": "balanced",
            "co2_reward_weight": 0.05,
            "rejection_penalty": 25.0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        req = ctx["req"]
        day = ctx["day"]
        run_id = ctx["run_id"]
        fc = ctx["fc"]["forecast"]
        day_rows = ctx["ext"][ctx["ext"]["timestamp"].dt.normalize() == day]
        price = day_rows["electricity_price_usd_kwh"].values.astype(float)
        carbon = day_rows["carbon_intensity_gco2_kwh"].values.astype(float)
        load = fc["forecast_kwh"].values.astype(float)
        limits = day_rows.iloc[0][["min_load_kwh", "max_load_kwh", "peak_cap_kwh", "ramp_limit_kwh"]].to_dict()
        cfg = S.FacilityConfig.from_dict(req.config) if req.config else S.default_config(load, limits)

        query = {
            "plant_key": req.dataset_name,
            "mode": cfg.mode,
            "is_weekend": int(day.dayofweek >= 5),
            "month": int(day.month),
        }
        recalled = self.memory.recall(
            similar_to=query, k=5, before_date=str(day.date()), exclude_run_id=run_id
        )
        inbox = bus.inbox(run_id, self.name)
        round_num = int(ctx.get("round", 1))
        critique_msg = None
        if ctx.get("revision_mode") and round_num >= 2:
            critiques = [m for m in inbox if m.msg_type == MessageType.CRITIQUE and m.round == round_num - 1]
            critique_msg = critiques[-1] if critiques else None

        parent_cand = None
        if ctx.get("revision_mode") and ctx.get("candidates"):
            parent_cand = ctx["candidates"][-1]

        return Observation(
            run_id=run_id,
            agent=self.name,
            round=round_num,
            context={
                "cfg": cfg,
                "price": price,
                "carbon": carbon,
                "load": load,
                "limits": limits,
                "revision_mode": bool(ctx.get("revision_mode", False)),
                "critique": critique_msg.payload if critique_msg is not None else None,
                "parent_restrictions": dict(parent_cand["restrictions"]) if parent_cand else {},
                "parent_energy_moved_kwh": float(parent_cand.get("energy_moved_kwh", 0.0)) if parent_cand else 0.0,
                "parent_candidate_id": parent_cand["candidate_id"] if parent_cand else None,
            },
            messages=inbox,
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=req.dataset_name),
            summary={
                "plant_key": req.dataset_name,
                "forecast_date": str(day.date()),
                "mode": cfg.mode,
                "flexible_pct": float(cfg.flexible_pct),
                "is_weekend": int(day.dayofweek >= 5),
                "month": int(day.month),
                "recalled_count": len(recalled),
                "round": round_num,
                "has_critique": critique_msg is not None,
            },
        )

    def decide(self, obs: Observation) -> Decision:
        cfg: S.FacilityConfig = obs.context["cfg"]
        if obs.context.get("revision_mode") and obs.round >= 2 and obs.context.get("critique"):
            critique = obs.context["critique"]
            prev_restr = obs.context.get("parent_restrictions") or {}
            prev_moved = float(obs.context.get("parent_energy_moved_kwh", 0.0))
            sugg = critique.get("suggested_restriction")
            base_only = bool(critique.get("baseline_only_infeasible", False))

            options: list[Option] = []
            merged_accept = None
            accept_err = None
            if sugg and not base_only:
                try:
                    merged_accept = S.validate_restrictions_only_tighten(prev_restr, sugg, cfg)
                except ValueError as exc:
                    accept_err = str(exc)

            smaller_cap = round(max(0.0, prev_moved * 0.70), 2)
            merged_smaller = S.validate_restrictions_only_tighten(
                prev_restr, {"max_total_shift_kwh": smaller_cap}, cfg
            )

            opt_accept = Option(
                name="accept_restriction",
                params={"restrictions": merged_accept or prev_restr, "critique_event_id": critique.get("event_id")},
                score=1.0 if (merged_accept is not None and merged_accept != prev_restr) else 0.1,
                rationale=(
                    f"Accept Risk Agent's tightening restriction from critique {critique.get('event_id')}."
                    if merged_accept is not None
                    else f"Cannot apply suggested restriction ({accept_err or 'none proposed'})."
                ),
            )
            opt_smaller = Option(
                name="smaller_shift_alternative",
                params={"restrictions": merged_smaller, "critique_event_id": critique.get("event_id")},
                score=0.75 if (not base_only and smaller_cap < prev_moved - 1e-3) else 0.1,
                rationale=f"Tighten total shifted energy to <= {smaller_cap:.1f} kWh (30% reduction from {prev_moved:.1f} kWh).",
            )
            opt_infeas = Option(
                name="declare_infeasible",
                params={"restrictions": prev_restr, "critique_event_id": critique.get("event_id")},
                score=0.95 if base_only else 0.0,
                rationale=(
                    "Unshifted baseline itself violates operating limits under stress scenarios; shifting cannot fix it."
                    if base_only
                    else "Fallback if no tightening revision is feasible."
                ),
            )
            options = [opt_accept, opt_smaller, opt_infeas]
            if base_only:
                chosen = opt_infeas
            elif merged_accept is not None and merged_accept != prev_restr:
                chosen = opt_accept
            elif smaller_cap < prev_moved - 1e-3:
                chosen = opt_smaller
            else:
                chosen = opt_infeas

            return Decision(
                chosen=chosen,
                options=options,
                confidence=0.95,
                reason=chosen.rationale,
                exploratory=False,
                safety_bounds={"only_tighten": True, "flexible_pct_max": float(cfg.flexible_pct)},
            )

        modes = ["balanced", "cost", "carbon", "custom"]
        options = [
            Option(
                name=m,
                params={"mode": m, "flexible_pct": float(cfg.flexible_pct)},
                score=1.0 if m == cfg.mode else 0.5,
                rationale="Requested facility optimization mode." if m == cfg.mode else "Alternative objective mode.",
            )
            for m in modes
        ]
        chosen = next((o for o in options if o.name == cfg.mode), options[0])
        return Decision(
            chosen=chosen,
            options=options,
            confidence=1.0,
            reason=f"Solve exact LP/MILP in '{cfg.mode}' mode with {cfg.flexible_pct:.0f}% hourly flexibility.",
            exploratory=False,
            safety_bounds={"flexible_pct_max": float(cfg.flexible_pct)},
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        req = ctx["req"]
        fc = ctx["fc"]["forecast"]
        day_rows = ctx["ext"][ctx["ext"]["timestamp"].dt.normalize() == ctx["day"]]
        price = day_rows["electricity_price_usd_kwh"].values.astype(float)
        carbon = day_rows["carbon_intensity_gco2_kwh"].values.astype(float)
        load = fc["forecast_kwh"].values.astype(float)
        limits = day_rows.iloc[0][["min_load_kwh", "max_load_kwh", "peak_cap_kwh", "ramp_limit_kwh"]].to_dict()
        cfg = S.FacilityConfig.from_dict(req.config) if req.config else S.default_config(load, limits)
        ctx.update(cfg=cfg, price=price, carbon=carbon, load=load, limits=limits)

        s = S.day_signals(cfg, load, price, carbon)
        round_num = int(ctx.get("round", 1))
        if ctx.get("revision_mode"):
            return self._act_revision(decision, ctx, cfg, s, load, price, carbon, round_num)

        res = S.solve(cfg, s)
        ctx.update(signals=s, result=res)
        ctx["sensitivity"] = S.sensitivity(cfg, load, price, carbon)

        if res["status"] != "OPTIMAL":
            summary = "No recommendation released: " + " ".join(res["reasons"])
            msg = self.make_message(
                run_id=ctx["run_id"],
                receivers=["Safety Agent", "Audit & Memory Agent"],
                msg_type=MessageType.WARN,
                payload={"status": "BLOCKED", "reasons": list(res["reasons"])},
                round_num=round_num,
            )
            return ActionResult(
                status="BLOCKED",
                outputs=summary,
                data={"status": "BLOCKED", "reasons": list(res["reasons"])},
                messages=[msg],
            )

        a, w = cfg.weights()
        start = f"; batch starts {res['batch_start']:02d}:00" if cfg.batch_enabled else ""
        summary = (
            f"Optimal schedule by {res['solver']} in {res['solve_ms']:.0f} ms "
            f"(cost weight {a:.0%}, carbon weight {w:.0%}, {cfg.flexible_pct:.0f}% flexible{start})."
        )
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Safety Agent", "Accountability Agent"],
            msg_type=MessageType.PROPOSAL,
            payload={
                "status": "OPTIMAL",
                "solver": res["solver"],
                "solve_ms": float(res["solve_ms"]),
                "cost_weight": float(a),
                "carbon_weight": float(w),
                "batch_start": res.get("batch_start"),
            },
            round_num=round_num,
        )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={"status": "OPTIMAL", "solver": res["solver"], "solve_ms": float(res["solve_ms"])},
            messages=[msg],
        )

    def _act_revision(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        cfg: S.FacilityConfig,
        s: dict[str, Any],
        load: np.ndarray,
        price: np.ndarray,
        carbon: np.ndarray,
        round_num: int,
    ) -> ActionResult:
        """Execute one proposal or revision round in `agent_assisted` mode (Task 1 #1, #4, #7)."""
        candidates: list[dict[str, Any]] = ctx.setdefault("candidates", [])
        cid = f"P{round_num}"
        parent_id = f"P{round_num - 1}" if round_num > 1 and candidates else None
        parent_cand = candidates[-1] if candidates else None
        prev_restr = dict(parent_cand["restrictions"]) if parent_cand else {}
        ev_id = new_id("EV")
        parent_ev = decision.chosen.params.get("critique_event_id") if round_num > 1 else None
        pol_ver = self.policy.version

        # Validate chosen restrictions strictly tighten vs parent (Ground rule 2)
        chosen_name = decision.chosen.name
        if chosen_name == "declare_infeasible":
            restr = prev_restr
            res = {"status": "BLOCKED", "reasons": [decision.reason], "solve_ms": 0.0, "solver": None}
            receiver_response = "infeasible"
        else:
            raw_restr = decision.chosen.params.get("restrictions") or {}
            restr = S.validate_restrictions_only_tighten(prev_restr, raw_restr, cfg) if raw_restr else {}
            res = S.solve(cfg, s, restrictions=restr if restr else None)
            receiver_response = chosen_name
            # If accepting Risk's restriction was infeasible, try smaller-shift fallback automatically
            if res["status"] != "OPTIMAL" and chosen_name == "accept_restriction" and parent_cand is not None:
                prev_moved = float(parent_cand.get("energy_moved_kwh", 0.0))
                alt_cap = round(max(0.0, prev_moved * 0.70), 2)
                alt_restr = S.validate_restrictions_only_tighten(prev_restr, {"max_total_shift_kwh": alt_cap}, cfg)
                alt_res = S.solve(cfg, s, restrictions=alt_restr)
                if alt_res["status"] == "OPTIMAL":
                    restr = alt_restr
                    res = alt_res
                    receiver_response = "smaller_shift_alternative"
                else:
                    receiver_response = "infeasible"

        ctx.update(signals=s, result=res)
        if round_num == 1:
            ctx["sensitivity"] = S.sensitivity(cfg, load, price, carbon)

        fp = S.candidate_fingerprint(res, restr)
        if res["status"] == "OPTIMAL":
            acc = S.account(res["x"], s["X0"], s["p"], s["c"])
            moved_kwh = round(float(np.sum(np.abs(np.asarray(res["x"], float) - np.asarray(s["X0"], float)))), 2)
            cand_rec = {
                "candidate_id": cid,
                "parent_id": parent_id,
                "round": round_num,
                "fingerprint": fp,
                "hourly_x": [round(float(v), 4) for v in res["x"]],
                "hourly_y": [round(float(v), 4) for v in res["y"]],
                "hourly_b": [round(float(v), 4) for v in res["b"]],
                "batch_start": res.get("batch_start"),
                "restrictions": restr,
                "solver_status": "OPTIMAL",
                "solver": res.get("solver"),
                "solve_ms": round(float(res.get("solve_ms", 0.0)), 2),
                "energy_moved_kwh": moved_kwh,
                "accounting": acc,
                "decision_choice": receiver_response,
                "decision_reason": decision.reason,
                "proposal_event_id": ev_id,
                "parent_event_id": parent_ev,
                "status": "PROPOSED",
                "safety_verdict": None,
                "risk_verdict": None,
                "accountability_verdict": None,
            }
            candidates.append(cand_rec)
            ctx["active_candidate_id"] = cid
            ctx["last_proposal_event_id"] = ev_id

            a, w = cfg.weights()
            start = f"; batch starts {res['batch_start']:02d}:00" if cfg.batch_enabled else ""
            restr_txt = f"; restrictions={restr}" if restr else ""
            summary = (
                f"Candidate {cid} ({receiver_response}) by {res['solver']} in {res['solve_ms']:.0f} ms: "
                f"saves ${acc['cost_savings_usd']:,.2f} ({acc['cost_savings_pct']:.1f}%), "
                f"moved {moved_kwh:,.1f} kWh{start}{restr_txt}."
            )
            msg = self.make_message(
                run_id=ctx["run_id"],
                receivers=["Safety Agent", "Accountability Agent", "Risk & Uncertainty Agent"],
                msg_type=MessageType.PROPOSAL,
                payload={
                    "event_id": ev_id,
                    "parent_event_id": parent_ev,
                    "candidate_id": cid,
                    "parent_candidate_id": parent_id,
                    "fingerprint": fp,
                    "policy_version": pol_ver,
                    "evidence_summary": summary,
                    "receiver_response": receiver_response,
                    "restrictions": restr,
                    "status": "OPTIMAL",
                    "energy_moved_kwh": moved_kwh,
                    "cost_savings_usd": round(float(acc["cost_savings_usd"]), 2),
                    "co2_avoided_kg": round(float(acc["co2_avoided_kg"]), 2),
                    "cost_weight": float(a),
                    "carbon_weight": float(w),
                    "batch_start": res.get("batch_start"),
                },
                round_num=round_num,
            )
            return ActionResult(
                status="SUCCESS",
                outputs=summary,
                data={
                    "candidate_id": cid,
                    "fingerprint": fp,
                    "status": "OPTIMAL",
                    "receiver_response": receiver_response,
                    "restrictions": restr,
                    "energy_moved_kwh": moved_kwh,
                },
                messages=[msg],
            )

        # Infeasible candidate
        cand_rec = {
            "candidate_id": cid,
            "parent_id": parent_id,
            "round": round_num,
            "fingerprint": fp,
            "hourly_x": [],
            "hourly_y": [],
            "hourly_b": [],
            "batch_start": None,
            "restrictions": restr,
            "solver_status": "BLOCKED",
            "solver": res.get("solver"),
            "solve_ms": round(float(res.get("solve_ms", 0.0)), 2),
            "energy_moved_kwh": 0.0,
            "accounting": None,
            "decision_choice": "infeasible",
            "decision_reason": " ".join(res.get("reasons") or [decision.reason]),
            "proposal_event_id": ev_id,
            "parent_event_id": parent_ev,
            "status": "BLOCKED",
            "safety_verdict": None,
            "risk_verdict": None,
            "accountability_verdict": None,
        }
        candidates.append(cand_rec)
        ctx["active_candidate_id"] = cid
        ctx["last_proposal_event_id"] = ev_id
        summary = f"Candidate {cid} infeasible: " + " ".join(res.get("reasons") or [decision.reason])
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Safety Agent", "Risk & Uncertainty Agent", "Audit & Memory Agent"],
            msg_type=MessageType.WARN,
            payload={
                "event_id": ev_id,
                "parent_event_id": parent_ev,
                "candidate_id": cid,
                "parent_candidate_id": parent_id,
                "fingerprint": fp,
                "policy_version": pol_ver,
                "evidence_summary": summary,
                "receiver_response": "infeasible",
                "restrictions": restr,
                "status": "BLOCKED",
                "reasons": list(res.get("reasons") or []),
            },
            round_num=round_num,
        )
        return ActionResult(
            status="BLOCKED",
            outputs=summary,
            data={"candidate_id": cid, "fingerprint": fp, "status": "BLOCKED", "reasons": list(res.get("reasons") or [])},
            messages=[msg],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        outputs = episode.get("outputs") or {}
        if outputs.get("status") == "BLOCKED" or outcome.get("blocked"):
            return RewardRecord(
                episode_id=episode["episode_id"],
                reward=0.0,
                components={"blocked": 1.0},
                outcome_source=str(outcome.get("source", "actual")),
            )
        cost_sav = outcome.get("realised_cost_savings_usd")
        co2_sav = outcome.get("realised_co2_avoided_kg")
        if cost_sav is None or co2_sav is None:
            return None
        lam = float(self.policy.params.get("co2_reward_weight", 0.05))
        rej_pen = float(self.policy.params.get("rejection_penalty", 25.0)) if outcome.get("rejected") else 0.0
        total = float(cost_sav) + lam * float(co2_sav) - rej_pen
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=total,
            components={
                "realised_cost_savings_usd": float(cost_sav),
                "weighted_co2_saving": lam * float(co2_sav),
                "rejection_penalty": -rej_pen,
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        # Phase 1: exact LP/MILP solver; preference-guided parameter learning arrives in Phase 2/3.
        return None

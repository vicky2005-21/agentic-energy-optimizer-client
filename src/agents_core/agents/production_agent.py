"""Production Objective Agent — operations stakeholder protecting throughput & batch timing (Sec 7.3, C2)."""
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
from src.product import scheduler as S


def production_score(
    x: np.ndarray,
    X0: np.ndarray,
    batch_start: int | None,
    usual_start: int | None,
    batch_enabled: bool = True,
) -> float:
    """Compute operations stability score in `[0, 1]` (1.0 = zero disruption & usual batch timing)."""
    x_arr = np.asarray(x, dtype=float)
    x0_arr = np.asarray(X0, dtype=float)
    shift_frac = float(np.sum(np.abs(x_arr - x0_arr)) / max(float(np.sum(x0_arr)), 1e-6))
    energy_drop = max(0.0, float(np.sum(x0_arr) - np.sum(x_arr)) / max(float(np.sum(x0_arr)), 1e-6))
    batch_pen = 0.12 if (batch_enabled and batch_start is not None and usual_start is not None and int(batch_start) != int(usual_start)) else 0.0
    disruption = 1.5 * shift_frac + 4.0 * energy_drop + batch_pen
    return round(float(np.clip(1.0 - disruption, 0.0, 1.0)), 4)


class ProductionAgent(BaseAgent):
    """Protects manufacturing throughput, energy neutrality, and batch timing in negotiation."""

    name = "Production Agent"
    legacy_name = "Production Agent"
    version = "1.0.0"
    depends_on = ["Forecasting Agent"]
    role = "Represent operations objective: protect throughput, energy neutrality, and batch timing"
    inputs = ["24h load forecast", "prices", "carbon intensity", "facility config"]
    outputs = ["low-disruption energy-neutral proposal", "operations critiques"]
    learns = False
    uses_memory = True
    reward_spec = "r = production stability score (1 - disruption) - penalty if limits fail"

    def default_policy_params(self) -> dict[str, Any]:
        return {"min_acceptable_score": 0.65, "preferred_flex_pct": 10.0}

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        req = ctx.get("req")
        plant = req.dataset_name if req is not None else "facility"
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"plant_key": plant},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=[],
            facts=self.memory.facts(plant_key=plant),
            summary={"plant_key": plant, "forecast_date": str(ctx["day"].date()) if "day" in ctx else None},
        )

    def decide(self, obs: Observation) -> Decision:
        flex = float(self.policy.params.get("preferred_flex_pct", 10.0))
        opt = Option(
            name="protect_production_throughput",
            params={"flexible_pct": flex, "energy_tolerance_pct": 0.0, "batch_movable": False},
            score=1.0,
            rationale="Enforce energy neutrality (0% curtailment), keep batch at usual start, and cap shifting.",
        )
        return Decision(
            chosen=opt,
            options=[opt],
            confidence=1.0,
            reason=f"Propose energy-neutral, fixed-batch schedule with <= {flex:.0f}% hourly shift.",
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        base_cfg = ctx["cfg"]
        pref_flex = min(float(base_cfg.flexible_pct), float(decision.chosen.params["flexible_pct"]))
        cfg_p = S.FacilityConfig.from_dict(
            {
                **base_cfg.to_dict(),
                "mode": "balanced",
                "flexible_pct": pref_flex,
                "energy_tolerance_pct": 0.0,
                "batch_movable": False,
            }
        )
        s = S.day_signals(cfg_p, ctx["load"], ctx["price"], ctx["carbon"])
        res = S.solve(cfg_p, s)
        acc = S.account(res["x"], s["X0"], s["p"], s["c"]) if res["status"] == "OPTIMAL" else None
        pscore = (
            production_score(res["x"], s["X0"], res.get("batch_start"), base_cfg.batch_usual_start, base_cfg.batch_enabled)
            if acc
            else 0.0
        )
        proposal = {"agent": self.name, "status": res["status"], "result": res, "accounting": acc, "production_score": pscore}
        ctx.setdefault("negotiation_proposals", {})["production"] = proposal

        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Mediator Agent"],
            msg_type=MessageType.PROPOSAL,
            payload={
                "objective": "production",
                "status": res["status"],
                "production_score": pscore,
                "cost_savings_usd": float(acc["cost_savings_usd"]) if acc else 0.0,
                "co2_avoided_kg": float(acc["co2_avoided_kg"]) if acc else 0.0,
            },
            round_num=int(ctx.get("round", 1)),
        )
        summary = (
            f"Production-safe proposal (stability {pscore:.2f}, energy-neutral, fixed batch): "
            f"saves ${acc['cost_savings_usd']:,.2f}, {acc['co2_avoided_kg']:,.1f} kg CO2."
            if acc
            else "Production proposal infeasible."
        )
        return ActionResult(
            status="SUCCESS" if acc else "BLOCKED",
            outputs=summary,
            data={"production_score": pscore},
            messages=[msg],
        )

    def critique(self, candidate: dict[str, Any]) -> tuple[bool, str]:
        """Return `(accepted, critique_text)` checking operational disruption and energy retention."""
        floor = float(self.policy.params.get("min_acceptable_score", 0.65))
        score = float(candidate.get("production_score", 0.0))
        if score >= floor:
            return True, f"Accept: production stability {score:.2f} meets floor {floor:.2f}."
        return False, f"Critique: production stability {score:.2f} below floor {floor:.2f}; request lower disruption."

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        pscore = outcome.get("production_score")
        if pscore is None:
            return None
        limit_pen = 0.0 if outcome.get("limits_ok", True) else 1.0
        total = float(pscore) - limit_pen
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=total,
            components={"production_score": float(pscore), "limit_penalty": -limit_pen},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        return None

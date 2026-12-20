"""Cost Objective Agent — finance stakeholder in multi-agent negotiation (Sec 7.3, C2)."""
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


class CostAgent(BaseAgent):
    """Proposes the minimum-electricity-cost schedule and critiques compromises on financial share."""

    name = "Cost Agent"
    legacy_name = "Cost Agent"
    version = "1.0.0"
    depends_on = ["Forecasting Agent"]
    role = "Represent finance objective: propose cost-optimal schedule and critique compromises"
    inputs = ["24h load forecast", "prices", "carbon intensity", "facility config"]
    outputs = ["cost-optimal schedule proposal", "negotiation critiques"]
    learns = False
    uses_memory = True
    reward_spec = "r = realised cost saving share of ideal cost saving"

    def default_policy_params(self) -> dict[str, Any]:
        return {"min_acceptable_share": 0.55}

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
        opt = Option(
            name="minimize_electricity_cost",
            params={"mode": "cost", "cost_weight": 1.0},
            score=1.0,
            rationale="Minimize total daily electricity bill within operating limits.",
        )
        return Decision(chosen=opt, options=[opt], confidence=1.0, reason="Propose pure cost-minimization schedule.")

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        cfg_cost = S.FacilityConfig.from_dict({**ctx["cfg"].to_dict(), "mode": "cost", "cost_weight": 1.0})
        s = S.day_signals(cfg_cost, ctx["load"], ctx["price"], ctx["carbon"])
        res = S.solve(cfg_cost, s)
        acc = S.account(res["x"], s["X0"], s["p"], s["c"]) if res["status"] == "OPTIMAL" else None
        proposal = {"agent": self.name, "status": res["status"], "result": res, "accounting": acc}
        ctx.setdefault("negotiation_proposals", {})["cost"] = proposal

        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Mediator Agent"],
            msg_type=MessageType.PROPOSAL,
            payload={
                "objective": "cost",
                "status": res["status"],
                "cost_savings_usd": float(acc["cost_savings_usd"]) if acc else 0.0,
                "co2_avoided_kg": float(acc["co2_avoided_kg"]) if acc else 0.0,
            },
            round_num=int(ctx.get("round", 1)),
        )
        summary = (
            f"Cost-optimal proposal: saves ${acc['cost_savings_usd']:,.2f} ({acc['cost_savings_pct']:.1f}%), "
            f"CO2 {acc['co2_avoided_kg']:,.1f} kg."
            if acc
            else "Cost proposal infeasible."
        )
        return ActionResult(
            status="SUCCESS" if acc else "BLOCKED",
            outputs=summary,
            data={"cost_savings_usd": float(acc["cost_savings_usd"]) if acc else 0.0},
            messages=[msg],
        )

    def critique(self, candidate: dict[str, Any], ideal_cost_sav: float) -> tuple[bool, str]:
        """Return `(accepted, critique_text)` evaluating a Mediator compromise."""
        floor = float(self.policy.params.get("min_acceptable_share", 0.55))
        share = candidate["cost_savings_usd"] / max(ideal_cost_sav, 1e-6) if ideal_cost_sav > 1e-6 else 1.0
        if share >= floor:
            return True, f"Accept: retains {share:.0%} of ideal cost saving (floor {floor:.0%})."
        return False, f"Critique: cost share {share:.0%} is below acceptable floor {floor:.0%}; request higher cost weight."

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        real_sav = outcome.get("realised_cost_savings_usd")
        ideal_sav = outcome.get("ideal_cost_savings_usd")
        if real_sav is None or ideal_sav is None:
            return None
        share = float(real_sav) / max(abs(float(ideal_sav)), 1e-6)
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=float(np.clip(share, -1.0, 1.5)),
            components={"realised_cost_savings_usd": float(real_sav), "ideal_cost_savings_usd": float(ideal_sav)},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        return None

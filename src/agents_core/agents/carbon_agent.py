"""Carbon Objective Agent — sustainability stakeholder in multi-agent negotiation (Sec 7.3, C2)."""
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


class CarbonAgent(BaseAgent):
    """Proposes the minimum-CO2 schedule and critiques compromises on emissions reduction share."""

    name = "Carbon Agent"
    legacy_name = "Carbon Agent"
    version = "1.0.0"
    depends_on = ["Forecasting Agent"]
    role = "Represent sustainability objective: propose carbon-optimal schedule and critique compromises"
    inputs = ["24h load forecast", "prices", "carbon intensity", "facility config"]
    outputs = ["carbon-optimal schedule proposal", "negotiation critiques"]
    learns = False
    uses_memory = True
    reward_spec = "r = realised CO2 reduction share of ideal CO2 reduction"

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
            name="minimize_carbon_emissions",
            params={"mode": "carbon", "cost_weight": 0.0},
            score=1.0,
            rationale="Minimize total daily grid CO2 emissions within operating limits.",
        )
        return Decision(chosen=opt, options=[opt], confidence=1.0, reason="Propose pure carbon-minimization schedule.")

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        cfg_c = S.FacilityConfig.from_dict({**ctx["cfg"].to_dict(), "mode": "carbon", "cost_weight": 0.0})
        s = S.day_signals(cfg_c, ctx["load"], ctx["price"], ctx["carbon"])
        res = S.solve(cfg_c, s)
        acc = S.account(res["x"], s["X0"], s["p"], s["c"]) if res["status"] == "OPTIMAL" else None
        proposal = {"agent": self.name, "status": res["status"], "result": res, "accounting": acc}
        ctx.setdefault("negotiation_proposals", {})["carbon"] = proposal

        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Mediator Agent"],
            msg_type=MessageType.PROPOSAL,
            payload={
                "objective": "carbon",
                "status": res["status"],
                "cost_savings_usd": float(acc["cost_savings_usd"]) if acc else 0.0,
                "co2_avoided_kg": float(acc["co2_avoided_kg"]) if acc else 0.0,
            },
            round_num=int(ctx.get("round", 1)),
        )
        summary = (
            f"Carbon-optimal proposal: avoids {acc['co2_avoided_kg']:,.1f} kg CO2 ({acc['co2_reduction_pct']:.1f}%), "
            f"cost saving ${acc['cost_savings_usd']:,.2f}."
            if acc
            else "Carbon proposal infeasible."
        )
        return ActionResult(
            status="SUCCESS" if acc else "BLOCKED",
            outputs=summary,
            data={"co2_avoided_kg": float(acc["co2_avoided_kg"]) if acc else 0.0},
            messages=[msg],
        )

    def critique(self, candidate: dict[str, Any], ideal_co2_sav: float) -> tuple[bool, str]:
        """Return `(accepted, critique_text)` evaluating a Mediator compromise."""
        floor = float(self.policy.params.get("min_acceptable_share", 0.55))
        share = candidate["co2_avoided_kg"] / max(ideal_co2_sav, 1e-6) if ideal_co2_sav > 1e-6 else 1.0
        if share >= floor:
            return True, f"Accept: retains {share:.0%} of ideal CO2 reduction (floor {floor:.0%})."
        return False, f"Critique: CO2 share {share:.0%} is below acceptable floor {floor:.0%}; request higher carbon weight."

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        real_co2 = outcome.get("realised_co2_avoided_kg")
        ideal_co2 = outcome.get("ideal_co2_avoided_kg")
        if real_co2 is None or ideal_co2 is None:
            return None
        share = float(real_co2) / max(abs(float(ideal_co2)), 1e-6)
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=float(np.clip(share, -1.0, 1.5)),
            components={"realised_co2_avoided_kg": float(real_co2), "ideal_co2_avoided_kg": float(ideal_co2)},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        return None

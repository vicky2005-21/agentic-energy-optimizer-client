"""Insight / Dashboard Agent — adaptive insight-card ranking with one-click fixed-order restore (Sec 6.8)."""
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

DEFAULT_CARD_ORDER = [
    "cost_savings",
    "co2_reduction",
    "constraint_safety",
    "forecast_accuracy",
    "batch_schedule",
]


def build_priority_banner(run: dict[str, Any]) -> dict[str, Any]:
    """Compute a non-overridable risk-first headline and mandatory warnings (B2).

    Hard safety failures, HOLD reasons, and failed stress tests ALWAYS take priority over
    savings headlines and can never be hidden or reordered behind savings by learned weights.
    """
    status = str(run.get("status") or "")
    p = run.get("payload") or {}
    cands = p.get("candidates") or []
    active_cid = p.get("active_candidate_id")
    active = next((c for c in cands if c.get("candidate_id") == active_cid), cands[-1] if cands else None)
    sv = (active.get("safety_verdict") or {}) if active else {}
    rv = (active.get("risk_verdict") or {}) if active else {}

    warnings: list[str] = []
    risk_first = False
    tone = "good"
    tradeoff_note = ""

    # 1. Hard safety failure or BLOCKED / FAILED run
    if status in ("BLOCKED", "FAILED") or (sv and not sv.get("passed", True)):
        risk_first = True
        tone = "bad"
        failed = sv.get("failed_constraints") or []
        detail = ", ".join(failed) if failed else (run.get("status_detail") or "operating constraint failed")
        headline = f"Blocked by deterministic safety: {detail}."
        warnings.append(headline)
    # 2. HOLD run (stress failure, baseline failure, or max rounds)
    elif status == "HOLD" or p.get("revision_outcome") == "HOLD":
        risk_first = True
        tone = "warn"
        hold_reason = str(p.get("hold_reason") or run.get("status_detail") or "Unresolved stress-test risk.")
        n_sc = int(rv.get("n_scenarios") or 0)
        passed_sc = int(rv.get("passed_scenarios") or 0)
        failed_sc = max(0, n_sc - passed_sc)
        if sv.get("passed") and n_sc > 0 and not rv.get("passed", True):
            headline = f"Passes expected conditions. Fails {failed_sc} of {n_sc} stress cases."
        else:
            headline = f"HOLD: {hold_reason}"
        warnings.append(hold_reason)
        if rv.get("baseline_failures"):
            warnings.append(
                f"Unshifted baseline fails {n_sc - int(rv.get('baseline_passed_scenarios', n_sc))} of {n_sc} stress cases."
            )
    # 3. Completed run with active stress failure or advisory HIGH/MEDIUM risk warning
    elif rv and not rv.get("passed", True):
        risk_first = True
        tone = "warn"
        n_sc = int(rv.get("n_scenarios") or 0)
        passed_sc = int(rv.get("passed_scenarios") or 0)
        failed_sc = max(0, n_sc - passed_sc)
        headline = f"Passes expected conditions. Fails {failed_sc} of {n_sc} stress cases."
        warnings.append(str(rv.get("summary") or headline))
    else:
        mon = p.get("safety_risk_monitor") or {}
        if mon.get("risk_level") in ("HIGH", "MEDIUM"):
            risk_first = True
            tone = "warn"
            headline = (
                f"Passes expected conditions. Advisory risk monitor: {mon['risk_level']} "
                f"({float(mon.get('stress_probability', 0.0)):.0%} real-day stress risk)."
            )
            warnings.append(headline)
        elif active is not None and len(cands) > 1:
            # Revision succeeded — highlight trade-off clearly if saving changed
            p1 = cands[0]
            a1 = p1.get("accounting") or {}
            af = active.get("accounting") or {}
            s1 = float(a1.get("cost_savings_usd", 0.0))
            sf = float(af.get("cost_savings_usd", 0.0))
            pass_pct = float(rv.get("pass_rate", 1.0)) * 100.0
            risk_first = True
            tone = "good"
            tradeoff_note = (
                f"{p1['candidate_id']} ${s1:,.2f} → {active['candidate_id']} ${sf:,.2f} "
                f"to pass {pass_pct:.0f}% of stress cases"
            )
            headline = f"Revised {tradeoff_note}."
        else:
            acc = p.get("accounting") or {}
            if rv:
                headline = (
                    f"Passes expected conditions and {rv.get('passed_scenarios', 0)}/{rv.get('n_scenarios', 0)} "
                    f"stress cases (saves ${float(acc.get('cost_savings_usd', 0.0)):,.2f})."
                )
            elif acc:
                headline = (
                    f"Passes expected conditions (saves ${float(acc.get('cost_savings_usd', 0.0)):,.2f} / "
                    f"{float(acc.get('cost_savings_pct', 0.0)):.1f}%)."
                )
            else:
                headline = f"Run status: {status}."

    return {
        "headline": headline,
        "risk_first": risk_first,
        "tone": tone,
        "warnings": warnings,
        "tradeoff_note": tradeoff_note,
    }


def rank_insight_cards(
    run: dict[str, Any],
    learned_order: list[str] | None = None,
    fixed_order: bool = False,
) -> dict[str, Any]:
    """Return final insight card order + priority banner; risk/safety ALWAYS pins first when flagged (B2)."""
    banner = build_priority_banner(run)
    base = list(DEFAULT_CARD_ORDER) if fixed_order else list(learned_order or DEFAULT_CARD_ORDER)
    order = [c for c in base if c in DEFAULT_CARD_ORDER] + [c for c in DEFAULT_CARD_ORDER if c not in base]
    # Non-overridable priority: whenever risk_first is True, constraint_safety MUST come before cost_savings
    if banner["risk_first"] and "constraint_safety" in order:
        order = ["constraint_safety"] + [c for c in order if c != "constraint_safety"]
    return {"card_order": order, "banner": banner}


class InsightAgent(BaseAgent):
    """Learns which insight cards to surface first for a reviewer while allowing instant fixed-order reset."""

    name = "Insight Agent"
    legacy_name = "Dashboard Agent"
    version = "2.0.0"
    depends_on = ["Audit Log Agent"]
    role = "Prepare result views and adapt insight-card ranking per reviewer (restorable to fixed order)"
    inputs = ["stored run summary", "run status", "reviewer interaction history"]
    outputs = ["available views list", "ranked insight card order"]
    learns = True
    uses_memory = True
    reward_spec = "r = decision_made + agreement_with_later_outcome - review_time_penalty"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "card_order": list(DEFAULT_CARD_ORDER),
            "card_scores": {c: round(1.0 - 0.05 * i, 3) for i, c in enumerate(DEFAULT_CARD_ORDER)},
            "fixed_order": False,
            "lr": 0.15,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def set_fixed_order(self, fixed: bool) -> None:
        """Toggle between fixed default card order and learned adaptive order with one setting (Sec 6.8)."""
        pol = self.refresh_policy()
        new_params = {
            **pol.params,
            "fixed_order": bool(fixed),
            "card_order": list(DEFAULT_CARD_ORDER) if fixed else list(pol.params.get("card_order", DEFAULT_CARD_ORDER)),
        }
        self.policy_store.commit_update(
            self.name,
            new_params,
            {"reason": "toggle_fixed_order", "fixed_order": bool(fixed)},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        record = ctx["record"]
        reviewer = str(ctx.get("reviewer") or "shift_engineer")
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={
                "status": record["status"],
                "has_fc": "fc" in ctx,
                "reviewer": reviewer,
                "fixed_order_override": ctx.get("fixed_card_order"),
            },
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=self.memory.recall(similar_to={"plant_key": record.get("dataset_name")}, k=5, exclude_run_id=run_id),
            facts=self.memory.facts(plant_key=record.get("dataset_name")),
            summary={
                "plant_key": record.get("dataset_name"),
                "forecast_date": record.get("forecast_date"),
                "status": record["status"],
                "reviewer": reviewer,
                "has_fc": "fc" in ctx,
            },
        )

    def decide(self, obs: Observation) -> Decision:
        pol = self.policy.params
        use_fixed = (
            bool(obs.context["fixed_order_override"])
            if obs.context.get("fixed_order_override") is not None
            else bool(pol.get("fixed_order", False))
        )
        if use_fixed:
            order = list(DEFAULT_CARD_ORDER)
            chosen = Option(
                name="fixed_default_card_order",
                params={"card_order": order, "fixed_order": True},
                score=1.0,
                rationale="Fixed default card order requested by setting.",
            )
        else:
            scores = pol.get("card_scores") or {c: 0.5 for c in DEFAULT_CARD_ORDER}
            order = sorted(DEFAULT_CARD_ORDER, key=lambda c: float(scores.get(c, 0.0)), reverse=True)
            chosen = Option(
                name="adaptive_card_order",
                params={"card_order": order, "fixed_order": False, "card_scores": dict(scores)},
                score=1.0,
                rationale=f"Ranked cards from past reviewer interactions (top: {order[0]}).",
            )
        alt = Option(
            name="fixed_default_card_order" if not use_fixed else "adaptive_card_order",
            params={"card_order": list(DEFAULT_CARD_ORDER), "fixed_order": not use_fixed},
            score=0.5,
            rationale="Alternative card ordering policy.",
        )
        return Decision(
            chosen=chosen,
            options=[chosen, alt],
            confidence=0.90,
            reason=f"Prepared views for {obs.context['status']} run with top insight card '{order[0]}'.",
            exploratory=False,
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        status = ctx["record"]["status"]
        views = (
            ["Agent execution"]
            + (["AI forecasting"] if "fc" in ctx else [])
            + (
                ["Optimization studio", "Safety and validation", "Recommendations"]
                if status == "COMPLETED"
                else ["Safety and validation"] if status == "BLOCKED" else []
            )
        )
        order = list(decision.chosen.params.get("card_order", DEFAULT_CARD_ORDER))
        ctx["insight_card_order"] = order
        summary = "Views ready: " + ", ".join(views) + "."
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["AdaptiveOrchestrator"],
            msg_type=MessageType.INFORM,
            payload={"views": views, "card_order": order, "fixed_order": bool(decision.chosen.params.get("fixed_order"))},
            round_num=int(ctx.get("round", 1)),
        )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={"views": views, "card_order": order},
            messages=[msg],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        decision_made = outcome.get("reviewer_decision_made")
        if decision_made is None:
            return None
        agreed = float(bool(outcome.get("outcome_agreed", False)))
        review_pen = float(outcome.get("review_time_penalty", 0.0))
        total = float(bool(decision_made)) + agreed - review_pen
        opened = list(outcome.get("cards_opened") or [])
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=total,
            components={
                "decision_made": float(bool(decision_made)),
                "outcome_agreed": agreed,
                "review_time_penalty": -review_pen,
                "cards_opened": opened,
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update per-card utility scores from reviewer opens & decision rewards (Sec 6.8)."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        scores = {c: float((params.get("card_scores") or {}).get(c, 0.5)) for c in DEFAULT_CARD_ORDER}
        lr = float(params.get("lr", 0.15))

        new_count = 0
        new_seen = list(seen)
        for ep in episodes:
            ep_id = ep.get("episode_id")
            r = ep.get("reward")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or r is None:
                continue
            opened = comp.get("cards_opened") or []
            if not opened:
                seen.add(ep_id)
                new_seen.append(ep_id)
                continue
            for card in opened:
                if card in scores:
                    scores[card] = round(scores[card] + lr * (float(r) - scores[card]), 4)
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1

        if new_count == 0:
            return None

        new_order = sorted(DEFAULT_CARD_ORDER, key=lambda c: scores[c], reverse=True)
        new_params = {
            **params,
            "card_scores": scores,
            "card_order": new_order,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "card_order": new_order, "card_scores": scores},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        return upd

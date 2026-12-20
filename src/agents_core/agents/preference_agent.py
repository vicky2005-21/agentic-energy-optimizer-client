"""Preference Learning Agent — human-in-the-loop contextual bandit (Sec 7.4, C5, AG-1.5).

Uses a disjoint LinUCB contextual bandit over safe, bounded facility-setting bundles.
Context features are strictly known day-ahead (< D):
    [1.0, is_weekend, sin(2*pi*month/12), cos(2*pi*month/12),
     forecast_uncertainty_norm, price_spread_norm]

Every arm stays strictly within the safety envelope (AG-1.5), exploratory choices
are explicitly flagged (`exploratory=True`), and learned per-plant facts (e.g.
preferred weekday/weekend settings and approval rate) are stored in semantic memory.
"""
from __future__ import annotations

import math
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

# Safe setting bundles inside the deterministic safety envelope (AG-1.5).
DEFAULT_ARMS: list[dict[str, Any]] = [
    {
        "name": "conservative_balanced",
        "flexible_pct": 10.0,
        "mode": "balanced",
        "cost_weight": 0.5,
        "energy_tolerance_pct": 2.0,
    },
    {
        "name": "standard_balanced",
        "flexible_pct": 20.0,
        "mode": "balanced",
        "cost_weight": 0.5,
        "energy_tolerance_pct": 2.0,
    },
    {
        "name": "standard_cost",
        "flexible_pct": 20.0,
        "mode": "cost",
        "cost_weight": 1.0,
        "energy_tolerance_pct": 2.0,
    },
    {
        "name": "standard_carbon",
        "flexible_pct": 20.0,
        "mode": "carbon",
        "cost_weight": 0.0,
        "energy_tolerance_pct": 2.0,
    },
    {
        "name": "conservative_carbon",
        "flexible_pct": 10.0,
        "mode": "carbon",
        "cost_weight": 0.0,
        "energy_tolerance_pct": 2.0,
    },
    {
        "name": "high_flex_balanced",
        "flexible_pct": 30.0,
        "mode": "balanced",
        "cost_weight": 0.5,
        "energy_tolerance_pct": 2.0,
    },
]

CONTEXT_DIM = 6
SAFETY_MAX_FLEX_PCT = 35.0
SAFETY_MAX_ENERGY_TOL_PCT = 3.0


def build_context_vector(summary: dict[str, Any]) -> list[float]:
    """Build the 6-dimensional day-ahead context vector (strictly no day-D actuals, GR-6)."""
    is_weekend = 1.0 if summary.get("is_weekend") else 0.0
    month = float(summary.get("month", 6))
    sin_m = math.sin(2.0 * math.pi * (month - 1.0) / 12.0)
    cos_m = math.cos(2.0 * math.pi * (month - 1.0) / 12.0)
    unc = float(np.clip(summary.get("forecast_uncertainty_ratio", 0.15), 0.0, 1.0))
    spread = float(np.clip(summary.get("price_spread_norm", 0.30), 0.0, 2.0))
    return [1.0, is_weekend, sin_m, cos_m, unc, spread]


def _initial_arm_state(dim: int = CONTEXT_DIM, ridge: float = 1.0) -> dict[str, Any]:
    return {
        "A": (np.eye(dim) * float(ridge)).tolist(),
        "b": np.zeros(dim).tolist(),
        "pulls": 0,
        "approvals": 0,
        "reward_sum": 0.0,
    }


def _arm_score(state: dict[str, Any], x: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """Return `(ucb_score, expected_reward, uncertainty_bonus)` for one LinUCB arm."""
    A = np.asarray(state["A"], dtype=float)
    b = np.asarray(state["b"], dtype=float)
    try:
        A_inv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        A_inv = np.linalg.pinv(A)
    theta = A_inv @ b
    mean_pred = float(theta @ x)
    var = max(float(x @ A_inv @ x), 0.0)
    bonus = float(alpha) * math.sqrt(var)
    return mean_pred + bonus, mean_pred, bonus


class PreferenceLearningAgent(BaseAgent):
    """Contextual bandit (LinUCB) that proposes safe facility settings from engineer feedback."""

    name = "Preference Learning Agent"
    legacy_name = "Preference Learning Agent"
    version = "1.0.0"
    depends_on = ["Forecasting Agent"]
    role = "Learn engineer preferences over safe scheduling settings via a contextual bandit"
    inputs = ["day context (weekday, season, uncertainty, price spread)", "past approvals/rejections"]
    outputs = ["recommended setting bundle", "predicted approval probability", "exploration flag"]
    learns = True
    uses_memory = True
    reward_spec = "r = approve (1 or 0) + realised_saving_share when known"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "algorithm": "linucb",
            "alpha": 0.85,
            "ridge": 1.0,
            "saving_bonus_weight": 0.25,
            "arms": [dict(a) for a in DEFAULT_ARMS],
            "arm_states": {a["name"]: _initial_arm_state(CONTEXT_DIM, 1.0) for a in DEFAULT_ARMS},
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        req = ctx["req"]
        day = ctx["day"]
        run_id = ctx["run_id"]

        fc_df = ctx["fc"]["forecast"]
        mean_fc = max(float(fc_df["forecast_kwh"].mean()), 1e-6)
        width = float((fc_df["upper_kwh"] - fc_df["lower_kwh"]).mean())
        unc_ratio = width / mean_fc

        day_rows = ctx["ext"][ctx["ext"]["timestamp"].dt.normalize() == day]
        price = day_rows["electricity_price_usd_kwh"].values.astype(float)
        mean_abs_p = max(float(np.mean(np.abs(price))), 1e-6)
        price_spread = float((price.max() - price.min()) / mean_abs_p)

        summary = {
            "plant_key": req.dataset_name,
            "forecast_date": str(day.date()),
            "is_weekend": int(day.dayofweek >= 5),
            "month": int(day.month),
            "forecast_uncertainty_ratio": round(unc_ratio, 4),
            "price_spread_norm": round(price_spread, 4),
        }
        summary["context_vector"] = build_context_vector(summary)
        recalled = self.memory.recall(
            similar_to={"plant_key": req.dataset_name, "is_weekend": summary["is_weekend"]},
            k=5,
            before_date=str(day.date()),
            exclude_run_id=run_id,
        )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"summary": summary},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=req.dataset_name),
            summary={**summary, "recalled_count": len(recalled)},
        )

    def decide(self, obs: Observation) -> Decision:
        params = self.policy.params
        alpha = float(params.get("alpha", 0.85))
        arms: list[dict[str, Any]] = params.get("arms") or DEFAULT_ARMS
        states: dict[str, Any] = params.get("arm_states") or {}
        x = np.asarray(
            obs.summary.get("context_vector") or build_context_vector(obs.summary),
            dtype=float,
        )

        scored: list[tuple[float, float, float, dict[str, Any], Option]] = []
        for arm in arms:
            # Enforce safety envelope on every candidate arm (AG-1.5)
            safe_flex = float(np.clip(arm["flexible_pct"], 0.0, SAFETY_MAX_FLEX_PCT))
            safe_tol = float(np.clip(arm.get("energy_tolerance_pct", 2.0), 0.0, SAFETY_MAX_ENERGY_TOL_PCT))
            safe_arm = {**arm, "flexible_pct": safe_flex, "energy_tolerance_pct": safe_tol}
            st = states.get(arm["name"]) or _initial_arm_state(len(x), float(params.get("ridge", 1.0)))
            ucb, mean_pred, bonus = _arm_score(st, x, alpha)
            est_prob = float(np.clip(mean_pred if st.get("pulls", 0) > 0 else 0.5, 0.0, 1.0))
            opt = Option(
                name=safe_arm["name"],
                params={
                    **safe_arm,
                    "predicted_approval_prob": round(est_prob, 4),
                    "ucb_score": round(ucb, 4),
                    "mean_score": round(mean_pred, 4),
                    "exploration_bonus": round(bonus, 4),
                    "pulls": int(st.get("pulls", 0)),
                },
                score=round(ucb, 4),
                rationale=(
                    f"LinUCB={ucb:.3f} (est. approval {est_prob:.0%}, bonus {bonus:.3f}, "
                    f"pulls={int(st.get('pulls', 0))})"
                ),
            )
            scored.append((ucb, mean_pred, bonus, safe_arm, opt))

        # Best UCB arm vs purely greedy arm (determines exploratory flag per AG-1.5)
        best_ucb_idx = int(np.argmax([s[0] for s in scored]))
        best_greedy_idx = int(np.argmax([s[1] for s in scored]))
        chosen_ucb, chosen_mean, chosen_bonus, chosen_arm, chosen_opt = scored[best_ucb_idx]
        total_pulls = sum(int(states.get(a["name"], {}).get("pulls", 0)) for a in arms)
        exploratory = bool(
            total_pulls < len(arms) or (best_ucb_idx != best_greedy_idx and chosen_bonus > 0.05)
        )
        est_prob = float(chosen_opt.params["predicted_approval_prob"])
        reason = (
            f"LinUCB chose '{chosen_arm['name']}' (flex {chosen_arm['flexible_pct']:.0f}%, "
            f"mode {chosen_arm['mode']}, est. approval {est_prob:.0%}, UCB {chosen_ucb:.3f})."
        )
        return Decision(
            chosen=chosen_opt,
            options=[s[4] for s in scored],
            confidence=float(np.clip(est_prob if total_pulls >= len(arms) else 0.5, 0.1, 0.99)),
            reason=reason,
            exploratory=exploratory,
            safety_bounds={
                "max_flexible_pct": SAFETY_MAX_FLEX_PCT,
                "max_energy_tolerance_pct": SAFETY_MAX_ENERGY_TOL_PCT,
            },
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        arm_params = decision.chosen.params
        proposal = {
            "arm_name": decision.chosen.name,
            "flexible_pct": float(arm_params["flexible_pct"]),
            "mode": str(arm_params["mode"]),
            "cost_weight": float(arm_params.get("cost_weight", 0.5)),
            "energy_tolerance_pct": float(arm_params.get("energy_tolerance_pct", 2.0)),
            "predicted_approval_prob": float(arm_params.get("predicted_approval_prob", 0.5)),
            "exploratory": bool(decision.exploratory),
        }
        ctx["preference_proposal"] = proposal
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Optimization Agent", "Audit & Memory Agent"],
            msg_type=MessageType.PROPOSAL,
            payload=proposal,
            round_num=int(ctx.get("round", 1)),
        )
        summary = (
            f"Proposed '{proposal['arm_name']}' ({proposal['flexible_pct']:.0f}% flex, "
            f"{proposal['mode']} mode, est. approval {proposal['predicted_approval_prob']:.0%}"
            + (", exploratory)." if proposal["exploratory"] else ").")
        )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                **proposal,
                "context_vector": build_context_vector(
                    {
                        "is_weekend": int(ctx["day"].dayofweek >= 5),
                        "month": int(ctx["day"].month),
                    }
                ),
            },
            messages=[msg],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        approved = outcome.get("approved")
        if approved is None:
            decision_str = outcome.get("feedback_decision")
            if decision_str in ("APPROVED", "REJECTED"):
                approved = decision_str == "APPROVED"
            else:
                return None
        approve_val = 1.0 if bool(approved) else 0.0
        sav_pct = outcome.get("realised_cost_savings_pct")
        bonus_w = float(self.policy.params.get("saving_bonus_weight", 0.25))
        sav_share = float(np.clip(float(sav_pct) / 10.0, -0.5, 0.5)) * bonus_w if (sav_pct is not None and approve_val > 0) else 0.0
        total = approve_val + sav_share
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=float(total),
            components={
                "approval": approve_val,
                "realised_saving_share": sav_share,
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update LinUCB matrices from newly rewarded episodes and commit a new policy version."""
        pol = self.refresh_policy()
        params = pol.params
        seen = set(params.get("seen_episode_ids") or [])
        arms = params.get("arms") or DEFAULT_ARMS
        ridge = float(params.get("ridge", 1.0))
        arm_states = {
            a["name"]: {
                "A": np.asarray((params.get("arm_states") or {}).get(a["name"], _initial_arm_state(CONTEXT_DIM, ridge))["A"], dtype=float),
                "b": np.asarray((params.get("arm_states") or {}).get(a["name"], _initial_arm_state(CONTEXT_DIM, ridge))["b"], dtype=float),
                "pulls": int((params.get("arm_states") or {}).get(a["name"], {}).get("pulls", 0)),
                "approvals": int((params.get("arm_states") or {}).get(a["name"], {}).get("approvals", 0)),
                "reward_sum": float((params.get("arm_states") or {}).get(a["name"], {}).get("reward_sum", 0.0)),
            }
            for a in arms
        }

        new_count = 0
        plant_key: str | None = None
        new_seen = list(seen)
        # Process chronologically oldest -> newest
        ordered = sorted(episodes, key=lambda e: (e.get("forecast_date") or "", e.get("created_utc") or ""))
        for ep in ordered:
            ep_id = ep.get("episode_id")
            r = ep.get("reward")
            if not ep_id or ep_id in seen or r is None:
                continue
            dec = ep.get("decision") or {}
            chosen = (dec.get("chosen") or {}).get("name")
            if chosen not in arm_states:
                continue
            obs = ep.get("observation") or {}
            x = np.asarray(obs.get("context_vector") or build_context_vector(obs), dtype=float)
            if len(x) != CONTEXT_DIM:
                continue
            st = arm_states[chosen]
            st["A"] = st["A"] + np.outer(x, x)
            st["b"] = st["b"] + float(r) * x
            st["pulls"] += 1
            comp = ep.get("reward_components") or {}
            if comp.get("approval", 1.0 if float(r) >= 0.5 else 0.0) >= 0.5:
                st["approvals"] += 1
            st["reward_sum"] += float(r)
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1
            if obs.get("plant_key"):
                plant_key = str(obs["plant_key"])

        if new_count == 0:
            return None

        serialized_states = {
            name: {
                "A": st["A"].tolist(),
                "b": st["b"].tolist(),
                "pulls": st["pulls"],
                "approvals": st["approvals"],
                "reward_sum": round(st["reward_sum"], 6),
            }
            for name, st in arm_states.items()
        }
        new_params = {
            **params,
            "arm_states": serialized_states,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        arm_rates = {
            name: round(st["approvals"] / st["pulls"], 3) if st["pulls"] > 0 else None
            for name, st in arm_states.items()
        }
        evidence = {
            "episodes_processed": new_count,
            "total_updates": new_params["total_updates"],
            "arm_approval_rates": arm_rates,
        }
        update = self.policy_store.commit_update(
            self.name,
            new_params,
            evidence,
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None

        # Update semantic memory facts for the plant (AG-1.4)
        if plant_key:
            best_arm = max(
                (a for a in arms if arm_states[a["name"]]["pulls"] > 0),
                key=lambda a: arm_states[a["name"]]["reward_sum"] / max(arm_states[a["name"]]["pulls"], 1),
                default=None,
            )
            if best_arm is not None:
                st = arm_states[best_arm["name"]]
                self.memory.remember_fact(
                    plant_key,
                    "top_preferred_arm",
                    best_arm["name"],
                    confidence=min(0.95, 0.5 + 0.05 * st["pulls"]),
                )
                self.memory.remember_fact(
                    plant_key,
                    "arm_approval_rates",
                    arm_rates,
                    confidence=min(0.95, 0.5 + 0.02 * new_params["total_updates"]),
                )
        return update

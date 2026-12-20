"""Report Agent — role-adaptive report variants (executive, engineering, audit_pack — Sec 6.9)."""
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
from src.product import report as R
from src.product import store

REPORT_VARIANTS = ["engineering", "executive", "audit_pack"]


class ReportAgent(BaseAgent):
    """Generates PDF/CSV/JSON/Executive/Audit-Pack exports strictly from stored runs and learns role preferences."""

    name = "Report Agent"
    legacy_name = "Report Agent"
    version = "2.0.0"
    depends_on = ["Audit Log Agent"]
    role = "Generate stored-run reports (engineering, 1-page executive, hash-verified audit pack) and learn role preference"
    inputs = ["stored run record", "agent execution steps", "user role"]
    outputs = ["engineering PDF/CSV/JSON", "1-page executive PDF", "hash-chained audit pack JSON"]
    learns = True
    uses_memory = True
    reward_spec = "+1 when report is downloaded/opened; -1 if regenerated as another variant"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "default_variant": "engineering",
            "role_preferences": {
                "executive": {"executive": 0.9, "engineering": 0.4, "audit_pack": 0.2},
                "engineer": {"engineering": 0.9, "executive": 0.4, "audit_pack": 0.5},
                "auditor": {"audit_pack": 0.9, "engineering": 0.5, "executive": 0.2},
            },
            "lr": 0.15,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        record = ctx["record"]
        role = str(ctx.get("user_role") or "engineer").lower()
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"run_id": run_id, "status": record["status"], "user_role": role},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=[],
            facts=self.memory.facts(plant_key=record.get("dataset_name")),
            summary={
                "plant_key": record.get("dataset_name"),
                "forecast_date": record.get("forecast_date"),
                "status": record["status"],
                "user_role": role,
            },
        )

    def decide(self, obs: Observation) -> Decision:
        pol = self.policy.params
        role = str(obs.context.get("user_role", "engineer")).lower()
        role_prefs = (pol.get("role_preferences") or {}).get(role) or {"engineering": 0.9, "executive": 0.4, "audit_pack": 0.4}
        best_var = max(REPORT_VARIANTS, key=lambda v: float(role_prefs.get(v, 0.0)))
        options = [
            Option(
                name=v,
                params={"variant": v, "user_role": role},
                score=round(float(role_prefs.get(v, 0.0)), 4),
                rationale=f"Role '{role}' learned preference score {float(role_prefs.get(v, 0.0)):.2f}.",
            )
            for v in REPORT_VARIANTS
        ]
        chosen = next(o for o in options if o.name == best_var)
        return Decision(
            chosen=chosen,
            options=options,
            confidence=0.90,
            reason=f"Selected '{chosen.name}' report variant for role '{role}' from stored run {obs.run_id}.",
            exploratory=False,
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        run_id = ctx["run_id"]
        steps = ctx["steps_ref"]
        run = store.get_run(run_id)
        variant = decision.chosen.name

        pdf = R.build_pdf(run, store_steps=steps)
        R.build_csv(run)
        R.build_json(run, steps)
        exec_pdf = R.build_executive_pdf(run) if variant == "executive" else b""
        audit_pack = R.build_audit_pack(run, steps) if variant == "audit_pack" else b""

        summary = (
            f"Engineering report generated (PDF {len(pdf) / 1024:.0f} kB, hourly CSV, JSON; "
            f"preferred variant: {variant}), all tagged {run_id}."
        )
        msg = self.make_message(
            run_id=run_id,
            receivers=["AdaptiveOrchestrator"],
            msg_type=MessageType.INFORM,
            payload={
                "run_id": run_id,
                "variant": variant,
                "pdf_bytes": len(pdf),
                "executive_pdf_bytes": len(exec_pdf),
                "audit_pack_bytes": len(audit_pack),
            },
            round_num=int(ctx.get("round", 1)),
        )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={"variant": variant, "user_role": decision.chosen.params.get("user_role", "engineer"), "pdf_bytes": len(pdf)},
            messages=[msg],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        downloaded = outcome.get("report_downloaded")
        if downloaded is None:
            return None
        regenerated = bool(outcome.get("report_regenerated_other_variant", False))
        score = (1.0 if bool(downloaded) else 0.0) - (1.0 if regenerated else 0.0)
        outputs = episode.get("outputs") or {}
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=score,
            components={
                "downloaded": float(bool(downloaded)),
                "regenerated_penalty": -float(regenerated),
                "variant": outputs.get("variant") or "engineering",
                "user_role": outcome.get("user_role") or outputs.get("user_role") or "engineer",
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update per-role report variant preference scores from download/regeneration rewards (Sec 6.9)."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        prefs = {role: dict(scores) for role, scores in (params.get("role_preferences") or {}).items()}
        lr = float(params.get("lr", 0.15))

        new_count = 0
        new_seen = list(seen)
        for ep in episodes:
            ep_id = ep.get("episode_id")
            r = ep.get("reward")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or r is None:
                continue
            role = str(comp.get("user_role", "engineer")).lower()
            variant = str(comp.get("variant", "engineering"))
            if variant not in REPORT_VARIANTS:
                continue
            prefs.setdefault(role, {v: 0.5 for v in REPORT_VARIANTS})
            cur = float(prefs[role].get(variant, 0.5))
            prefs[role][variant] = round(float(np.clip(cur + lr * (float(r) - cur), 0.0, 1.5)), 4)
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1

        if new_count == 0:
            return None

        new_params = {
            **params,
            "role_preferences": prefs,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "role_preferences": prefs},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        return upd

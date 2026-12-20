"""Safety Agent — deterministic operating constraint guard + separate learned risk monitor (GR-2, Sec 6.6).

NON-NEGOTIABLE RULE (GR-2):
The rule-based safety verification (`scheduler.safety_check`) is strictly deterministic
and can NEVER be overridden by any learned component. The separate learned risk monitor
only predicts a `LOW / MEDIUM / HIGH` warning of whether a real-day limit will be stressed
after on-the-day correction; it can never release a plan that the deterministic rules block.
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
    new_id,
)
from src.product import scheduler as S

RISK_FEATURE_DIM = 5  # [1.0, near_miss_count_norm, rel_interval_width, low_load_batch_move, flexible_pct_norm]


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(np.clip(z, -20.0, 20.0))))


def extract_risk_features(
    cfg: S.FacilityConfig,
    s: dict[str, Any],
    res: dict[str, Any],
    checks_df: Any,
    rel_interval_width: float = 0.20,
    near_miss_pct: float = 5.0,
) -> tuple[list[float], list[str]]:
    """Extract day-ahead plan + uncertainty features and identify near-miss constraints (<5% margin)."""
    near_misses: list[str] = []
    if checks_df is not None and not checks_df.empty:
        for r in checks_df.to_dict("records"):
            if r.get("status") != "PASS":
                continue
            lim = r.get("limit")
            margin = r.get("margin")
            if lim is not None and margin is not None and abs(float(lim)) > 1e-6:
                if float(margin) / abs(float(lim)) * 100.0 <= near_miss_pct:
                    near_misses.append(str(r["constraint"]))

    # Explicit structural risk indicator for low-load batch move (Fix a insight)
    low_batch_risk = 0.0
    if cfg.batch_enabled and res.get("batch_start") is not None and int(res["batch_start"]) != int(cfg.batch_usual_start):
        u, d = int(cfg.batch_usual_start), int(cfg.batch_duration_h)
        eve_na = s["N"][u : min(u + d, 24)]
        if len(eve_na) > 0:
            headroom = float(np.min((1.0 + cfg.flexible_pct / 100.0) * eve_na) - cfg.min_load_kwh)
            if headroom < max(cfg.min_load_kwh * 0.5, 10.0):
                low_batch_risk = 1.0

    feats = [
        1.0,
        min(len(near_misses) / 3.0, 1.5),
        float(np.clip(rel_interval_width, 0.0, 1.5)),
        low_batch_risk,
        float(np.clip(cfg.flexible_pct / 40.0, 0.0, 1.0)),
    ]
    return feats, near_misses


class SafetyAgent(BaseAgent):
    """Deterministic constraint safety gate (GR-2) paired with an independent learned risk monitor (6.6)."""

    name = "Safety Agent"
    legacy_name = "Constraint Safety Agent"
    version = "2.0.0"
    depends_on = ["Optimization Agent"]
    role = "Recompute every limit independently (deterministic gate, GR-2) + learned real-day risk warning monitor"
    inputs = ["candidate schedule", "configured facility limits", "forecast uncertainty"]
    outputs = ["deterministic PASS/FAIL constraint report", "release or veto decision", "LOW/MEDIUM/HIGH risk warning"]
    learns = True
    uses_memory = True
    reward_spec = "Risk monitor only: +1 correct warning, -1 miss or false alarm (core safety gate is deterministic)"
    safety_deterministic = True

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "deterministic_gate": True,
            "near_miss_margin_pct": 5.0,
            # Online logistic regression weights for risk monitor (separate from deterministic gate)
            "risk_weights": [-1.2, 1.0, 1.2, 2.0, 0.4],
            "risk_lr": 0.25,
            "risk_l2": 0.02,
            "medium_threshold": 0.35,
            "high_threshold": 0.65,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def predict_risk_level(self, features: list[float]) -> tuple[str, float]:
        """Predict `(LOW|MEDIUM|HIGH, probability)` of real-day limit stress (advisory only, GR-2)."""
        pol = self.policy.params
        w = np.asarray(pol.get("risk_weights", [-1.2, 1.0, 1.2, 2.0, 0.4]), dtype=float)
        x = np.asarray(features, dtype=float)
        prob = _sigmoid(float(w @ x))
        if prob >= float(pol.get("high_threshold", 0.65)):
            return "HIGH", round(prob, 4)
        if prob >= float(pol.get("medium_threshold", 0.35)):
            return "MEDIUM", round(prob, 4)
        return "LOW", round(prob, 4)

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        req = ctx["req"]
        day = ctx["day"]
        run_id = ctx["run_id"]
        res = ctx["result"]
        fc = ctx.get("fc")
        rel_w = 0.20
        if fc and "forecast" in fc:
            fc_df = fc["forecast"]
            mean_fc = max(float(fc_df["forecast_kwh"].mean()), 1e-6)
            rel_w = float((fc_df["upper_kwh"] - fc_df["lower_kwh"]).mean() / mean_fc)

        recalled = self.memory.recall(
            similar_to={"plant_key": req.dataset_name},
            k=3,
            before_date=str(day.date()),
            exclude_run_id=run_id,
        )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"opt_status": res["status"], "rel_interval_width": rel_w},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=req.dataset_name),
            summary={
                "plant_key": req.dataset_name,
                "forecast_date": str(day.date()),
                "opt_status": res["status"],
                "rel_interval_width": round(rel_w, 4),
                "recalled_count": len(recalled),
            },
        )

    def decide(self, obs: Observation) -> Decision:
        opt_status = obs.context.get("opt_status")
        rel_w = float(obs.context.get("rel_interval_width", 0.20))
        if opt_status != "OPTIMAL":
            chosen = Option(
                name="block_infeasible",
                params={"gate": "deterministic", "rel_interval_width": rel_w},
                score=1.0,
                rationale="Optimization did not produce a feasible schedule; block release.",
            )
            reason = "Deterministic safety gate blocks infeasible configuration."
        else:
            chosen = Option(
                name="verify_all_rules_deterministically",
                params={"gate": "deterministic", "rel_interval_width": rel_w},
                score=1.0,
                rationale="Independently recompute all 9 constraint families (GR-2) and score real-day stress risk.",
            )
            reason = "Independently verify every configured operating limit (GR-2) and run risk monitor."
        return Decision(
            chosen=chosen,
            options=[chosen],
            confidence=1.0,
            reason=reason,
            exploratory=False,
            safety_bounds={"deterministic_override_forbidden": True},
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        cfg, s, res = ctx["cfg"], ctx["signals"], ctx["result"]
        round_num = int(ctx.get("round", 1))
        rel_w = float(decision.chosen.params.get("rel_interval_width", 0.20))
        rev_mode = bool(ctx.get("revision_mode", False))
        cid = str(ctx.get("active_candidate_id", f"P{round_num}")) if rev_mode else None
        cand = next((c for c in (ctx.get("candidates") or []) if c["candidate_id"] == cid), None) if rev_mode else None
        fp = cand["fingerprint"] if cand is not None else ""
        ev_id = new_id("EV") if rev_mode else None
        parent_ev = ctx.get("last_proposal_event_id") if rev_mode else None
        pol_ver = self.policy.version

        def _attach_candidate_safety(passed_flag: bool, passed_n: int, total_n: int, failed_list: list[str], checks_df: Any) -> None:
            if not rev_mode or cand is None:
                return
            for old_c in ctx.get("candidates") or []:
                if old_c["candidate_id"] != cid and old_c.get("safety_verdict"):
                    old_c["safety_verdict"]["superseded"] = True
            cand["safety_verdict"] = {
                "candidate_id": cid,
                "fingerprint": fp,
                "passed": bool(passed_flag),
                "passed_count": int(passed_n),
                "total_count": int(total_n),
                "failed_constraints": list(failed_list),
                "checks": checks_df,
                "event_id": ev_id,
                "policy_version": pol_ver,
                "superseded": False,
            }

        # HARD DETERMINISTIC GATE (GR-2) — NEVER OVERRIDABLE
        if res["status"] != "OPTIMAL":
            rep_blk = S.blocked_report(cfg, res["reasons"])
            ctx["checks"] = rep_blk
            ctx["safety_vetoed"] = True
            ctx["safety_risk_monitor"] = {
                "risk_level": "HIGH",
                "stress_probability": 1.0,
                "near_misses": [],
                "warning_issued": True,
                "advisory_only": True,
            }
            _attach_candidate_safety(False, 0, 1, list(res["reasons"]), rep_blk)
            summary = "Recommendation blocked: infeasible operating conditions. " + " ".join(res["reasons"])
            payload = {"veto": True, "reasons": list(res["reasons"])}
            if rev_mode:
                payload.update(
                    event_id=ev_id,
                    parent_event_id=parent_ev,
                    candidate_id=cid,
                    fingerprint=fp,
                    policy_version=pol_ver,
                    evidence_summary=summary,
                )
            msg = self.make_message(
                run_id=ctx["run_id"],
                receivers=["AdaptiveOrchestrator", "Diagnosis Agent", "Optimization Agent", "Audit & Memory Agent"],
                msg_type=MessageType.REJECT,
                payload=payload,
                round_num=round_num,
            )
            return ActionResult(
                status="BLOCKED",
                outputs=summary,
                data={"veto": True, "passed": 0, "total": 1, "reasons": list(res["reasons"]), "risk_level": "HIGH"},
                messages=[msg],
            )

        rep = S.safety_check(cfg, s, res)
        ctx["checks"] = rep
        applied = rep[rep.status != "N/A"]
        fails = applied[applied.status == "FAIL"]

        if len(fails):
            failed_names = list(fails["constraint"])
            ctx["safety_vetoed"] = True
            ctx["safety_risk_monitor"] = {
                "risk_level": "HIGH",
                "stress_probability": 1.0,
                "near_misses": failed_names,
                "warning_issued": True,
                "advisory_only": True,
            }
            _attach_candidate_safety(False, int(len(applied) - len(fails)), int(len(applied)), failed_names, rep)
            summary = f"{len(fails)} of {len(applied)} checks failed: " + ", ".join(failed_names)
            payload = {"veto": True, "failed_constraints": failed_names}
            if rev_mode:
                payload.update(
                    event_id=ev_id,
                    parent_event_id=parent_ev,
                    candidate_id=cid,
                    fingerprint=fp,
                    policy_version=pol_ver,
                    evidence_summary=summary,
                )
            msg = self.make_message(
                run_id=ctx["run_id"],
                receivers=["AdaptiveOrchestrator", "Diagnosis Agent", "Optimization Agent", "Audit & Memory Agent"],
                msg_type=MessageType.REJECT,
                payload=payload,
                round_num=round_num,
            )
            return ActionResult(
                status="BLOCKED",
                outputs=summary,
                data={"veto": True, "passed": int(len(applied) - len(fails)), "total": int(len(applied)), "risk_level": "HIGH"},
                messages=[msg],
            )

        # Separate advisory risk monitor (cannot alter the deterministic PASS verdict!)
        ctx["safety_vetoed"] = False
        _attach_candidate_safety(True, int(len(applied)), int(len(applied)), [], rep)
        near_pct = float(self.policy.params.get("near_miss_margin_pct", 5.0))
        risk_feats, near_misses = extract_risk_features(cfg, s, res, rep, rel_interval_width=rel_w, near_miss_pct=near_pct)
        risk_level, stress_prob = self.predict_risk_level(risk_feats)
        warn_issued = risk_level in ("MEDIUM", "HIGH")
        ctx["safety_risk_monitor"] = {
            "risk_level": risk_level,
            "stress_probability": stress_prob,
            "near_misses": near_misses,
            "risk_features": risk_feats,
            "warning_issued": warn_issued,
            "advisory_only": True,
        }

        summary = f"{len(applied)}/{len(applied)} checks passed, recomputed from the schedule itself."
        accept_payload = {
            "veto": False,
            "passed": int(len(applied)),
            "total": int(len(applied)),
            "risk_level": risk_level,
            "stress_probability": stress_prob,
            "near_misses": near_misses,
        }
        if rev_mode:
            accept_payload.update(
                event_id=ev_id,
                parent_event_id=parent_ev,
                candidate_id=cid,
                fingerprint=fp,
                policy_version=pol_ver,
                evidence_summary=summary,
            )
        messages = [
            self.make_message(
                run_id=ctx["run_id"],
                receivers=["AdaptiveOrchestrator", "Audit & Memory Agent", "Insight Agent"],
                msg_type=MessageType.ACCEPT,
                payload=accept_payload,
                round_num=round_num,
            )
        ]
        if warn_issued:
            messages.append(
                self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["Insight Agent", "Risk & Uncertainty Agent"],
                    msg_type=MessageType.WARN,
                    payload={
                        "advisory": True,
                        "risk_level": risk_level,
                        "stress_probability": stress_prob,
                        "near_misses": near_misses,
                    },
                    round_num=round_num,
                )
            )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                "veto": False,
                "passed": int(len(applied)),
                "total": int(len(applied)),
                "risk_level": risk_level,
                "stress_probability": stress_prob,
                "near_misses": near_misses,
                "risk_features": risk_feats,
                "warning_issued": warn_issued,
            },
            messages=messages,
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        outputs = episode.get("outputs") or {}
        warned = outcome.get("risk_warning_issued", outputs.get("warning_issued"))
        stressed = outcome.get("limit_stressed_on_real_day")
        if warned is None or stressed is None:
            return None
        score = 1.0 if bool(warned) == bool(stressed) else -1.0
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=score,
            components={
                "warned": float(bool(warned)),
                "stressed": float(bool(stressed)),
                "risk_features": outputs.get("risk_features") or [],
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update ONLY the advisory risk-monitor logistic weights (deterministic gate untouched, GR-2)."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        w = np.asarray(params.get("risk_weights", [-1.2, 1.0, 1.2, 2.0, 0.4]), dtype=float)
        lr = float(params.get("risk_lr", 0.25))
        l2 = float(params.get("risk_l2", 0.02))

        new_count = 0
        new_seen = list(seen)
        for ep in episodes:
            ep_id = ep.get("episode_id")
            comp = ep.get("reward_components") or {}
            feats = comp.get("risk_features")
            if not ep_id or ep_id in seen or not feats or len(feats) != RISK_FEATURE_DIM:
                continue
            y = float(comp.get("stressed", 0.0))
            x = np.asarray(feats, dtype=float)
            p = _sigmoid(float(w @ x))
            grad = (p - y) * x + l2 * w
            w = np.clip(w - lr * grad, -5.0, 5.0)
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1

        if new_count == 0:
            return None

        new_params = {
            **params,
            "deterministic_gate": True,  # invariant
            "risk_weights": [round(float(v), 5) for v in w],
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "risk_weights": new_params["risk_weights"]},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        return upd

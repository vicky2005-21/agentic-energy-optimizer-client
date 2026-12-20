"""Accountability Agent — online promise-reality calibration & decomposition (Sec 6.5, C4).

Learns a ridge-shrunk online linear calibration model from past (promised, realised)
outcomes conditioned on day-ahead context `[1, promised_saving_usd, uncertainty_ratio, is_weekend]`,
shrinking smoothly from the identity prior `[0, 1, 0, 0]` so early predictions stay stable.
Also outputs an empirical 80% confidence band around the calibrated promise, warns when
the promise trust factor drops below threshold, and preserves exact shift-vs-less-energy
accounting decomposition.
"""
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

CALIB_DIM = 4  # [1.0, promised_usd, promised_usd * uncertainty_ratio, promised_usd * is_weekend]
PRIOR_THETA = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)


def calibration_features(promised_usd: float, uncertainty_ratio: float, is_weekend: int) -> np.ndarray:
    """Build strictly day-ahead calibration feature vector (GR-6)."""
    p = float(promised_usd)
    u = float(np.clip(uncertainty_ratio, 0.0, 1.5))
    w = 1.0 if is_weekend else 0.0
    return np.array([1.0, p, p * u, p * w], dtype=float)


class AccountabilityAgent(BaseAgent):
    """Computes reconciled cost/CO2 accounting and learns a calibrated promise-reality model."""

    name = "Accountability Agent"
    legacy_name = "Carbon Accounting Agent"
    version = "2.0.0"
    depends_on = ["Optimization Agent"]
    role = "Compute cost/CO2 accounting, decompose shifting vs energy reduction, and calibrate promised savings"
    inputs = ["original and optimized schedule", "prices", "carbon intensity", "forecast uncertainty", "past realised outcomes"]
    outputs = ["reconciled accounting", "calibrated promise + 80% range", "hourly table", "real-day measurement"]
    learns = True
    uses_memory = True
    reward_spec = "r = -|realised saving - calibrated promise| / baseline cost"

    def default_policy_params(self) -> dict[str, Any]:
        ridge = 5.0
        return {
            "trust_factor": 1.0,
            "ridge": ridge,
            "coef": PRIOR_THETA.tolist(),
            "XtX": (np.eye(CALIB_DIM) * ridge).tolist(),
            "Xty": (PRIOR_THETA * ridge).tolist(),
            "sum_promised": 0.0,
            "sum_realised": 0.0,
            "residual_buffer": [],
            "warn_trust_threshold": 0.72,
            "warn_uncertainty_threshold": 0.40,
            "seen_episode_ids": [],
            "n_samples": 0,
        }

    def predict_calibrated(
        self,
        promised_usd: float,
        uncertainty_ratio: float,
        is_weekend: int,
    ) -> tuple[float, float, float]:
        """Return `(calibrated_usd, low_80_usd, high_80_usd)` from the active policy."""
        pol = self.policy.params
        n = int(pol.get("n_samples", 0))
        if n == 0:
            p = float(promised_usd)
            band = abs(p) * max(float(uncertainty_ratio), 0.15)
            return p, p - band, p + band
        theta = np.asarray(pol.get("coef", PRIOR_THETA.tolist()), dtype=float)
        x = calibration_features(promised_usd, uncertainty_ratio, is_weekend)
        cal = float(theta @ x)
        # Keep calibration physically reasonable relative to raw promise
        if promised_usd >= 0:
            cal = float(np.clip(cal, -0.5 * promised_usd, 1.3 * promised_usd + 10.0))
        res_buf = pol.get("residual_buffer") or []
        if len(res_buf) >= 5:
            q_lo, q_hi = np.quantile(np.asarray(res_buf, dtype=float), [0.10, 0.90])
            lo, hi = cal + float(q_lo), cal + float(q_hi)
        else:
            half = max(abs(promised_usd) * 0.25, 1.0)
            lo, hi = cal - half, cal + half
        return cal, lo, hi

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        req = ctx["req"]
        day = ctx["day"]
        run_id = ctx["run_id"]
        fc_df = ctx["fc"]["forecast"]
        mean_fc = max(float(fc_df["forecast_kwh"].mean()), 1e-6)
        unc_ratio = float((fc_df["upper_kwh"] - fc_df["lower_kwh"]).mean() / mean_fc)
        is_weekend = int(day.dayofweek >= 5)

        query = {"plant_key": req.dataset_name, "is_weekend": is_weekend}
        recalled = self.memory.recall(
            similar_to=query, k=5, before_date=str(day.date()), exclude_run_id=run_id
        )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={
                "actual_known": bool(ctx["fc"]["actual_known"]),
                "uncertainty_ratio": unc_ratio,
                "is_weekend": is_weekend,
            },
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=req.dataset_name),
            summary={
                "plant_key": req.dataset_name,
                "forecast_date": str(day.date()),
                "actual_known": bool(ctx["fc"]["actual_known"]),
                "is_weekend": is_weekend,
                "forecast_uncertainty_ratio": round(unc_ratio, 4),
                "recalled_count": len(recalled),
            },
        )

    def decide(self, obs: Observation) -> Decision:
        pol = self.policy.params
        trust = float(pol.get("trust_factor", 1.0))
        unc = float(obs.context.get("uncertainty_ratio", obs.summary.get("forecast_uncertainty_ratio", 0.15)))
        warn_trust = float(pol.get("warn_trust_threshold", 0.72))
        warn_unc = float(pol.get("warn_uncertainty_threshold", 0.40))
        unreliable = (trust < warn_trust and int(pol.get("n_samples", 0)) >= 3) or (unc > warn_unc)

        chosen = Option(
            name="calibrated_accounting_with_warning" if unreliable else "calibrated_accounting",
            params={
                "trust_factor": trust,
                "warn_unreliable": unreliable,
                "uncertainty_ratio": unc,
                "n_samples": int(pol.get("n_samples", 0)),
            },
            score=1.0,
            rationale=(
                f"Apply learned calibration (trust {trust:.2f}, n={int(pol.get('n_samples', 0))})"
                + (" and flag unreliable promise." if unreliable else ".")
            ),
        )
        alt = Option(
            name="raw_accounting_only",
            params={"trust_factor": 1.0, "warn_unreliable": False},
            score=0.4,
            rationale="Unadjusted model-promised saving without historical calibration.",
        )
        return Decision(
            chosen=chosen,
            options=[chosen, alt],
            confidence=float(np.clip(trust, 0.25, 0.98)),
            reason=(
                f"Compute reconciled cost/CO2 savings and calibrate promise using trust factor {trust:.2f} "
                f"({int(pol.get('n_samples', 0))} past outcomes)."
            ),
            exploratory=False,
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        s, res = ctx["signals"], ctx["result"]
        acc = S.account(res["x"], s["X0"], s["p"], s["c"])
        ctx["accounting"] = acc
        ctx["hourly"] = S.hourly_table(s, res)
        actual = ctx["fc"]["forecast"]["actual_kwh"].values.astype(float)
        ctx["measured"] = (
            S.apply_to_actual(ctx["cfg"], s, res, actual, ctx["price"], ctx["carbon"])
            if ctx["fc"]["actual_known"]
            else None
        )

        unc = float(decision.chosen.params.get("uncertainty_ratio", 0.15))
        is_weekend = int(ctx["day"].dayofweek >= 5)
        raw_promised = float(acc["cost_savings_usd"])
        cal_usd, cal_lo, cal_hi = self.predict_calibrated(raw_promised, unc, is_weekend)
        trust = float(self.policy.params.get("trust_factor", 1.0))
        warn_unreliable = bool(decision.chosen.params.get("warn_unreliable", False))

        ctx["calibrated_promise"] = {
            "raw_promised_usd": raw_promised,
            "calibrated_usd": cal_usd,
            "lower_80_usd": cal_lo,
            "upper_80_usd": cal_hi,
            "trust_factor": trust,
            "unreliable_warning": warn_unreliable,
        }
        if ctx.get("revision_mode"):
            cid = str(ctx.get("active_candidate_id", f"P{int(ctx.get('round', 1))}"))
            cand = next((c for c in (ctx.get("candidates") or []) if c["candidate_id"] == cid), None)
            if cand is not None:
                cand["accounting"] = acc
                cand["accountability_verdict"] = {
                    "candidate_id": cid,
                    "fingerprint": cand["fingerprint"],
                    "accounting": acc,
                    "calibrated_promise": dict(ctx["calibrated_promise"]),
                    "policy_version": self.policy.version,
                }

        summary = (
            f"Cost ${acc['baseline_cost_usd']:,.2f} -> ${acc['optimized_cost_usd']:,.2f} "
            f"({acc['cost_savings_pct']:.1f}%); CO2 {acc['baseline_co2_kg']:,.0f} -> "
            f"{acc['optimized_co2_kg']:,.0f} kg ({acc['co2_reduction_pct']:.1f}%); "
            f"totals reconcile: {'yes' if acc['reconciled'] else 'NO'}."
        )
        round_num = int(ctx.get("round", 1))
        messages = [
            self.make_message(
                run_id=ctx["run_id"],
                receivers=["Insight Agent", "Report Agent", "Audit & Memory Agent"],
                msg_type=MessageType.INFORM,
                payload={
                    "promised_cost_savings_usd": raw_promised,
                    "calibrated_cost_savings_usd": cal_usd,
                    "calibrated_low_80_usd": cal_lo,
                    "calibrated_high_80_usd": cal_hi,
                    "trust_factor": trust,
                    "baseline_cost_usd": float(acc["baseline_cost_usd"]),
                    "co2_avoided_kg": float(acc["co2_avoided_kg"]),
                    "reconciled": bool(acc["reconciled"]),
                },
                round_num=round_num,
            )
        ]
        if warn_unreliable:
            messages.append(
                self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["Insight Agent", "AdaptiveOrchestrator"],
                    msg_type=MessageType.WARN,
                    payload={
                        "reason": "promise_calibration_unreliable",
                        "trust_factor": trust,
                        "forecast_uncertainty_ratio": unc,
                    },
                    round_num=round_num,
                )
            )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                "promised_cost_savings_usd": raw_promised,
                "calibrated_cost_savings_usd": cal_usd,
                "calibrated_low_80_usd": cal_lo,
                "calibrated_high_80_usd": cal_hi,
                "trust_factor": trust,
                "baseline_cost_usd": float(acc["baseline_cost_usd"]),
                "forecast_uncertainty_ratio": unc,
                "is_weekend": is_weekend,
                "reconciled": bool(acc["reconciled"]),
            },
            messages=messages,
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        realised = outcome.get("realised_cost_savings_usd")
        outputs = episode.get("outputs") or {}
        calibrated = outputs.get("calibrated_cost_savings_usd", outputs.get("promised_cost_savings_usd"))
        raw_promised = outputs.get("promised_cost_savings_usd", calibrated)
        baseline_cost = outcome.get("baseline_cost_usd", outputs.get("baseline_cost_usd"))
        if realised is None or calibrated is None or baseline_cost is None:
            return None
        denom = max(abs(float(baseline_cost)), 1e-6)
        cal_gap = abs(float(realised) - float(calibrated))
        raw_gap = abs(float(realised) - float(raw_promised))
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=-cal_gap / denom,
            components={
                "abs_promise_gap_usd": cal_gap,
                "raw_promise_gap_usd": raw_gap,
                "realised_cost_savings_usd": float(realised),
                "promised_cost_savings_usd": float(raw_promised),
                "calibrated_cost_savings_usd": float(calibrated),
                "baseline_cost_usd": float(baseline_cost),
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update ridge-shrunk calibration model from newly rewarded outcomes."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        ridge = float(params.get("ridge", 5.0))
        XtX = np.asarray(params.get("XtX", (np.eye(CALIB_DIM) * ridge).tolist()), dtype=float)
        Xty = np.asarray(params.get("Xty", (PRIOR_THETA * ridge).tolist()), dtype=float)
        sum_prom = float(params.get("sum_promised", 0.0))
        sum_real = float(params.get("sum_realised", 0.0))
        res_buf = list(params.get("residual_buffer") or [])
        n_samples = int(params.get("n_samples", 0))

        ordered = sorted(episodes, key=lambda e: (e.get("forecast_date") or "", e.get("created_utc") or ""))
        new_count = 0
        new_seen = list(seen)
        plant_key: str | None = None

        for ep in ordered:
            ep_id = ep.get("episode_id")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or ep.get("reward") is None:
                continue
            realised = comp.get("realised_cost_savings_usd")
            promised = comp.get("promised_cost_savings_usd")
            if realised is None or promised is None:
                continue

            obs = ep.get("observation") or {}
            outputs = ep.get("outputs") or {}
            unc = float(outputs.get("forecast_uncertainty_ratio", obs.get("forecast_uncertainty_ratio", 0.15)))
            wknd = int(outputs.get("is_weekend", obs.get("is_weekend", 0)))
            x = calibration_features(float(promised), unc, wknd)

            XtX = XtX + np.outer(x, x)
            Xty = Xty + float(realised) * x
            sum_prom += float(promised)
            sum_real += float(realised)

            cal_pred = float(comp.get("calibrated_cost_savings_usd", promised))
            res_buf.append(float(realised) - cal_pred)
            res_buf = res_buf[-60:]

            seen.add(ep_id)
            new_seen.append(ep_id)
            n_samples += 1
            new_count += 1
            if obs.get("plant_key"):
                plant_key = str(obs["plant_key"])

        if new_count == 0:
            return None

        try:
            theta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            theta = np.linalg.pinv(XtX) @ Xty

        trust = (
            float(np.clip(sum_real / max(abs(sum_prom), 1e-6), 0.15, 1.35))
            if abs(sum_prom) > 1e-6
            else 1.0
        )
        new_params = {
            **params,
            "trust_factor": round(trust, 4),
            "coef": [round(float(v), 6) for v in theta],
            "XtX": XtX.tolist(),
            "Xty": Xty.tolist(),
            "sum_promised": round(sum_prom, 4),
            "sum_realised": round(sum_real, 4),
            "residual_buffer": [round(float(v), 4) for v in res_buf],
            "seen_episode_ids": new_seen[-500:],
            "n_samples": n_samples,
        }
        evidence = {
            "episodes_processed": new_count,
            "n_samples": n_samples,
            "trust_factor": new_params["trust_factor"],
            "coef": new_params["coef"],
            "mean_abs_residual_usd": round(float(np.mean(np.abs(res_buf))), 3) if res_buf else 0.0,
        }
        update = self.policy_store.commit_update(
            self.name,
            new_params,
            evidence,
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None

        if plant_key:
            self.memory.remember_fact(
                plant_key,
                "promise_trust_factor",
                new_params["trust_factor"],
                confidence=min(0.95, 0.5 + 0.03 * n_samples),
            )
        return update

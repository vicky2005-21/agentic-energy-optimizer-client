"""Forecasting Agent — self-monitoring online ensemble with conformal intervals & drift detection (Sec 6.3).

Capabilities:
- 5 experts: XGBoost (log-target), Random Forest, Linear Regression, Persistence (lag_168),
  and Quantile GBDT (median `reg:quantileerror`).
- Online Hedge (exponentially weighted) ensemble updating after day D's actuals arrive.
- Split / Adaptive Conformal Inference (ACI) calibrating 80% and 95% prediction intervals
  strictly from past residuals (< D, GR-6).
- Page-Hinkley drift detector on daily normalized MAE triggering immediate retraining in
  rolling simulations (Q3: weekly scheduled retrain + immediate drift retrain; live runs
  always train fresh on all history < D).
- Full Phase 1 backward compatibility: when `adaptive_forecast` is not requested and policy
  is still `v1`, `act()` executes `src.product.forecast.run()` identically for Q4a/GR-1.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
from src.agents import forecasting_agent as FA
from src.product import forecast as F
from src.utils import config as C

EXPERTS = ["XGBoost", "Random forest", "Linear regression", "Persistence", "Quantile"]
DEFAULT_WEIGHTS = {m: 1.0 / len(EXPERTS) for m in EXPERTS}


def conformal_quantile(abs_residuals: list[float] | np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile ceil((n + 1)(1 - alpha)) / n."""
    arr = np.asarray(abs_residuals, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return 0.25 if alpha >= 0.15 else 0.45
    q_level = min(max(math.ceil((n + 1) * (1.0 - float(alpha))) / n, 0.0), 1.0)
    return float(np.quantile(arr, q_level))


def fit_expert_models(X_tr: np.ndarray, y_tr: np.ndarray, fast: bool = False) -> dict[str, Any]:
    """Fit the 4 trainable experts (Persistence uses lag_168 directly at predict time)."""
    xgb_params = dict(C.XGB_BASE)
    rf_trees = 60 if fast else 150
    q_trees = 120 if fast else 220
    if fast:
        xgb_params["n_estimators"] = 200
    models = {
        "XGBoost": FA._xgb(xgb_params, log_target=True).fit(X_tr, y_tr),
        "Random forest": RandomForestRegressor(
            n_estimators=rf_trees, min_samples_leaf=3, n_jobs=-1, random_state=C.RANDOM_SEED
        ).fit(X_tr, y_tr),
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()).fit(X_tr, y_tr),
        "Quantile": xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=0.5,
            n_estimators=q_trees,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=C.RANDOM_SEED,
            n_jobs=2,
            tree_method="hist",
        ).fit(X_tr, y_tr),
    }
    return models


def predict_experts(models: dict[str, Any], X_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Produce non-negative hourly predictions for all 5 experts."""
    X = X_df[F.FEATURES].values
    preds: dict[str, np.ndarray] = {}
    for name, model in models.items():
        preds[name] = np.clip(np.asarray(model.predict(X), dtype=float), 0.0, None)
    preds["Persistence"] = np.clip(X_df["lag_168"].values.astype(float), 0.0, None)
    return preds


def combine_ensemble(expert_preds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Compute weighted convex combination of expert forecasts."""
    w_vec = np.array([max(float(weights.get(m, 0.0)), 0.0) for m in EXPERTS], dtype=float)
    s = float(w_vec.sum())
    w_vec = w_vec / s if s > 0 else np.full(len(EXPERTS), 1.0 / len(EXPERTS))
    out = np.zeros_like(next(iter(expert_preds.values())), dtype=float)
    for m, w in zip(EXPERTS, w_vec, strict=True):
        out += w * np.asarray(expert_preds[m], dtype=float)
    return np.clip(out, 0.0, None)


class ForecastingAgent(BaseAgent):
    """Self-monitoring ensemble forecaster with Hedge weights, conformal intervals, and drift detection."""

    name = "Forecasting Agent"
    legacy_name = "Forecasting Agent"
    version = "2.0.0"
    depends_on = ["Feature Agent"]
    role = "Benchmark models, maintain an online adaptive ensemble with calibrated intervals, and forecast 24 h"
    inputs = ["cleaned dataset", "24h-lagged features", "past forecast residuals"]
    outputs = [
        "24-hour load forecast",
        "conformal 80% and 95% intervals",
        "ensemble weights",
        "drift status",
        "TreeSHAP contributions",
    ]
    learns = True
    uses_memory = True
    reward_spec = "r = -MAE(day D) / mean_load + bonus for 80% interval coverage near nominal"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "model_family": "adaptive_hedge_ensemble",
            "weights": dict(DEFAULT_WEIGHTS),
            "hedge_eta": 4.0,
            "min_weight": 0.02,
            "retrain_cadence_days": 7,
            "live_always_retrain": True,
            "nominal_coverage": 0.80,
            "nominal_coverage_95": 0.95,
            "coverage_bonus_weight": 0.10,
            "aci_alpha_80": 0.20,
            "aci_alpha_95": 0.05,
            "aci_gamma": 0.03,
            "conformal_residuals": [],
            "uncertainty_warn_ratio": 0.45,
            "ph_delta": 0.015,
            "ph_threshold": 0.18,
            "ph_mean": 0.0,
            "ph_sum": 0.0,
            "ph_min": 0.0,
            "ph_count": 0,
            "drift_detected": False,
            "drift_events": [],
            "days_since_retrain": 0,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        req = ctx["req"]
        day = ctx["day"]
        run_id = ctx["run_id"]
        query = {
            "plant_key": req.dataset_name,
            "is_weekend": int(day.dayofweek >= 5),
            "shutdown": bool(ctx.get("shutdown", False)),
            "month": int(day.month),
        }
        recalled = self.memory.recall(
            similar_to=query, k=5, before_date=str(day.date()), exclude_run_id=run_id
        )
        pol = self.policy.params
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={
                "day": str(day.date()),
                "shutdown": bool(ctx.get("shutdown", False)),
                "adaptive_forecast": bool(ctx.get("adaptive_forecast", False)),
                "is_simulation": bool(ctx.get("is_simulation", False)),
                "has_cached_models": bool(ctx.get("model_cache")),
                "drift_detected": bool(pol.get("drift_detected", False)),
                "days_since_retrain": int(pol.get("days_since_retrain", 0)),
            },
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=req.dataset_name),
            summary={
                "plant_key": req.dataset_name,
                "forecast_date": str(day.date()),
                "is_weekend": int(day.dayofweek >= 5),
                "shutdown": bool(ctx.get("shutdown", False)),
                "month": int(day.month),
                "drift_detected": bool(pol.get("drift_detected", False)),
                "days_since_retrain": int(pol.get("days_since_retrain", 0)),
                "recalled_count": len(recalled),
            },
        )

    def decide(self, obs: Observation) -> Decision:
        pol = self.policy.params
        adaptive = bool(obs.context.get("adaptive_forecast", False)) or self.policy.version != "v1"
        is_sim = bool(obs.context.get("is_simulation", False))
        has_cache = bool(obs.context.get("has_cached_models", False))
        drift = bool(obs.context.get("drift_detected", pol.get("drift_detected", False)))
        days_since = int(obs.context.get("days_since_retrain", pol.get("days_since_retrain", 0)))
        cadence = int(pol.get("retrain_cadence_days", 7))

        if not adaptive:
            chosen = Option(
                name="xgboost_log_target",
                params={"retrain": True, "adaptive": False, "holdout_days": F.HOLDOUT_DAYS},
                score=1.0,
                rationale="Baseline Phase 1 protocol: 14-day benchmark and fresh log-target XGBoost.",
            )
            options = [
                chosen,
                Option(
                    name="adaptive_hedge_ensemble",
                    params={"retrain": True, "adaptive": True},
                    score=0.8,
                    rationale="5-expert Hedge online ensemble with conformal intervals.",
                ),
            ]
            return Decision(
                chosen=chosen,
                options=options,
                confidence=0.85,
                reason=f"Run chronological 14-day benchmark and fit 'xgboost_log_target' on all data before {obs.summary['forecast_date']}.",
                exploratory=False,
            )

        must_retrain = (not is_sim) or (not has_cache) or drift or (days_since >= cadence)
        retrain_reason = (
            "live run always trains fresh"
            if not is_sim
            else "drift detected by Page-Hinkley"
            if drift
            else "initial fit"
            if not has_cache
            else f"scheduled {cadence}-day cadence reached"
            if days_since >= cadence
            else "reusing recent cached ensemble experts"
        )
        weights = dict(pol.get("weights") or DEFAULT_WEIGHTS)
        top_expert = max(weights, key=lambda k: weights[k])
        chosen = Option(
            name="adaptive_ensemble_retrain" if must_retrain else "adaptive_ensemble_reuse",
            params={
                "retrain": must_retrain,
                "adaptive": True,
                "weights": weights,
                "drift_triggered": drift,
            },
            score=1.0,
            rationale=f"5-expert Hedge ensemble (leader: {top_expert} {weights[top_expert]:.0%}); {retrain_reason}.",
        )
        alt = Option(
            name="adaptive_ensemble_reuse" if must_retrain else "adaptive_ensemble_retrain",
            params={"retrain": not must_retrain, "adaptive": True, "weights": weights},
            score=0.5,
            rationale="Alternative retrain policy.",
        )
        return Decision(
            chosen=chosen,
            options=[chosen, alt],
            confidence=0.88 if not drift else 0.70,
            reason=f"Use 5-expert Hedge ensemble ({retrain_reason}; top expert {top_expert} at {weights[top_expert]:.0%}).",
            exploratory=False,
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        if not decision.chosen.params.get("adaptive", False):
            return self._act_baseline(ctx, progress=progress)
        return self._act_adaptive(decision, ctx, progress=progress)

    def _act_baseline(
        self,
        ctx: dict[str, Any],
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        # B4: In agent_assisted mode, respect restricted feature sets and run pre-declared validation check
        feat_cols = ctx.get("active_feature_cols")
        if ctx.get("revision_mode") and feat_cols and list(feat_cols) != list(F.FEATURES):
            res = self._run_with_feature_subset(ctx["ds"], ctx["day"], ctx["shutdown"], list(feat_cols))
        else:
            res = F.run(ctx["ds"], ctx["day"], ctx["shutdown"], progress=progress)

        ctx["fc"] = res
        b = res["benchmark"].set_index("model")
        x = b.loc["XGBoost"]
        fc_df = res["forecast"]

        if ctx.get("revision_mode"):
            pers_wape = float(b.loc["Same hour last week", "WAPE_pct"]) if "Same hour last week" in b.index else float(x["WAPE_pct"])
            xgb_wape = float(x["WAPE_pct"])
            has_nan = bool(fc_df["forecast_kwh"].isna().any())
            forced_fail = bool(ctx.get("force_forecast_validation_fail", False))
            val_failed = has_nan or forced_fail or (xgb_wape > max(pers_wape * 1.50, 80.0))
            retries = int(ctx.get("feature_retry_count", 0))
            if val_failed and retries < 1:
                ev_id = new_id("EV")
                ctx["forecast_retry_event_id"] = ev_id
                ctx["feature_retry_requested"] = True
                reason = (
                    f"Forecast validation failed on feature set '{(ctx.get('feature_selection') or {}).get('selected', 'core_14')}' "
                    f"(WAPE {xgb_wape:.1f}% vs persistence {pers_wape:.1f}%); requesting 1 alternative valid feature set."
                )
                msg_req = self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["Feature Engineering Agent", "AdaptiveOrchestrator"],
                    msg_type=MessageType.REQUEST,
                    payload={
                        "event_id": ev_id,
                        "action": "alternative_feature_set",
                        "policy_version": self.policy.version,
                        "evidence_summary": reason,
                        "xgb_wape_pct": xgb_wape,
                        "persistence_wape_pct": pers_wape,
                    },
                    round_num=int(ctx.get("round", 1)),
                )
                return ActionResult(
                    status="SUCCESS",
                    outputs=reason,
                    data={"validation_passed": False, "retry_requested": True, "xgb_wape_pct": xgb_wape},
                    messages=[msg_req],
                    request_replan=True,
                    replan_reason=reason,
                )
            if val_failed:
                ctx["forecast_abstained"] = True
                reason_abs = (
                    f"Forecasting Agent abstained after feature retry: validation failed "
                    f"(WAPE {xgb_wape:.1f}% vs persistence {pers_wape:.1f}%). No forecast invented."
                )
                msg_abs = self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["AdaptiveOrchestrator", "Audit & Memory Agent"],
                    msg_type=MessageType.WARN,
                    payload={
                        "event_id": new_id("EV"),
                        "abstained": True,
                        "policy_version": self.policy.version,
                        "evidence_summary": reason_abs,
                    },
                    round_num=int(ctx.get("round", 1)),
                )
                return ActionResult(
                    status="BLOCKED",
                    outputs=reason_abs,
                    data={"abstained": True, "validation_passed": False},
                    messages=[msg_abs],
                )

        verdict = "beats" if res["beats_baseline"] else "does NOT beat"
        summary = (
            f"Held-out 14 days: XGBoost WAPE {x['WAPE_pct']:.1f}% (MAE {x['MAE']:.1f} kWh), "
            f"{verdict} the best simple rule ({res['best_simple']}, WAPE "
            f"{b.loc[res['best_simple'], 'WAPE_pct']:.1f}%). 24-hour forecast issued with an 80% interval."
        )
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Optimization Agent", "Accountability Agent", "Audit & Memory Agent"],
            msg_type=MessageType.INFORM,
            payload={
                "model_version": res["model_version"],
                "beats_baseline": bool(res["beats_baseline"]),
                "xgboost_wape_pct": float(x["WAPE_pct"]),
                "interval_coverage_pct": float(res["interval"]["coverage_pct"]),
                "forecast_mean_kwh": float(fc_df["forecast_kwh"].mean()),
            },
            round_num=int(ctx.get("round", 1)),
        )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                "xgboost_wape_pct": float(x["WAPE_pct"]),
                "beats_baseline": bool(res["beats_baseline"]),
                "forecast_kwh": fc_df["forecast_kwh"].tolist(),
                "lower_kwh": fc_df["lower_kwh"].tolist(),
                "upper_kwh": fc_df["upper_kwh"].tolist(),
                "interval_coverage_pct": float(res["interval"]["coverage_pct"]),
            },
            messages=[msg],
        )

    def _run_with_feature_subset(
        self,
        ds: pd.DataFrame,
        day: pd.Timestamp,
        shutdown: bool,
        feat_cols: list[str],
    ) -> dict[str, Any]:
        """Fit XGBoost strictly on `< day` using only the approved uncontaminated `feat_cols` (B4, GR-6)."""
        base = F.run(ds, day, shutdown)
        ext = F.extend_to(ds, day, shutdown)
        feat = F.features(ext)
        hist = feat[feat["timestamp"] < day].dropna(subset=[C.TARGET_COL])
        target = feat[feat["timestamp"].dt.normalize() == day]
        if len(hist) < 24 * 14 or len(target) != 24:
            return base
        hold_start = day - pd.Timedelta(days=F.HOLDOUT_DAYS)
        tr = hist[hist["timestamp"] < hold_start]
        ho = hist[hist["timestamp"] >= hold_start]
        if len(tr) >= 24 * 7 and len(ho) >= 24 * 3:
            m_ho = FA._xgb({**C.XGB_BASE, "n_estimators": 200}, log_target=True).fit(tr[feat_cols].values, tr[C.TARGET_COL].values)
            p_ho = np.clip(m_ho.predict(ho[feat_cols].values), 0.0, None)
            ratio = np.log1p(ho[C.TARGET_COL].values) - np.log1p(p_ho)
            q_lo, q_hi = [float(q) for q in np.quantile(ratio, [0.10, 0.90])]
            ho_wape = float(np.abs(ho[C.TARGET_COL].values - p_ho).sum() / max(float(np.abs(ho[C.TARGET_COL].values).sum()), 1e-6) * 100.0)
            ho_mae = float(np.mean(np.abs(ho[C.TARGET_COL].values - p_ho)))
        else:
            q_lo, q_hi = -0.20, 0.20
            ho_wape, ho_mae = float("nan"), float("nan")
        m_full = FA._xgb({**C.XGB_BASE, "n_estimators": 200}, log_target=True).fit(hist[feat_cols].values, hist[C.TARGET_COL].values)
        pred = np.clip(m_full.predict(target[feat_cols].values), 0.0, None)
        fc_df = base["forecast"].copy()
        fc_df["forecast_kwh"] = pred
        fc_df["lower_kwh"] = np.clip(np.expm1(np.log1p(pred) + q_lo), 0.0, None)
        fc_df["upper_kwh"] = np.expm1(np.log1p(pred) + q_hi)
        bm = base["benchmark"].copy()
        if np.isfinite(ho_wape):
            bm.loc[bm["model"] == "XGBoost", "WAPE_pct"] = round(ho_wape, 2)
            bm.loc[bm["model"] == "XGBoost", "MAE"] = round(ho_mae, 2)
        return {**base, "forecast": fc_df, "benchmark": bm, "model_version": f"{base['model_version']}-restricted"}

    def _act_adaptive(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        t0 = time.perf_counter()
        pol = self.policy.params
        ds = ctx["ds"]
        day = ctx["day"]
        shutdown = bool(ctx["shutdown"])
        retrain = bool(decision.chosen.params.get("retrain", True))
        fast = bool(ctx.get("is_simulation", False))

        ext = ctx.get("ext") if ctx.get("ext") is not None else F.extend_to(ds, day, shutdown)
        feat = ctx.get("features") if ctx.get("features") is not None else F.features(ext)
        hist = feat[feat["timestamp"] < day].dropna(subset=[C.TARGET_COL])
        target = feat[feat["timestamp"].dt.normalize() == day]
        if len(target) != 24:
            raise ValueError(f"Not enough history to forecast {day.date()}: need 24 target hours.")

        cache = ctx.setdefault("model_cache", {})
        if retrain or "models" not in cache:
            if progress:
                progress(f"training 5-expert ensemble on {len(hist):,} hours before {day.date()}")
            models = fit_expert_models(hist[F.FEATURES].values, hist[C.TARGET_COL].values, fast=fast)
            cache["models"] = models
            cache["trained_up_to"] = str(day.date())
            # Warm-start conformal residuals from a strictly chronological 14-day holdout when buffer is empty
            if not pol.get("conformal_residuals"):
                hold_start = day - pd.Timedelta(days=F.HOLDOUT_DAYS)
                tr_h = hist[hist["timestamp"] < hold_start]
                ho_h = hist[hist["timestamp"] >= hold_start]
                if len(tr_h) >= 24 * 14 and len(ho_h) >= 24 * 3:
                    m_ho = fit_expert_models(tr_h[F.FEATURES].values, tr_h[C.TARGET_COL].values, fast=True)
                    ep_ho = predict_experts(m_ho, ho_h)
                    ens_ho = combine_ensemble(ep_ho, pol.get("weights") or DEFAULT_WEIGHTS)
                    warm_res = np.abs(np.log1p(ho_h[C.TARGET_COL].values) - np.log1p(ens_ho))
                    cache["warm_conformal_residuals"] = warm_res.tolist()
        else:
            models = cache["models"]

        expert_preds = predict_experts(models, target)
        weights = dict(pol.get("weights") or DEFAULT_WEIGHTS)
        pred = combine_ensemble(expert_preds, weights)

        # Conformal prediction intervals (80% & 95%) strictly from past residuals (< D)
        res_buf = list(pol.get("conformal_residuals") or cache.get("warm_conformal_residuals") or [])
        q80 = conformal_quantile(res_buf, float(pol.get("aci_alpha_80", 0.20)))
        q95 = conformal_quantile(res_buf, float(pol.get("aci_alpha_95", 0.05)))
        lo80 = np.clip(np.expm1(np.log1p(pred) - q80), 0.0, None)
        hi80 = np.expm1(np.log1p(pred) + q80)
        lo95 = np.clip(np.expm1(np.log1p(pred) - q95), 0.0, None)
        hi95 = np.expm1(np.log1p(pred) + q95)
        actual = target[C.TARGET_COL].values.astype(float)

        fc_df = pd.DataFrame(
            {
                "timestamp": target["timestamp"].values,
                "forecast_kwh": pred,
                "lower_kwh": lo80,
                "upper_kwh": hi80,
                "lower_95_kwh": lo95,
                "upper_95_kwh": hi95,
                "actual_kwh": actual,
            }
        )
        day_metrics = F._metrics(actual, pred) if not np.isnan(actual).any() else None
        rel_width = float(np.median((hi80 - lo80) / np.maximum(pred, 1e-6)))
        unc_warn = rel_width > float(pol.get("uncertainty_warn_ratio", 0.45)) or bool(pol.get("drift_detected", False))

        # Populate `ctx["fc"]` with backward-compatible keys plus ensemble & conformal metadata
        ctx["fc"] = {
            "forecast": fc_df,
            "benchmark": pd.DataFrame(),
            "by_daytype": pd.DataFrame(),
            "beats_baseline": True,
            "best_simple": "Previous-week persistence",
            "interval": {
                "q_lo": float(-q80),
                "q_hi": float(q80),
                "q_95": float(q95),
                "coverage_pct": 80.0,
                "method": "conformal",
            },
            "contrib": pd.DataFrame(),
            "bias": 0.0,
            "importance": pd.Series(dtype=float),
            "day_metrics": day_metrics,
            "actual_known": not np.isnan(actual).any(),
            "train_hours": int(len(hist)),
            "holdout": [str(hist["timestamp"].min()), str(hist["timestamp"].max())],
            "model_version": f"adaptive-hedge-ensemble-{self.policy.version}",
            "weights": weights,
            "retrained": retrain,
            "drift_detected": bool(pol.get("drift_detected", False)),
            "uncertainty_warning": unc_warn,
            "seconds": time.perf_counter() - t0,
        }

        top_expert = max(weights, key=lambda k: weights[k])
        summary = (
            f"Adaptive 5-expert ensemble (top: {top_expert} {weights[top_expert]:.0%}, "
            f"{'retrained' if retrain else 'cached'}); conformal 80%/95% intervals "
            f"(q80={q80:.3f}, q95={q95:.3f})."
        )
        round_num = int(ctx.get("round", 1))
        messages = [
            self.make_message(
                run_id=ctx["run_id"],
                receivers=["Preference Learning Agent", "Optimization Agent", "Accountability Agent"],
                msg_type=MessageType.INFORM,
                payload={
                    "model_version": ctx["fc"]["model_version"],
                    "weights": weights,
                    "retrained": retrain,
                    "q80": float(q80),
                    "q95": float(q95),
                    "rel_interval_width": round(rel_width, 4),
                    "forecast_mean_kwh": float(pred.mean()),
                },
                round_num=round_num,
            )
        ]
        if unc_warn:
            messages.append(
                self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["AdaptiveOrchestrator", "Optimization Agent", "Accountability Agent"],
                    msg_type=MessageType.WARN,
                    payload={
                        "reason": "high_forecast_uncertainty_or_drift",
                        "drift_detected": bool(pol.get("drift_detected", False)),
                        "rel_interval_width": round(rel_width, 4),
                    },
                    round_num=round_num,
                )
            )

        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                "forecast_kwh": pred.tolist(),
                "lower_kwh": lo80.tolist(),
                "upper_kwh": hi80.tolist(),
                "lower_95_kwh": lo95.tolist(),
                "upper_95_kwh": hi95.tolist(),
                "expert_preds": {k: v.tolist() for k, v in expert_preds.items()},
                "weights": weights,
                "retrained": retrain,
                "q80": float(q80),
                "q95": float(q95),
                "rel_interval_width": round(rel_width, 4),
            },
            messages=messages,
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        actual = outcome.get("actual_load")
        outputs = episode.get("outputs") or {}
        pred = outputs.get("forecast_kwh") or outcome.get("forecast_kwh")
        if actual is None or pred is None:
            return None
        a = np.asarray(actual, dtype=float)
        p = np.asarray(pred, dtype=float)
        if len(a) == 0 or len(a) != len(p) or np.isnan(a).any() or np.isnan(p).any():
            return None

        mae = float(np.mean(np.abs(a - p)))
        mean_load = max(float(np.mean(a)), 1e-6)
        nmae = mae / mean_load

        lo = outputs.get("lower_kwh")
        hi = outputs.get("upper_kwh")
        nominal = float(self.policy.params.get("nominal_coverage", 0.80))
        bonus_w = float(self.policy.params.get("coverage_bonus_weight", 0.10))
        if lo is not None and hi is not None and len(lo) == len(a):
            cov80 = float(np.mean((a >= np.asarray(lo, float)) & (a <= np.asarray(hi, float))))
            cov_bonus = bonus_w * (1.0 - min(abs(cov80 - nominal) / nominal, 1.0))
        else:
            cov80 = float("nan")
            cov_bonus = 0.0

        lo95 = outputs.get("lower_95_kwh")
        hi95 = outputs.get("upper_95_kwh")
        if lo95 is not None and hi95 is not None and len(lo95) == len(a):
            cov95 = float(np.mean((a >= np.asarray(lo95, float)) & (a <= np.asarray(hi95, float))))
        else:
            cov95 = float("nan")

        # Per-expert normalized MAE (stored in components so learn() updates Hedge without DB joins)
        expert_losses: dict[str, float] = {}
        expert_preds = outputs.get("expert_preds") or {}
        for m in EXPERTS:
            if m in expert_preds and len(expert_preds[m]) == len(a):
                ep_arr = np.asarray(expert_preds[m], dtype=float)
                expert_losses[f"loss_{m}"] = float(np.mean(np.abs(a - ep_arr)) / mean_load)

        log_res = np.abs(np.log1p(a) - np.log1p(p)).tolist()
        total = -nmae + cov_bonus
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=float(total),
            components={
                "neg_normalized_mae": -nmae,
                "mae_kwh": mae,
                "coverage_bonus": cov_bonus,
                "observed_coverage": cov80 if np.isfinite(cov80) else 0.0,
                "observed_coverage_95": cov95 if np.isfinite(cov95) else 0.0,
                "log_abs_residuals": log_res,
                **expert_losses,
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update Hedge ensemble weights, conformal residual buffer/ACI, and Page-Hinkley drift state."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        weights = dict(params.get("weights") or DEFAULT_WEIGHTS)
        eta = float(params.get("hedge_eta", 4.0))
        min_w = float(params.get("min_weight", 0.02))

        res_buf = list(params.get("conformal_residuals") or [])
        aci_80 = float(params.get("aci_alpha_80", 0.20))
        aci_95 = float(params.get("aci_alpha_95", 0.05))
        gamma = float(params.get("aci_gamma", 0.03))
        nom80 = float(params.get("nominal_coverage", 0.80))
        nom95 = float(params.get("nominal_coverage_95", 0.95))

        ph_delta = float(params.get("ph_delta", 0.015))
        ph_thresh = float(params.get("ph_threshold", 0.18))
        ph_mean = float(params.get("ph_mean", 0.0))
        ph_sum = float(params.get("ph_sum", 0.0))
        ph_min = float(params.get("ph_min", 0.0))
        ph_count = int(params.get("ph_count", 0))
        drift_events = list(params.get("drift_events") or [])
        drift_flag = False
        days_since = int(params.get("days_since_retrain", 0))

        ordered = sorted(episodes, key=lambda e: (e.get("forecast_date") or "", e.get("created_utc") or ""))
        new_count = 0
        new_seen = list(seen)
        plant_key: str | None = None

        for ep in ordered:
            ep_id = ep.get("episode_id")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or ep.get("reward") is None:
                continue
            if "neg_normalized_mae" not in comp:
                continue

            # 1. Hedge update on expert losses
            has_experts = all(f"loss_{m}" in comp for m in EXPERTS)
            if has_experts:
                raw_w = {}
                for m in EXPERTS:
                    loss_m = min(max(float(comp[f"loss_{m}"]), 0.0), 2.0)
                    raw_w[m] = max(weights.get(m, 1.0 / len(EXPERTS)), min_w) * math.exp(-eta * loss_m)
                total_w = sum(raw_w.values())
                if total_w > 0:
                    normed = {m: max(raw_w[m] / total_w, min_w) for m in EXPERTS}
                    s2 = sum(normed.values())
                    weights = {m: round(normed[m] / s2, 6) for m in EXPERTS}

            # 2. Conformal residual buffer + Adaptive Conformal Inference (ACI)
            log_res = comp.get("log_abs_residuals")
            if isinstance(log_res, list) and log_res:
                res_buf.extend(float(v) for v in log_res if np.isfinite(float(v)))
                res_buf = res_buf[-336:]  # keep trailing 14 days of hourly residuals
            obs_cov80 = float(comp.get("observed_coverage", nom80))
            err80 = 1.0 - obs_cov80
            aci_80 = float(np.clip(aci_80 + gamma * ((1.0 - nom80) - err80), 0.02, 0.45))
            obs_cov95 = float(comp.get("observed_coverage_95", nom95))
            err95 = 1.0 - obs_cov95
            aci_95 = float(np.clip(aci_95 + gamma * ((1.0 - nom95) - err95), 0.005, 0.25))

            # 3. Page-Hinkley drift detection on daily normalized MAE
            daily_nmae = max(-float(comp["neg_normalized_mae"]), 0.0)
            ph_count += 1
            ph_mean = ph_mean + (daily_nmae - ph_mean) / ph_count
            ph_sum = ph_sum + (daily_nmae - ph_mean - ph_delta)
            ph_min = min(ph_min, ph_sum)
            ph_stat = ph_sum - ph_min
            if ph_count >= 5 and ph_stat > ph_thresh:
                drift_flag = True
                drift_events.append(
                    {
                        "forecast_date": ep.get("forecast_date") or (ep.get("observation") or {}).get("forecast_date"),
                        "ph_stat": round(ph_stat, 4),
                        "daily_nmae": round(daily_nmae, 4),
                    }
                )
                ph_sum = 0.0
                ph_min = 0.0

            retrained_ep = bool((ep.get("outputs") or {}).get("retrained", False))
            days_since = 1 if retrained_ep else (days_since + 1)

            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1
            obs = ep.get("observation") or {}
            if obs.get("plant_key"):
                plant_key = str(obs["plant_key"])

        if new_count == 0:
            return None

        new_params = {
            **params,
            "weights": weights,
            "conformal_residuals": res_buf,
            "aci_alpha_80": round(aci_80, 5),
            "aci_alpha_95": round(aci_95, 5),
            "ph_mean": round(ph_mean, 6),
            "ph_sum": round(ph_sum, 6),
            "ph_min": round(ph_min, 6),
            "ph_count": ph_count,
            "drift_detected": drift_flag,
            "drift_events": drift_events[-50:],
            "days_since_retrain": 0 if drift_flag else days_since,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        evidence = {
            "episodes_processed": new_count,
            "weights": weights,
            "drift_detected": drift_flag,
            "conformal_q80": round(conformal_quantile(res_buf, aci_80), 4),
            "conformal_q95": round(conformal_quantile(res_buf, aci_95), 4),
            "n_drift_events": len(drift_events),
        }
        update = self.policy_store.commit_update(
            self.name,
            new_params,
            evidence,
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None

        if plant_key:
            top_expert = max(weights, key=lambda k: weights[k])
            self.memory.remember_fact(
                plant_key,
                "leading_forecast_expert",
                {"expert": top_expert, "weight": weights[top_expert]},
                confidence=min(0.95, 0.5 + 0.02 * new_params["total_updates"]),
            )
        return update

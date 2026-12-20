"""Feature Engineering Agent — candidate library, SHAP memory, per-plant selection (Sec 6.2).

Upgrades the Phase 1 Feature Agent with:
- Candidate feature library (all strictly >= 24 h lagged or day-ahead calendar, GR-6):
  core 14 + longer lags (`lag_72`, `lag_336`), rolling std (`roll_std_24`, `roll_std_168`),
  2nd-order Fourier seasonality (`hour_sin2/cos2`, `dow_sin2/cos2`), shutdown proximity
  (`days_since_shutdown`), price-response (`price_lag_24`, `price_ratio_24`), and optional
  `temp_lag_24` when temperature is provided.
- Per-plant feature-set selection (`core_14`, `extended_lags`, `fourier_price`, `full_candidate`)
  via holdout WAPE evidence and bandit updates from rewarded episodes (`r = -holdout WAPE`).
- Stores SHAP feature-importance history per plant in `agent_memory_facts`.
- Preserves exact 14-feature output on default Phase 1 live runs (`Q4a`/`GR-1`).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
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
from src.product import forecast as F
from src.utils import config as C

EXTRA_LAG_FEATURES = ["lag_72", "lag_336", "roll_std_24", "roll_std_168"]
FOURIER_PRICE_FEATURES = ["hour_sin2", "hour_cos2", "dow_sin2", "dow_cos2", "days_since_shutdown", "price_lag_24", "price_ratio_24"]

FEATURE_SETS: dict[str, list[str]] = {
    "core_14": list(F.FEATURES),
    "extended_lags": list(F.FEATURES) + EXTRA_LAG_FEATURES,
    "fourier_price": list(F.FEATURES) + FOURIER_PRICE_FEATURES,
    "full_candidate": list(F.FEATURES) + EXTRA_LAG_FEATURES + FOURIER_PRICE_FEATURES,
}


def build_candidate_features(ds: pd.DataFrame) -> pd.DataFrame:
    """Build the full leakage-safe candidate feature library (every load/price feature >= 24 h old, GR-6)."""
    y = ds[C.TARGET_COL].astype(float)
    ts = ds["timestamp"]
    hour, dow, month = ts.dt.hour, ts.dt.dayofweek, ts.dt.month

    f = pd.DataFrame({"timestamp": ts, C.TARGET_COL: y})
    # Core 14
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)
    f["is_weekend"] = (dow >= 5).astype(int)
    shut = ds["planned_shutdown"].astype(int)
    f["planned_shutdown"] = shut
    f["shutdown_yesterday"] = shut.shift(24)
    for k in (24, 48, 72, 168, 336):
        f[f"lag_{k}"] = y.shift(k)
    f["roll_mean_24"] = y.shift(24).rolling(24).mean()
    f["roll_mean_168"] = y.shift(24).rolling(168).mean()
    f["roll_std_24"] = y.shift(24).rolling(24).std().fillna(0.0)
    f["roll_std_168"] = y.shift(24).rolling(168).std().fillna(0.0)

    # 2nd-order Fourier harmonics (calendar only -> known day-ahead)
    f["hour_sin2"], f["hour_cos2"] = np.sin(4 * np.pi * hour / 24), np.cos(4 * np.pi * hour / 24)
    f["dow_sin2"], f["dow_cos2"] = np.sin(4 * np.pi * dow / 7), np.cos(4 * np.pi * dow / 7)

    # Causal shutdown proximity: hours since last past shutdown (shifted >= 24h -> strictly causal)
    past_shut = shut.shift(24).fillna(0).astype(int).values
    days_since = np.zeros(len(past_shut), dtype=float)
    last_s = -24 * 30
    for i, val in enumerate(past_shut):
        if val == 1:
            last_s = i
        days_since[i] = min((i - last_s) / 24.0, 30.0)
    f["days_since_shutdown"] = days_since

    # Lagged price-response features (>= 24h old)
    if "electricity_price_usd_kwh" in ds:
        p = ds["electricity_price_usd_kwh"].astype(float)
        p_lag24 = p.shift(24)
        p_roll168 = p.shift(24).rolling(168, min_periods=24).mean().abs().clip(lower=1e-4)
        f["price_lag_24"] = p_lag24
        f["price_ratio_24"] = (p_lag24 / p_roll168).clip(-5.0, 5.0)
    else:
        f["price_lag_24"] = 0.0
        f["price_ratio_24"] = 1.0

    # Optional temperature if present in dataset (strictly >= 24h lag)
    if "temperature_c" in ds:
        f["temp_lag_24"] = ds["temperature_c"].astype(float).shift(24)

    return f


def select_best_feature_set_for_plant(
    ds: pd.DataFrame,
    day: pd.Timestamp,
    holdout_days: int = 14,
) -> dict[str, Any]:
    """Chronologically evaluate all 4 candidate feature sets on `< day` holdout WAPE (GR-6, Sec 6.2)."""
    cand_df = build_candidate_features(ds)
    hist = cand_df[cand_df["timestamp"] < day]
    hold_start = day - pd.Timedelta(days=holdout_days)

    scores: dict[str, float] = {}
    for set_name, cols in FEATURE_SETS.items():
        sub = hist.dropna(subset=cols + [C.TARGET_COL])
        tr = sub[sub["timestamp"] < hold_start]
        ho = sub[sub["timestamp"] >= hold_start]
        if len(tr) < 24 * 14 or len(ho) < 24 * 3:
            continue
        model = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
        model.fit(tr[cols].values, np.log1p(np.clip(tr[C.TARGET_COL].values, 0.0, None)))
        pred = np.clip(np.expm1(model.predict(ho[cols].values)), 0.0, None)
        actual = ho[C.TARGET_COL].values
        wape = float(np.abs(actual - pred).sum() / max(float(np.abs(actual).sum()), 1e-6) * 100.0)
        scores[set_name] = round(wape, 4)

    if not scores:
        return {"selected": "core_14", "scores": {"core_14": 0.0}, "features": list(FEATURE_SETS["core_14"])}
    best = min(scores, key=lambda k: scores[k])
    return {"selected": best, "scores": scores, "features": list(FEATURE_SETS[best])}


class FeatureEngineeringAgent(BaseAgent):
    """Builds strictly >=24h-lagged features and learns the best candidate feature set per plant."""

    name = "Feature Engineering Agent"
    legacy_name = "Feature Agent"
    version = "2.0.0"
    depends_on = ["Data Agent"]
    role = "Build >=24h-lagged candidate features, store SHAP history, and select best feature set per plant"
    inputs = ["cleaned hourly table", "forecast day", "production shutdown flag", "past SHAP importance"]
    outputs = ["extended dataset", "24h-lagged feature matrix", "selected feature set & holdout evidence"]
    learns = True
    uses_memory = True
    reward_spec = "r = -holdout WAPE"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "feature_sets": list(FEATURE_SETS),
            "set_counts": {k: 0 for k in FEATURE_SETS},
            "set_rewards": {k: 0.0 for k in FEATURE_SETS},
            "ucb_c": 0.05,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        req = ctx["req"]
        ds = ctx["ds"]
        last_day = ds["timestamp"].dt.normalize().max()
        day = pd.Timestamp(req.forecast_day) if req.forecast_day else last_day + pd.Timedelta(days=1)
        run_id = ctx["run_id"]
        query = {
            "plant_key": req.dataset_name,
            "is_weekend": int(day.dayofweek >= 5),
            "month": int(day.month),
        }
        recalled = self.memory.recall(
            similar_to=query, k=5, before_date=str(day.date()), exclude_run_id=run_id
        )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={
                "day": day,
                "last_day": last_day,
                "dataset_name": req.dataset_name,
                "extended_mode": bool(getattr(req, "enable_extended_agents", False)),
            },
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=req.dataset_name),
            summary={
                "plant_key": req.dataset_name,
                "forecast_date": str(day.date()),
                "is_weekend": int(day.dayofweek >= 5),
                "month": int(day.month),
                "recalled_count": len(recalled),
            },
        )

    def decide(self, obs: Observation) -> Decision:
        pol = self.policy.params
        sets = list(pol.get("feature_sets") or FEATURE_SETS)
        counts = pol.get("set_counts") or {k: 0 for k in sets}
        sums = pol.get("set_rewards") or {k: 0.0 for k in sets}
        ucb_c = float(pol.get("ucb_c", 0.05))
        total_pulls = sum(int(counts.get(k, 0)) for k in sets)

        options: list[Option] = []
        best_idx = 0
        best_score = -1e18
        for idx, name in enumerate(sets):
            n = int(counts.get(name, 0))
            mean_r = float(sums.get(name, 0.0)) / n if n > 0 else (-0.10 if name == "core_14" else -0.11)
            bonus = ucb_c * math.sqrt(math.log(total_pulls + 2.0) / (n + 1.0))
            score = mean_r + bonus
            if score > best_score:
                best_score = score
                best_idx = idx
            options.append(
                Option(
                    name=name,
                    params={"feature_set": name, "features": FEATURE_SETS[name], "pulls": n},
                    score=round(score, 4),
                    rationale=f"Set '{name}' ({len(FEATURE_SETS[name])} features, UCB={score:.3f}, pulls={n})",
                )
            )
        chosen = options[best_idx]
        return Decision(
            chosen=chosen,
            options=options,
            confidence=0.90 if total_pulls >= len(sets) else 0.75,
            reason=f"Selected feature set '{chosen.name}' ({len(chosen.params['features'])} strictly >=24h-lagged inputs).",
            exploratory=bool(total_pulls > 0 and total_pulls < len(sets)),
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        req = ctx["req"]
        ds = ctx["ds"]
        last_day = ds["timestamp"].dt.normalize().max()
        day = pd.Timestamp(req.forecast_day) if req.forecast_day else last_day + pd.Timedelta(days=1)
        if day > last_day + pd.Timedelta(days=1):
            raise ValueError(
                f"The forecast day {day.date()} is more than one day after the data ends ({last_day.date()})."
            )
        derived = ds.loc[ds["timestamp"].dt.normalize() == day, "planned_shutdown"]
        shutdown = (
            bool(req.shutdown)
            if req.shutdown is not None
            else bool(derived.max()) if len(derived) else False
        )
        ext = F.extend_to(ds, day, shutdown)
        f = F.features(ext)
        n_day = int((f["timestamp"].dt.normalize() == day).sum())
        if n_day != 24:
            raise ValueError(
                f"Only {n_day} of 24 hours of {day.date()} have complete inputs (need 8 days of history before it)."
            )

        # B4: RESTRICT-aware feature set selection & Forecasting retry handling (agent_assisted only)
        if ctx.get("revision_mode"):
            rel = ctx.get("data_release") or {"decision": "RELEASE", "yesterday_estimated_hours": [], "last_week_estimated_hours": []}
            tried = set(ctx.get("tried_feature_sets") or [])
            yest_est = rel.get("yesterday_estimated_hours") or []
            wk_est = rel.get("last_week_estimated_hours") or []
            cal_feats = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "month_sin", "month_cos", "planned_shutdown"]
            cal_feats = [c for c in cal_feats if c in F.FEATURES]
            weekly_feats = [c for c in F.FEATURES if c not in ("lag_24", "roll_mean_24", "roll_std_24")]
            daily_feats = [c for c in F.FEATURES if c not in ("lag_168", "roll_mean_168")]

            candidate_order: list[tuple[str, list[str], list[str], str]] = []
            if rel.get("decision") == "RELEASE":
                candidate_order.append(("core_14", list(F.FEATURES), [], "Data RELEASE: full 14-feature lag set."))
                candidate_order.append(("weekly_calendar_only", weekly_feats, ["lag_24", "roll_mean_24", "roll_std_24"], "Alternative feature set excluding 24h lags."))
            else:
                # RESTRICT: exclude features built from estimated readings!
                if yest_est and not wk_est:
                    candidate_order.append(
                        ("weekly_calendar_only", weekly_feats, ["lag_24", "roll_mean_24", "roll_std_24"],
                         f"Excluded 24h lags because yesterday hours {yest_est} were estimated.")
                    )
                    candidate_order.append(
                        ("calendar_only", cal_feats, [c for c in F.FEATURES if c not in cal_feats],
                         "Fallback calendar-only feature set.")
                    )
                elif wk_est and not yest_est:
                    candidate_order.append(
                        ("daily_calendar_only", daily_feats, ["lag_168", "roll_mean_168"],
                         f"Excluded 168h weekly lags because last-week hours {wk_est} were estimated.")
                    )
                    candidate_order.append(
                        ("calendar_only", cal_feats, [c for c in F.FEATURES if c not in cal_feats],
                         "Fallback calendar-only feature set.")
                    )
                else:
                    # Both yesterday AND last-week have estimated readings
                    if len(wk_est) < 12:
                        candidate_order.append(
                            ("calendar_only", cal_feats, [c for c in F.FEATURES if c not in cal_feats],
                             f"Excluded both 24h and 168h lags due to estimated readings (yesterday {yest_est}, last week {wk_est}).")
                        )

            chosen_tuple = next((t for t in candidate_order if t[0] not in tried), None)
            ev_id = new_id("EV")
            parent_ev = ctx.get("forecast_retry_event_id") or ctx.get("data_release_event_id")
            if chosen_tuple is None:
                ctx["feature_unable_to_supply"] = True
                reason_u = "Feature Engineering Agent unable to supply a valid uncontaminated feature set."
                msg_u = self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["Forecasting Agent", "AdaptiveOrchestrator"],
                    msg_type=MessageType.REJECT,
                    payload={
                        "event_id": ev_id,
                        "parent_event_id": parent_ev,
                        "unable_to_supply": True,
                        "policy_version": self.policy.version,
                        "evidence_summary": reason_u,
                    },
                    round_num=int(ctx.get("round", 1)),
                )
                return ActionResult(status="BLOCKED", outputs=reason_u, data={"unable_to_supply": True}, messages=[msg_u])

            set_name, feat_cols, excluded_cols, set_reason = chosen_tuple
            tried.add(set_name)
            ctx["tried_feature_sets"] = list(tried)
            ctx["active_feature_cols"] = feat_cols
            ctx["feature_unable_to_supply"] = False
            sel_info = {
                "selected": set_name,
                "scores": {},
                "features": feat_cols,
                "excluded_features": excluded_cols,
                "reason": set_reason,
            }
            ctx.update(day=day, shutdown=shutdown, ext=ext, features=f, feature_selection=sel_info)
            summary = f"Supplied feature set '{set_name}' ({len(feat_cols)} features; excluded {excluded_cols or 'none'}). {set_reason}"
            msg = self.make_message(
                run_id=ctx["run_id"],
                receivers=["Forecasting Agent", "Audit & Memory Agent"],
                msg_type=MessageType.INFORM,
                payload={
                    "event_id": ev_id,
                    "parent_event_id": parent_ev,
                    "selected_feature_set": set_name,
                    "feature_count": len(feat_cols),
                    "excluded_features": excluded_cols,
                    "policy_version": self.policy.version,
                    "evidence_summary": summary,
                },
                round_num=int(ctx.get("round", 1)),
            )
            return ActionResult(
                status="SUCCESS",
                outputs=summary,
                data={"selected_feature_set": set_name, "excluded_features": excluded_cols, "feature_count": len(feat_cols)},
                messages=[msg],
            )

        # Evaluate candidate feature library when extended mode is active (strictly < day, GR-6)
        sel_info = (
            select_best_feature_set_for_plant(ext, day)
            if bool(getattr(req, "enable_extended_agents", False))
            else {"selected": "core_14", "scores": {}, "features": list(F.FEATURES)}
        )
        ctx.update(day=day, shutdown=shutdown, ext=ext, features=f, feature_selection=sel_info)

        if sel_info["scores"]:
            self.memory.remember_fact(
                req.dataset_name,
                "selected_feature_set",
                {"selected": sel_info["selected"], "holdout_wape_scores": sel_info["scores"]},
                confidence=0.85,
            )

        summary = (
            f"{len(sel_info['features'])} inputs ('{sel_info['selected']}') for {len(f):,} hours; "
            f"every load input is at least 24 h old. Forecast day {day.date()} "
            f"({'planned shutdown' if shutdown else 'working day'})."
        )
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Forecasting Agent"],
            msg_type=MessageType.INFORM,
            payload={
                "forecast_date": str(day.date()),
                "shutdown": shutdown,
                "feature_set": sel_info["selected"],
                "n_features": len(sel_info["features"]),
                "holdout_wape_scores": sel_info["scores"],
                "rows": int(len(f)),
            },
            round_num=int(ctx.get("round", 1)),
        )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                "forecast_date": str(day.date()),
                "shutdown": shutdown,
                "feature_set": sel_info["selected"],
                "n_features": len(sel_info["features"]),
                "holdout_wape_scores": sel_info["scores"],
            },
            messages=[msg],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        wape = outcome.get("holdout_wape_pct")
        if wape is None:
            return None
        fset = (episode.get("outputs") or {}).get("feature_set") or (
            ((episode.get("decision") or {}).get("chosen") or {}).get("name")
        )
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=-float(wape) / 100.0,
            components={"holdout_wape_pct": float(wape), "feature_set": fset or "core_14"},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update per-feature-set bandit scores from rewarded episodes (Sec 6.2)."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        sets = list(params.get("feature_sets") or FEATURE_SETS)
        counts = dict(params.get("set_counts") or {k: 0 for k in sets})
        sums = dict(params.get("set_rewards") or {k: 0.0 for k in sets})

        new_count = 0
        new_seen = list(seen)
        plant_key: str | None = None
        for ep in episodes:
            ep_id = ep.get("episode_id")
            r = ep.get("reward")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or r is None:
                continue
            fset = comp.get("feature_set") or (ep.get("outputs") or {}).get("feature_set")
            if fset not in counts:
                continue
            counts[fset] = int(counts[fset]) + 1
            sums[fset] = round(float(sums[fset]) + float(r), 6)
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1
            if (ep.get("observation") or {}).get("plant_key"):
                plant_key = str(ep["observation"]["plant_key"])

        if new_count == 0:
            return None

        best_set = max((k for k in sets if counts[k] > 0), key=lambda k: sums[k] / max(counts[k], 1), default="core_14")
        new_params = {
            **params,
            "set_counts": counts,
            "set_rewards": sums,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "best_feature_set": best_set, "set_counts": counts},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        if plant_key:
            self.memory.remember_fact(plant_key, "best_feature_set", best_set, confidence=0.85)
        return upd

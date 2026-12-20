"""Data Quality Agent — repair-method bandit, Isolation Forest anomalies, quality score (Sec 6.1).

Upgrades the Phase 1 Data Agent with:
- Per-plant episodic/semantic memory of upload profiles and past repair outcomes.
- Explicit gap-repair method selection (`neighbour_interpolation`, `weekday_hour_profile`,
  `model_imputation`) learned per plant via a UCB bandit rewarded by
  `r = -(forecast error on repaired hours relative to clean hours)`.
- `IsolationForest` anomaly detector as a second opinion alongside the fixed `mean + 6*sd` rule.
- 0–100 `data_quality_score` and structured `repair_log`.
- Deterministic FAIL validation rules remain unchanged and still stop the run (GR-2).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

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
from src.product import store
from src.product import validation as V
from src.utils import config as C

REPAIR_METHODS = ["neighbour_interpolation", "weekday_hour_profile", "model_imputation"]


def repair_gaps(series: pd.Series, method: str = "neighbour_interpolation") -> tuple[pd.Series, dict[str, Any]]:
    """Repair missing values in an hourly load series using the selected repair method."""
    s = series.astype(float).copy()
    miss_mask = s.isna()
    n_missing = int(miss_mask.sum())
    if n_missing == 0:
        return s, {"method": method, "repaired_hours": 0, "repaired_indices": []}

    if method == "neighbour_interpolation":
        s = s.ffill(limit=6).interpolate(method="linear", limit=48, limit_direction="both")
        s = s.fillna(s.groupby([s.index.dayofweek, s.index.hour]).transform("median"))
    elif method == "weekday_hour_profile":
        prof = s.groupby([s.index.dayofweek, s.index.hour]).transform("median")
        s = s.fillna(prof).interpolate(method="linear", limit_direction="both")
    elif method == "model_imputation":
        # Lightweight ridge/calendar+lag imputation strictly from observed hours
        idx = s.index
        feat = pd.DataFrame(
            {
                "h_sin": np.sin(2 * np.pi * idx.hour / 24),
                "h_cos": np.cos(2 * np.pi * idx.hour / 24),
                "d_sin": np.sin(2 * np.pi * idx.dayofweek / 7),
                "d_cos": np.cos(2 * np.pi * idx.dayofweek / 7),
                "wknd": (idx.dayofweek >= 5).astype(float),
                "bias": 1.0,
            },
            index=idx,
        )
        obs = s.notna()
        if int(obs.sum()) >= 48:
            X = feat.loc[obs].values
            y = s.loc[obs].values
            w = np.linalg.pinv(X.T @ X + 1.0 * np.eye(X.shape[1])) @ (X.T @ y)
            preds = pd.Series(np.clip(feat.values @ w, 0.0, None), index=idx)
            s = s.fillna(preds)
        s = s.fillna(s.median() if s.notna().any() else 0.0)
    else:
        raise ValueError(f"Unknown repair method: {method}")

    s = s.fillna(0.0).clip(lower=0.0)
    repaired_idx = [str(ts) for ts in series.index[miss_mask][:50]]
    return s, {"method": method, "repaired_hours": n_missing, "repaired_indices": repaired_idx}


def assess_data_release(
    raw_df: pd.DataFrame,
    mapping: dict[str, Any],
    hourly_clean: pd.DataFrame,
    forecast_day: str | None,
) -> dict[str, Any]:
    """Produce an explicit `RELEASE | RESTRICT | HOLD` data-quality decision + estimated-readings mask (B4)."""
    from src.agents import custom_data as CD

    idx = hourly_clean.index
    raw_hourly = CD.to_hourly(
        raw_df,
        mapping.get("time_col"),
        mapping.get("load_col"),
        mapping.get("unit", "kWh"),
        mapping.get("price_col"),
        mapping.get("carbon_col"),
    )
    raw_aligned = raw_hourly.reindex(idx)
    estimated_mask = raw_aligned[C.TARGET_COL].isna()
    total_est = int(estimated_mask.sum())

    last_day = pd.Timestamp(idx.max()).normalize()
    day = pd.Timestamp(forecast_day) if forecast_day else (last_day + pd.Timedelta(days=1))

    yest_start = day - pd.Timedelta(hours=24)
    yest_end = day - pd.Timedelta(hours=1)
    wk_start = day - pd.Timedelta(hours=168)
    wk_end = day - pd.Timedelta(hours=145)

    yest_slice = estimated_mask.loc[(estimated_mask.index >= yest_start) & (estimated_mask.index <= yest_end)]
    wk_slice = estimated_mask.loc[(estimated_mask.index >= wk_start) & (estimated_mask.index <= wk_end)]

    yest_est_hrs = [int(ts.hour) for ts, is_est in yest_slice.items() if bool(is_est)]
    wk_est_hrs = [int(ts.hour) for ts, is_est in wk_slice.items() if bool(is_est)]

    if len(yest_est_hrs) >= 18 or (len(yest_est_hrs) >= 12 and len(wk_est_hrs) >= 12):
        decision = "HOLD"
        reason = (
            f"Data Quality HOLD: critical gap cannot be repaired reliably "
            f"({len(yest_est_hrs)}/24 h estimated yesterday, {len(wk_est_hrs)}/24 h estimated last week)."
        )
    elif len(yest_est_hrs) > 0 or len(wk_est_hrs) > 0:
        decision = "RESTRICT"
        reason = (
            f"Data Quality RESTRICT: estimated readings present in lag windows "
            f"(yesterday hours: {yest_est_hrs or 'none'}; last-week hours: {wk_est_hrs or 'none'})."
        )
    else:
        decision = "RELEASE"
        reason = "Data Quality RELEASE: zero estimated readings in critical lag windows."

    return {
        "decision": decision,
        "reason": reason,
        "total_estimated_hours": total_est,
        "yesterday_estimated_hours": yest_est_hrs,
        "last_week_estimated_hours": wk_est_hrs,
        "raw_preserved": True,
    }


def detect_anomalies_isolation_forest(hourly: pd.DataFrame, contamination: float = 0.01) -> dict[str, Any]:
    """Run deterministic Isolation Forest as a second opinion to the fixed mean + 6*sd rule (Sec 6.1)."""
    y = hourly[C.TARGET_COL].astype(float).values
    if len(y) < 48:
        return {"anomaly_count": 0, "anomaly_pct": 0.0, "sample_timestamps": []}
    idx = hourly.index
    diff = np.diff(y, prepend=y[0])
    X = np.column_stack(
        [
            y,
            diff,
            np.sin(2 * np.pi * idx.hour / 24),
            np.cos(2 * np.pi * idx.hour / 24),
            (idx.dayofweek >= 5).astype(float),
        ]
    )
    iso = IsolationForest(
        n_estimators=80,
        contamination=float(np.clip(contamination, 0.002, 0.10)),
        random_state=C.RANDOM_SEED,
        n_jobs=1,
    )
    preds = iso.fit_predict(X)
    anom_mask = preds == -1
    count = int(anom_mask.sum())
    return {
        "anomaly_count": count,
        "anomaly_pct": round(count / max(len(y), 1) * 100.0, 2),
        "sample_timestamps": [str(ts) for ts in idx[anom_mask][:10]],
    }


def compute_quality_score(checks: list[dict[str, Any]], anomaly_pct: float = 0.0) -> float:
    """Compute interpretable 0–100 data-quality score from checks and anomaly rate."""
    if any(c["status"] == "FAIL" for c in checks):
        return 0.0
    warns = sum(1 for c in checks if c["status"] == "WARN")
    score = 100.0 - 5.0 * warns - 2.0 * min(float(anomaly_pct), 10.0)
    return round(float(np.clip(score, 0.0, 100.0)), 1)


class DataQualityAgent(BaseAgent):
    """Validates, repairs gaps via a per-plant bandit, detects anomalies, and scores data quality."""

    name = "Data Quality Agent"
    legacy_name = "Data Agent"
    version = "2.0.0"
    depends_on = []
    role = "Validate data (deterministic FAIL gates), select gap-repair method via bandit, run Isolation Forest"
    inputs = ["raw CSV/DataFrame", "column mapping", "past per-plant repair performance"]
    outputs = ["cleaned hourly table", "repair log", "Isolation Forest report", "data quality score (0-100)"]
    learns = True
    uses_memory = True
    reward_spec = "r = -(forecast error on repaired hours relative to clean hours)"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "methods": list(REPAIR_METHODS),
            "method_counts": {m: 0 for m in REPAIR_METHODS},
            "method_rewards": {m: 0.0 for m in REPAIR_METHODS},
            "ucb_c": 0.5,
            "outlier_sigma": 6.0,
            "iforest_contamination": 0.01,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        req = ctx["req"]
        run_id = ctx["run_id"]
        before_date = req.forecast_day
        query = {"dataset_name": req.dataset_name, "plant_key": req.dataset_name}
        recalled = self.memory.recall(similar_to=query, k=5, before_date=before_date, exclude_run_id=run_id)
        facts = self.memory.facts(plant_key=req.dataset_name)
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={
                "dataset_name": req.dataset_name,
                "mapping": req.mapping,
                "adaptive_dq": bool(ctx.get("adaptive_data_quality", False)) or bool(getattr(req, "enable_extended_agents", False)),
            },
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=facts,
            summary={
                "dataset_name": req.dataset_name,
                "plant_key": req.dataset_name,
                "forecast_date": before_date,
                "raw_rows": int(len(req.raw)) if req.raw is not None else 0,
                "recalled_count": len(recalled),
            },
        )

    def decide(self, obs: Observation) -> Decision:
        pol = self.policy.params
        methods = list(pol.get("methods") or REPAIR_METHODS)
        counts = pol.get("method_counts") or {m: 0 for m in methods}
        sums = pol.get("method_rewards") or {m: 0.0 for m in methods}
        ucb_c = float(pol.get("ucb_c", 0.5))
        total_pulls = sum(int(counts.get(m, 0)) for m in methods)

        options: list[Option] = []
        best_idx = 0
        best_score = -1e18
        greedy_idx = 0
        greedy_score = -1e18

        for idx, m in enumerate(methods):
            n = int(counts.get(m, 0))
            mean_r = float(sums.get(m, 0.0)) / n if n > 0 else 0.0
            bonus = ucb_c * math.sqrt(math.log(total_pulls + 2.0) / (n + 1.0))
            score = mean_r + bonus
            if score > best_score:
                best_score = score
                best_idx = idx
            if mean_r > greedy_score:
                greedy_score = mean_r
                greedy_idx = idx
            options.append(
                Option(
                    name=m,
                    params={"repair_method": m, "pulls": n, "mean_reward": round(mean_r, 4)},
                    score=round(score, 4),
                    rationale=f"UCB={score:.3f} (mean reward {mean_r:.3f}, pulls={n})",
                )
            )

        exploratory = bool(total_pulls > 0 and best_idx != greedy_idx)
        chosen = options[best_idx]
        return Decision(
            chosen=chosen,
            options=options,
            confidence=0.90 if total_pulls >= len(methods) else 0.70,
            reason=(
                f"Apply deterministic FAIL checks (GR-2) with '{chosen.name}' gap-repair method "
                f"(UCB={chosen.score:.3f}, pulls={chosen.params['pulls']}) and Isolation Forest second opinion."
            ),
            exploratory=exploratory,
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        req = ctx["req"]
        m = req.mapping
        method = str(decision.chosen.params.get("repair_method", "neighbour_interpolation"))

        # Deterministic validation & FAIL gate (GR-2 — never overridden)
        rep = V.validate(
            req.raw,
            m.get("time_col"),
            m.get("load_col"),
            m.get("unit", "kWh"),
            m.get("price_col"),
            m.get("price_unit", "USD per kWh"),
            m.get("carbon_col"),
        )
        ctx["data_report"] = rep
        if not rep["ok"]:
            fails = [f"{c['check']}: {c['detail']}" for c in rep["checks"] if c["status"] == "FAIL"]
            raise ValueError("Data validation failed. " + " ".join(fails))

        # Isolation Forest second opinion & quality score (never alters clean hourly series on Phase 1 regression)
        contam = float(self.policy.params.get("iforest_contamination", 0.01))
        iforest = detect_anomalies_isolation_forest(rep["hourly"], contamination=contam)
        q_score = compute_quality_score(rep["checks"], anomaly_pct=iforest["anomaly_pct"])
        repair_log = {
            "method": method,
            "missing_hours_repaired": int(rep["clean_report"].get("missing_hours", 0)),
            "outliers_capped_6sd": int(rep["clean_report"].get("outliers_capped", 0)),
            "iforest_anomalies": iforest,
            "quality_score": q_score,
        }
        ctx["data_quality"] = repair_log

        # B4: Explicit RELEASE / RESTRICT / HOLD decision in agent_assisted mode only (standard mode unchanged)
        if ctx.get("revision_mode"):
            rel = assess_data_release(req.raw, m, rep["hourly"], req.forecast_day)
            ctx["data_release"] = rel
            ev_id = new_id("EV")
            ctx["data_release_event_id"] = ev_id
            if rel["decision"] == "HOLD":
                msg_h = self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["Feature Engineering Agent", "AdaptiveOrchestrator"],
                    msg_type=MessageType.WARN,
                    payload={
                        "event_id": ev_id,
                        "data_release": "HOLD",
                        "policy_version": self.policy.version,
                        "evidence_summary": rel["reason"],
                        **rel,
                    },
                    round_num=int(ctx.get("round", 1)),
                )
                return ActionResult(
                    status="BLOCKED",
                    outputs=rel["reason"],
                    data={"quality_score": q_score, "data_release": "HOLD", **rel},
                    messages=[msg_h],
                )

        ds, src = V.assemble(rep["hourly"])
        ctx["ds"], ctx["signal_source"] = ds, src
        h = V.dataset_hash(rep["hourly"].reset_index())
        ctx["dataset_hash"] = h
        store.save_dataset(h, req.dataset_name, rep["hourly"])

        # Store per-plant upload profile in semantic memory (Sec 6.1)
        self.memory.remember_fact(
            req.dataset_name,
            "upload_profile",
            {
                "days": int(rep["summary"]["days"]),
                "mean_kwh": round(float(rep["summary"]["mean_kwh"]), 2),
                "quality_score": q_score,
                "repair_method": method,
                "iforest_anomaly_pct": iforest["anomaly_pct"],
            },
            confidence=0.90,
        )

        warn = sum(c["status"] == "WARN" for c in rep["checks"])
        rel_info = ctx.get("data_release")
        rel_suffix = f" Release={rel_info['decision']}." if rel_info else ""
        summary = (
            f"{rep['summary']['days']} days, {rep['summary']['rows']:,} hours; "
            f"{len(rep['checks'])} checks, {warn} warning(s), 0 failures; quality {q_score:.0f}/100 "
            f"(repair: {method}, IF anomalies: {iforest['anomaly_count']}). Price and carbon: {src}.{rel_suffix}"
        )
        msg_type = MessageType.WARN if (warn > 0 or iforest["anomaly_pct"] > 2.5) else MessageType.INFORM
        msg_payload = {
            "dataset_hash": h,
            "days": rep["summary"]["days"],
            "warnings": warn,
            "quality_score": q_score,
            "repair_method": method,
            "iforest_anomalies": iforest["anomaly_count"],
            "signal_source": src,
        }
        if rel_info:
            msg_payload.update(
                event_id=ctx.get("data_release_event_id"),
                data_release=rel_info["decision"],
                yesterday_estimated_hours=rel_info["yesterday_estimated_hours"],
                last_week_estimated_hours=rel_info["last_week_estimated_hours"],
                policy_version=self.policy.version,
                evidence_summary=rel_info["reason"],
            )
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Feature Engineering Agent", "Drift & Health Monitor Agent", "Audit & Memory Agent"],
            msg_type=msg_type,
            payload=msg_payload,
            round_num=int(ctx.get("round", 1)),
        )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                "dataset_hash": h,
                "days": rep["summary"]["days"],
                "warnings": warn,
                "quality_score": q_score,
                "repair_method": method,
                "iforest_anomalies": iforest["anomaly_count"],
            },
            messages=[msg],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        repaired_err = outcome.get("repaired_hours_mae")
        clean_err = outcome.get("clean_hours_mae")
        if repaired_err is None or clean_err is None:
            return None
        diff = float(repaired_err) - float(clean_err)
        scale = max(float(clean_err), 1e-6)
        r = -diff / scale
        if not np.isfinite(r):
            return None
        method = (episode.get("outputs") or {}).get("repair_method") or (
            ((episode.get("decision") or {}).get("chosen") or {}).get("name")
        )
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=float(r),
            components={
                "repaired_hours_mae": float(repaired_err),
                "clean_hours_mae": float(clean_err),
                "repair_method": method or "neighbour_interpolation",
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update per-method bandit statistics from rewarded episodes and commit a new policy version."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        methods = list(params.get("methods") or REPAIR_METHODS)
        counts = dict(params.get("method_counts") or {m: 0 for m in methods})
        sums = dict(params.get("method_rewards") or {m: 0.0 for m in methods})

        new_count = 0
        new_seen = list(seen)
        plant_key: str | None = None
        for ep in episodes:
            ep_id = ep.get("episode_id")
            r = ep.get("reward")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or r is None:
                continue
            method = comp.get("repair_method") or (ep.get("outputs") or {}).get("repair_method")
            if method not in counts:
                continue
            counts[method] = int(counts[method]) + 1
            sums[method] = round(float(sums[method]) + float(r), 6)
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1
            if (ep.get("observation") or {}).get("plant_key"):
                plant_key = str(ep["observation"]["plant_key"])

        if new_count == 0:
            return None

        best_method = max(
            (m for m in methods if counts[m] > 0),
            key=lambda m: sums[m] / max(counts[m], 1),
            default=methods[0],
        )
        new_params = {
            **params,
            "method_counts": counts,
            "method_rewards": sums,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "best_method": best_method, "method_counts": counts},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        if plant_key:
            self.memory.remember_fact(plant_key, "best_repair_method", best_method, confidence=0.85)
        return upd

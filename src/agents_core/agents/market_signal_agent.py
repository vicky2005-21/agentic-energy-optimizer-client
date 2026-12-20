"""Market Signal Agent — day-ahead electricity price & grid carbon intensity forecasting (Sec 7.1).

Because grid carbon intensity is not published day-ahead and site tariffs may be missing,
this agent decides whether to use published signals or its own leakage-free gradient-boosting
forecasts trained on calendar, lagged signal, and German generation-mix features
(`data/processed/market_signals_germany.csv` derived from `data/raw/germany_2018|2019`).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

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
from src.utils import config as C

MARKET_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "price_lag_24",
    "price_lag_48",
    "price_lag_168",
    "price_roll_24",
    "carbon_lag_24",
    "carbon_lag_48",
    "carbon_lag_168",
    "carbon_roll_24",
    "ren_lag_24",
    "ren_lag_168",
]


def load_market_history() -> pd.DataFrame:
    """Load cached hourly German electricity price, carbon intensity, and renewable share."""
    df = pd.read_csv(C.MARKET_SIGNALS_FILE, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df


def build_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly >=24h-lagged day-ahead features for price and carbon forecasting (GR-6)."""
    ts = df["timestamp"]
    hour, dow, month = ts.dt.hour, ts.dt.dayofweek, ts.dt.month
    f = pd.DataFrame(
        {
            "timestamp": ts,
            "electricity_price_usd_kwh": df["electricity_price_usd_kwh"].astype(float),
            "carbon_intensity_gco2_kwh": df["carbon_intensity_gco2_kwh"].astype(float),
        }
    )
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    f["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    f["is_weekend"] = (dow >= 5).astype(int)

    p = df["electricity_price_usd_kwh"].astype(float)
    c = df["carbon_intensity_gco2_kwh"].astype(float)
    r = df["renewable_share_pct"].astype(float) if "renewable_share_pct" in df else pd.Series(35.0, index=df.index)

    for k in (24, 48, 168):
        f[f"price_lag_{k}"] = p.shift(k)
        f[f"carbon_lag_{k}"] = c.shift(k)
    f["price_roll_24"] = p.shift(24).rolling(24).mean()
    f["carbon_roll_24"] = c.shift(24).rolling(24).mean()
    f["ren_lag_24"] = r.shift(24)
    f["ren_lag_168"] = r.shift(168)
    return f.dropna(subset=MARKET_FEATURES).reset_index(drop=True)


def forecast_market_day(
    day: pd.Timestamp,
    history_df: pd.DataFrame | None = None,
    price_blend: float = 0.75,
    carbon_blend: float = 0.75,
) -> dict[str, Any]:
    """Forecast 24h price and carbon intensity for `day` strictly from timestamps < `day` (GR-6)."""
    df = history_df.copy() if history_df is not None else load_market_history()
    day = pd.Timestamp(day).normalize()
    feat = build_market_features(df)

    train = feat[feat["timestamp"] < day]
    target = feat[feat["timestamp"].dt.normalize() == day]

    if len(target) != 24 or len(train) < 24 * 21:
        # Fallback to historical calendar profile strictly from < day (or full cached profile if date outside 2018-2019)
        past = df[df["timestamp"] < day]
        if len(past) < 24 * 14:
            past = df
        is_wknd = int(day.dayofweek >= 5)
        prof = past[(past["timestamp"].dt.month == day.month) & ((past["timestamp"].dt.dayofweek >= 5).astype(int) == is_wknd)]
        if len(prof) < 24:
            prof = past
        by_h = prof.groupby(prof["timestamp"].dt.hour)[["electricity_price_usd_kwh", "carbon_intensity_gco2_kwh"]].mean()
        p_hat = np.array([float(by_h.loc[h, "electricity_price_usd_kwh"]) for h in range(24)], dtype=float)
        c_hat = np.clip(np.array([float(by_h.loc[h, "carbon_intensity_gco2_kwh"]) for h in range(24)], dtype=float), 5.0, None)
        return {"price": p_hat, "carbon": c_hat, "method": "calendar_profile_fallback", "train_hours": int(len(past))}

    X_tr = train[MARKET_FEATURES].values
    X_te = target[MARKET_FEATURES].values
    common = dict(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=C.RANDOM_SEED,
        n_jobs=2,
        tree_method="hist",
    )
    m_p = xgb.XGBRegressor(**common).fit(X_tr, train["electricity_price_usd_kwh"].values)
    m_c = xgb.XGBRegressor(**common).fit(X_tr, train["carbon_intensity_gco2_kwh"].values)

    p_gb = np.asarray(m_p.predict(X_te), dtype=float)
    c_gb = np.clip(np.asarray(m_c.predict(X_te), dtype=float), 5.0, None)
    p_pers = target["price_lag_24"].values.astype(float)
    c_pers = np.clip(target["carbon_lag_24"].values.astype(float), 5.0, None)

    wb_p = float(np.clip(price_blend, 0.0, 1.0))
    wb_c = float(np.clip(carbon_blend, 0.0, 1.0))
    p_hat = wb_p * p_gb + (1.0 - wb_p) * p_pers
    c_hat = np.clip(wb_c * c_gb + (1.0 - wb_c) * c_pers, 5.0, None)

    return {
        "price": p_hat,
        "carbon": c_hat,
        "price_gb": p_gb,
        "price_pers": p_pers,
        "carbon_gb": c_gb,
        "carbon_pers": c_pers,
        "method": "xgb_persistence_blend",
        "train_hours": int(len(train)),
    }


def evaluate_signal_saving_loss(
    cfg: S.FacilityConfig,
    load: np.ndarray,
    fc_price: np.ndarray,
    fc_carbon: np.ndarray,
    true_price: np.ndarray,
    true_carbon: np.ndarray,
) -> dict[str, float]:
    """Quantify downstream cost/CO2 saving lost when optimizing on forecast vs perfect signals (7.1)."""
    s_fc = S.day_signals(cfg, load, fc_price, fc_carbon)
    r_fc = S.solve(cfg, s_fc)
    s_true = S.day_signals(cfg, load, true_price, true_carbon)
    r_true = S.solve(cfg, s_true)

    if r_fc["status"] != "OPTIMAL" or r_true["status"] != "OPTIMAL":
        return {"saving_lost_usd": 0.0, "co2_lost_kg": 0.0, "forecast_plan_saving_usd": 0.0, "perfect_signal_saving_usd": 0.0}

    # Evaluate the schedule planned on forecast signals against the TRUE market signals
    acc_fc_on_true = S.account(r_fc["x"], s_true["X0"], s_true["p"], s_true["c"])
    acc_perfect = S.account(r_true["x"], s_true["X0"], s_true["p"], s_true["c"])
    return {
        "forecast_plan_saving_usd": round(float(acc_fc_on_true["cost_savings_usd"]), 4),
        "perfect_signal_saving_usd": round(float(acc_perfect["cost_savings_usd"]), 4),
        "saving_lost_usd": round(max(0.0, float(acc_perfect["cost_savings_usd"] - acc_fc_on_true["cost_savings_usd"])), 4),
        "co2_lost_kg": round(max(0.0, float(acc_perfect["co2_avoided_kg"] - acc_fc_on_true["co2_avoided_kg"])), 4),
    }


class MarketSignalAgent(BaseAgent):
    """Supplies day-ahead electricity prices and grid carbon intensity (published or forecasted)."""

    name = "Market Signal Agent"
    legacy_name = "Market Signal Agent"
    version = "1.0.0"
    depends_on = ["Data Agent"]
    role = "Provide day-ahead electricity price and carbon intensity (published when available, else GBDT forecast)"
    inputs = ["forecast day", "published price/carbon availability", "historical market & generation-mix series"]
    outputs = ["24h electricity price vector", "24h carbon intensity vector", "signal provenance"]
    learns = True
    uses_memory = True
    reward_spec = "r = -(normalized price + carbon forecast error) - downstream saving lost due to signal error"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "price_blend": 0.75,
            "carbon_blend": 0.75,
            "step_size": 0.05,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        day = ctx["day"]
        run_id = ctx["run_id"]
        req = ctx.get("req")
        plant = req.dataset_name if req is not None else "facility"
        mapping = req.mapping if req is not None else {}

        has_pub_price = bool(ctx.get("published_price_available", True)) and not bool(ctx.get("force_forecast_price", False))
        # Grid carbon intensity is not published day-ahead unless explicitly provided in file or marked available
        has_pub_carbon = bool(
            ctx.get("published_carbon_available", bool(mapping.get("carbon_col")))
        ) and not bool(ctx.get("force_forecast_carbon", False))

        recalled = self.memory.recall(
            similar_to={"plant_key": plant, "month": int(day.month)},
            k=3,
            before_date=str(day.date()),
            exclude_run_id=run_id,
        )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={
                "day": day,
                "has_pub_price": has_pub_price,
                "has_pub_carbon": has_pub_carbon,
            },
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=plant),
            summary={
                "plant_key": plant,
                "forecast_date": str(day.date()),
                "month": int(day.month),
                "has_pub_price": has_pub_price,
                "has_pub_carbon": has_pub_carbon,
                "recalled_count": len(recalled),
            },
        )

    def decide(self, obs: Observation) -> Decision:
        pub_p = bool(obs.context.get("has_pub_price", True))
        pub_c = bool(obs.context.get("has_pub_carbon", False))
        pol = self.policy.params

        mode_name = (
            "published_both"
            if (pub_p and pub_c)
            else "published_price_forecast_carbon"
            if (pub_p and not pub_c)
            else "forecast_price_published_carbon"
            if (not pub_p and pub_c)
            else "forecast_both"
        )
        chosen = Option(
            name=mode_name,
            params={
                "use_forecast_price": not pub_p,
                "use_forecast_carbon": not pub_c,
                "price_blend": float(pol.get("price_blend", 0.75)),
                "carbon_blend": float(pol.get("carbon_blend", 0.75)),
            },
            score=1.0,
            rationale="Use published day-ahead signals where available and GBDT forecasts where missing.",
        )
        alt = Option(
            name="forecast_both" if mode_name != "forecast_both" else "published_both",
            params={"use_forecast_price": True, "use_forecast_carbon": True},
            score=0.5,
            rationale="Alternative signal sourcing mode.",
        )
        return Decision(
            chosen=chosen,
            options=[chosen, alt],
            confidence=0.95 if (pub_p and pub_c) else 0.80,
            reason=(
                f"Price: {'published' if pub_p else 'GBDT forecast'}; "
                f"Carbon: {'published' if pub_c else 'GBDT forecast'}."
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
        day = ctx["day"]
        day_rows = ctx["ext"][ctx["ext"]["timestamp"].dt.normalize() == day]
        pub_price = day_rows["electricity_price_usd_kwh"].values.astype(float)
        pub_carbon = day_rows["carbon_intensity_gco2_kwh"].values.astype(float)

        use_fc_p = bool(decision.chosen.params.get("use_forecast_price", False))
        use_fc_c = bool(decision.chosen.params.get("use_forecast_carbon", False))
        fc_res = None
        if use_fc_p or use_fc_c:
            fc_res = forecast_market_day(
                day,
                history_df=ctx.get("market_history"),
                price_blend=float(decision.chosen.params.get("price_blend", 0.75)),
                carbon_blend=float(decision.chosen.params.get("carbon_blend", 0.75)),
            )

        price_out = fc_res["price"] if (use_fc_p and fc_res is not None) else pub_price
        carbon_out = fc_res["carbon"] if (use_fc_c and fc_res is not None) else pub_carbon

        ctx["market_signals"] = {
            "price": price_out,
            "carbon": carbon_out,
            "price_source": "forecast" if use_fc_p else "published",
            "carbon_source": "forecast" if use_fc_c else "published",
            "method": fc_res["method"] if fc_res is not None else "published",
        }
        # Only overwrite ctx price/carbon when explicitly enabled for forecast-signal operation
        if ctx.get("apply_market_forecasts", False):
            ctx["price"] = price_out
            ctx["carbon"] = carbon_out

        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Risk & Uncertainty Agent", "Cost Agent", "Carbon Agent", "Production Agent", "Optimization Agent"],
            msg_type=MessageType.INFORM,
            payload={
                "price_source": ctx["market_signals"]["price_source"],
                "carbon_source": ctx["market_signals"]["carbon_source"],
                "mean_price_usd_kwh": round(float(np.mean(price_out)), 4),
                "mean_carbon_g_kwh": round(float(np.mean(carbon_out)), 1),
            },
            round_num=int(ctx.get("round", 1)),
        )
        summary = (
            f"Market signals ready (price: {ctx['market_signals']['price_source']} "
            f"mean ${np.mean(price_out):.3f}/kWh; carbon: {ctx['market_signals']['carbon_source']} "
            f"mean {np.mean(carbon_out):.0f} g/kWh)."
        )
        data: dict[str, Any] = {
            "price_source": ctx["market_signals"]["price_source"],
            "carbon_source": ctx["market_signals"]["carbon_source"],
            "price_pred": price_out.tolist(),
            "carbon_pred": carbon_out.tolist(),
        }
        if fc_res is not None and "price_gb" in fc_res:
            data["price_gb"] = fc_res["price_gb"].tolist()
            data["price_pers"] = fc_res["price_pers"].tolist()
            data["carbon_gb"] = fc_res["carbon_gb"].tolist()
            data["carbon_pers"] = fc_res["carbon_pers"].tolist()
        return ActionResult(status="SUCCESS", outputs=summary, data=data, messages=[msg])

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        true_p = outcome.get("actual_price")
        true_c = outcome.get("actual_carbon")
        outputs = episode.get("outputs") or {}
        pred_p = outputs.get("price_pred")
        pred_c = outputs.get("carbon_pred")
        if true_p is None or true_c is None or pred_p is None or pred_c is None:
            return None

        tp, pp = np.asarray(true_p, float), np.asarray(pred_p, float)
        tc, pc = np.asarray(true_c, float), np.asarray(pred_c, float)
        p_err = float(np.mean(np.abs(tp - pp)) / max(float(np.mean(np.abs(tp))), 1e-4))
        c_err = float(np.mean(np.abs(tc - pc)) / max(float(np.mean(np.abs(tc))), 1.0))
        saving_lost = float(outcome.get("signal_saving_lost_usd", 0.0))
        base_cost = max(float(outcome.get("baseline_cost_usd", 100.0)), 1.0)
        downstream_pen = saving_lost / base_cost

        comp: dict[str, Any] = {
            "price_nmae": p_err,
            "carbon_nmae": c_err,
            "downstream_saving_loss_ratio": downstream_pen,
        }
        if "price_gb" in outputs and "price_pers" in outputs:
            comp["price_gb_mae"] = float(np.mean(np.abs(tp - np.asarray(outputs["price_gb"], float))))
            comp["price_pers_mae"] = float(np.mean(np.abs(tp - np.asarray(outputs["price_pers"], float))))
            comp["carbon_gb_mae"] = float(np.mean(np.abs(tc - np.asarray(outputs["carbon_gb"], float))))
            comp["carbon_pers_mae"] = float(np.mean(np.abs(tc - np.asarray(outputs["carbon_pers"], float))))

        total = -(0.5 * p_err + 0.5 * c_err) - downstream_pen
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=float(total),
            components=comp,
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Adapt GBDT-vs-persistence blend weights from observed signal errors."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        w_p = float(params.get("price_blend", 0.75))
        w_c = float(params.get("carbon_blend", 0.75))
        lr = float(params.get("step_size", 0.05))
        new_count = 0
        new_seen = list(seen)

        for ep in episodes:
            ep_id = ep.get("episode_id")
            comp = ep.get("reward_components") or {}
            if not ep_id or ep_id in seen or "price_gb_mae" not in comp:
                continue
            w_p += lr if comp["price_gb_mae"] < comp["price_pers_mae"] else -lr
            w_c += lr if comp["carbon_gb_mae"] < comp["carbon_pers_mae"] else -lr
            w_p = float(np.clip(w_p, 0.10, 0.95))
            w_c = float(np.clip(w_c, 0.10, 0.95))
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1

        if new_count == 0:
            return None

        new_params = {
            **params,
            "price_blend": round(w_p, 4),
            "carbon_blend": round(w_c, 4),
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "price_blend": new_params["price_blend"], "carbon_blend": new_params["carbon_blend"]},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        return upd

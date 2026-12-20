"""Feature and Forecasting agents for one forecast day.

Protocol (no leakage)
---------------------
* Every input is at least 24 hours old at forecast time (lags of 24, 48 and 168 hours, rolling
  means that end 24 hours back); calendar and production-calendar inputs are known a day ahead.
* Benchmark: the 14 whole days before the forecast day are held out. Every model is trained
  only on data before them, then scored on them (chronological, never shuffled).
* Final forecast: XGBoost retrained on all data before the forecast day.
* Explanation: exact TreeSHAP contributions from XGBoost (pred_contribs), in log-load units.
* Uncertainty: an empirical 80 % interval from the held-out days' forecast errors.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.agents import custom_data as CD
from src.agents import forecasting_agent as FA
from src.utils import config as C

HOLDOUT_DAYS = 14
FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend",
            "planned_shutdown", "shutdown_yesterday", "lag_24", "lag_48", "lag_168", "roll_mean_24", "roll_mean_168"]
NAMES = {"hour_sin": "Hour of the day", "hour_cos": "Hour of the day", "dow_sin": "Day of the week",
         "dow_cos": "Day of the week", "month_sin": "Season (month)", "month_cos": "Season (month)",
         "is_weekend": "Weekend", "planned_shutdown": "Planned shutdown tomorrow", "shutdown_yesterday": "Shutdown the day before",
         "lag_24": "Same hour, previous day", "lag_48": "Same hour, two days earlier", "lag_168": "Same hour, previous week",
         "roll_mean_24": "Average of the last day", "roll_mean_168": "Average of the last week"}


def extend_to(ds: pd.DataFrame, day: pd.Timestamp, shutdown: bool) -> pd.DataFrame:
    """Append the forecast day when it lies after the data (a true day-ahead forecast)."""
    ds = ds.copy()
    if (ds["timestamp"].dt.normalize() == day).sum() == 24:
        ds.loc[ds["timestamp"].dt.normalize() == day, "planned_shutdown"] = int(shutdown)
        return ds
    idx = pd.date_range(day, periods=24, freq="h")
    price, carbon, _ = CD.market_signals(idx)
    last = ds.iloc[-1]
    new = pd.DataFrame({"timestamp": idx, C.TARGET_COL: np.nan, "electricity_price_usd_kwh": price,
                        "carbon_intensity_gco2_kwh": carbon, "planned_shutdown": int(shutdown),
                        "production_mode": "normal"})
    for col in ("min_load_kwh", "max_load_kwh", "peak_cap_kwh", "ramp_limit_kwh"):
        new[col] = last[col]
    return pd.concat([ds, new], ignore_index=True)


def features(ds: pd.DataFrame) -> pd.DataFrame:
    y = ds[C.TARGET_COL]
    ts = ds["timestamp"]
    hour, dow, month = ts.dt.hour, ts.dt.dayofweek, ts.dt.month
    f = pd.DataFrame({"timestamp": ts, C.TARGET_COL: y})
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)
    f["is_weekend"] = (dow >= 5).astype(int)
    f["planned_shutdown"] = ds["planned_shutdown"].astype(int)
    f["shutdown_yesterday"] = ds["planned_shutdown"].shift(24)
    for k in (24, 48, 168):
        f[f"lag_{k}"] = y.shift(k)
    f["roll_mean_24"] = y.shift(24).rolling(24).mean()
    f["roll_mean_168"] = y.shift(24).rolling(168).mean()
    return f.dropna(subset=FEATURES).reset_index(drop=True)


def _metrics(a, p) -> dict:
    a, p = np.asarray(a, float), np.asarray(p, float)
    m = FA.metrics(a, p)
    valid = a > 0.1 * a.mean()                       # MAPE only where it is meaningful
    m["MAPE_pct"] = float(np.mean(np.abs((a[valid] - p[valid]) / a[valid])) * 100) if valid.any() else float("nan")
    return m


def _peak(frame, col) -> dict:
    g = frame.groupby(frame["timestamp"].dt.date)
    ape, timing = [], []
    for _, d in g:
        if len(d) != 24:
            continue
        a, p = d["actual"].values, d[col].values
        ape.append(abs(p.max() - a.max()) / max(a.max(), 1e-9) * 100)
        timing.append(abs(int(np.argmax(p)) - int(np.argmax(a))))
    return {"peak_error_pct": float(np.mean(ape)) if ape else float("nan"),
            "peak_timing_error_h": float(np.mean(timing)) if timing else float("nan")}


def _models():
    return {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=C.RANDOM_SEED),
        "XGBoost": FA._xgb(C.XGB_BASE, log_target=True),
    }


def run(ds: pd.DataFrame, day: pd.Timestamp, shutdown: bool, progress=None) -> dict:
    t0 = time.perf_counter()
    ext = extend_to(ds, day, shutdown)
    f = features(ext)
    hist = f[f["timestamp"] < day]
    target = f[f["timestamp"].dt.normalize() == day]
    if len(target) != 24:
        raise ValueError(f"Not enough history to forecast {day.date()}: at least 8 days before it are needed.")
    hold_start = day - pd.Timedelta(days=HOLDOUT_DAYS)
    train, hold = hist[hist["timestamp"] < hold_start], hist[hist["timestamp"] >= hold_start]
    train = train.dropna(subset=[C.TARGET_COL])
    if len(train) < 24 * 21 or len(hold) < 24 * 7:
        raise ValueError("Too little history before the forecast day for a held-out benchmark (need about 5 weeks).")

    # ---- benchmark on the held-out days -------------------------------------------------
    X_tr, y_tr, X_ho = train[FEATURES].values, train[C.TARGET_COL].values, hold[FEATURES].values
    bench = pd.DataFrame({"timestamp": hold["timestamp"].values, "actual": hold[C.TARGET_COL].values,
                          "Previous-day persistence": hold["lag_24"].values,
                          "Previous-week persistence": hold["lag_168"].values})
    for name, model in _models().items():
        if progress:
            progress(f"training {name} on {len(train):,} hours")
        model.fit(X_tr, y_tr)
        bench[name] = np.clip(model.predict(X_ho), 0, None)
    rows = []
    for col in bench.columns[2:]:
        m = _metrics(bench["actual"], bench[col])
        m.update(_peak(bench, col))
        m["model"] = col
        rows.append(m)
    metrics = pd.DataFrame(rows)[["model", "MAE", "RMSE", "MAPE_pct", "WAPE_pct", "R2", "peak_error_pct", "peak_timing_error_h"]]
    best_simple = metrics[metrics.model.str.contains("persistence")].sort_values("WAPE_pct").iloc[0]
    xgb_row = metrics[metrics.model == "XGBoost"].iloc[0]
    wk = bench["timestamp"].dt.dayofweek >= 5
    by_daytype = pd.DataFrame([
        {"day_type": "Weekdays", **{k: v for k, v in _metrics(bench.loc[~wk, "actual"], bench.loc[~wk, "XGBoost"]).items()
                                    if k in ("MAE", "WAPE_pct")}},
        {"day_type": "Weekends", **{k: v for k, v in _metrics(bench.loc[wk, "actual"], bench.loc[wk, "XGBoost"]).items()
                                    if k in ("MAE", "WAPE_pct")}}]) if wk.any() and (~wk).any() else pd.DataFrame()

    # ---- uncertainty: empirical 80 % band from held-out errors ------------------------------
    ratio = np.log1p(bench["actual"].values) - np.log1p(bench["XGBoost"].values)
    q_lo, q_hi = np.quantile(ratio, [0.10, 0.90])
    covered = float(np.mean((ratio >= q_lo) & (ratio <= q_hi)) * 100)

    # ---- final model and forecast -------------------------------------------------------------
    if progress:
        progress(f"retraining XGBoost on {len(hist.dropna(subset=[C.TARGET_COL])):,} hours before {day.date()}")
    full = hist.dropna(subset=[C.TARGET_COL])
    model = FA._xgb(C.XGB_BASE, log_target=True).fit(full[FEATURES].values, full[C.TARGET_COL].values)
    Xd = target[FEATURES].values
    pred = np.clip(model.predict(Xd), 0, None)
    lo = np.clip(np.expm1(np.log1p(pred) + q_lo), 0, None)
    hi = np.expm1(np.log1p(pred) + q_hi)
    actual = target[C.TARGET_COL].values.astype(float)

    # ---- explanation: TreeSHAP contributions (log-load units) ----------------------------------
    import xgboost as xgb
    booster = model.regressor_.get_booster()
    contrib = booster.predict(xgb.DMatrix(Xd), pred_contribs=True)          # (24, n_features + 1)
    contrib_df = pd.DataFrame(contrib[:, :-1], columns=FEATURES)
    grouped = contrib_df.T.groupby([NAMES[c] for c in FEATURES]).sum().T     # merge sin/cos pairs
    share = grouped.abs().mean()
    share = (share / share.sum() * 100).sort_values(ascending=False)
    fc = pd.DataFrame({"timestamp": target["timestamp"].values, "forecast_kwh": pred, "lower_kwh": lo, "upper_kwh": hi,
                       "actual_kwh": actual})
    day_metrics = _metrics(actual, pred) if not np.isnan(actual).any() else None
    if day_metrics:
        day_metrics.update(_peak(fc.rename(columns={"actual_kwh": "actual"}), "forecast_kwh"))
    return {
        "forecast": fc, "benchmark": metrics, "by_daytype": by_daytype,
        "beats_baseline": bool(xgb_row["WAPE_pct"] < best_simple["WAPE_pct"]),
        "best_simple": best_simple["model"], "interval": {"q_lo": float(q_lo), "q_hi": float(q_hi), "coverage_pct": covered},
        "contrib": grouped, "bias": float(contrib[0, -1]), "importance": share,
        "day_metrics": day_metrics, "actual_known": not np.isnan(actual).any(),
        "train_hours": int(len(full)), "holdout": [str(hold["timestamp"].min()), str(hold["timestamp"].max())],
        "model_version": f"xgboost-{xgb.__version__}-log-target-14h-features",
        "seconds": time.perf_counter() - t0,
    }

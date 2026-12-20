"""Run the whole system on another plant's load data (the website's 'Try it on your own data' page).

The same agents as the main pipeline, in memory, writing no project files:

    raw readings -> hourly kWh (Data Agent rules: continuous / batch split, operating limits,
    production calendar) -> features (Feature Agent) -> day-ahead XGBoost forecast trained on the
    first 80 % of the timeline, scored on the last 20 % -> for every full test day: the ideal plan
    (tomorrow known), the plan made on the forecast, and that plan applied to the real day with the
    on-the-day correction -> safety check and accounting.

Price and carbon intensity: the file's own columns if it has them; otherwise real German hourly
day-ahead prices and generation-mix carbon intensity for the same dates (2018-2019 are kept), or,
for other years, the German 2018-2019 average for the same month, day type and hour.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.agents import carbon_agent as CA
from src.agents import constraint_agent as CK
from src.agents import data_agent as DA
from src.agents import feature_agent as FE
from src.agents import forecasting_agent as FC
from src.agents import optimization_agent as O
from src.utils import config as C

MIN_DAYS = 42           # 6 weeks: one week of look-back, enough days to train and to test


class DataProblem(ValueError):
    """A problem with the uploaded data, explained in words the user can act on."""


# --------------------------------------------------------------------------- #
# 1. readings -> hourly load                                                   #
# --------------------------------------------------------------------------- #
def to_hourly(raw: pd.DataFrame, time_col: str, load_col: str, unit: str,
              price_col: str | None = None, carbon_col: str | None = None) -> pd.DataFrame:
    """unit: 'kW' (power readings, averaged per hour) or 'kWh' (energy per reading, summed per hour)."""
    t = _parse_times(raw[time_col])
    if t.isna().mean() > 0.2:
        raise DataProblem(f"Most values in '{time_col}' could not be read as dates and times.")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_localize(None)
    v = pd.to_numeric(raw[load_col], errors="coerce")
    if v.notna().sum() < 24 * MIN_DAYS:
        raise DataProblem(f"'{load_col}' has too few numeric values.")
    frame = pd.DataFrame({"t": t, "v": v}).dropna(subset=["t"]).sort_values("t")
    hour = frame["t"].dt.floor("h")
    load = frame["v"].groupby(hour).mean() if unit == "kW" else frame["v"].groupby(hour).sum(min_count=1)
    out = pd.DataFrame({C.TARGET_COL: load})
    for col, name in ((price_col, "price"), (carbon_col, "carbon")):
        if col:
            out[name] = pd.to_numeric(raw[col], errors="coerce").groupby(t.dt.floor("h")).mean()
    grid = pd.date_range(out.index.min(), out.index.max(), freq="h")
    out = out.reindex(grid)
    out.index.name = "timestamp"
    return out


def _parse_times(col: pd.Series) -> pd.Series:
    """Dates as written in the file; tries month-first, then day-first (13/01/2018), then mixed formats."""
    best = None
    for kw in ({}, {"dayfirst": True}, {"format": "mixed", "dayfirst": True}):
        try:
            t = pd.to_datetime(col, errors="coerce", **kw)
        except (ValueError, TypeError):
            continue
        if best is None or t.isna().sum() < best.isna().sum():
            best = t
        if t.notna().all():
            break
    return best


def clean(hourly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fill short gaps, cap outliers, keep whole days; report what was done."""
    y = hourly[C.TARGET_COL]
    report = {"hours": len(y), "missing_hours": int(y.isna().sum())}
    y = y.ffill(limit=6).interpolate(limit=24, limit_direction="both")
    report["hours_still_missing"] = int(y.isna().sum())
    y = y.fillna(y.groupby([y.index.dayofweek, y.index.hour]).transform("median"))
    neg = int((y < 0).sum())
    y = y.clip(lower=0)
    cap = y.mean() + 6 * y.std()
    report["negative_values_set_to_zero"] = neg
    report["outliers_capped"] = int((y > cap).sum())
    y = y.clip(upper=cap)
    out = hourly.assign(**{C.TARGET_COL: y})
    days = out.groupby(out.index.normalize()).size()
    whole = days.index[days == 24]
    out = out[out.index.normalize().isin(whole)]
    if out.index.normalize().nunique() < MIN_DAYS:
        raise DataProblem(f"At least {MIN_DAYS} whole days are needed; the file has "
                          f"{out.index.normalize().nunique()}.")
    report["days_used"] = int(out.index.normalize().nunique())
    report["first_day"], report["last_day"] = str(out.index.min().date()), str(out.index.max().date())
    return out, report


# --------------------------------------------------------------------------- #
# 2. price and carbon intensity                                                #
# --------------------------------------------------------------------------- #
def market_signals(idx: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, str]:
    sig = pd.read_csv(C.MARKET_SIGNALS_FILE, parse_dates=["timestamp"]).set_index("timestamp")
    exact = sig.reindex(idx)
    if exact.notna().all().all():
        return (exact["electricity_price_usd_kwh"].values, exact["carbon_intensity_gco2_kwh"].values,
                "real German hourly price and carbon intensity for the same dates")
    key = lambda t: [t.month, (t.dayofweek >= 5).astype(int), t.hour]   # noqa: E731
    prof = sig.groupby(key(sig.index)).mean()
    rows = prof.reindex(pd.MultiIndex.from_arrays(key(idx)))
    return (rows["electricity_price_usd_kwh"].values, rows["carbon_intensity_gco2_kwh"].values,
            "typical German price and carbon intensity (2018-2019 average for the same month, day type and hour)")


# --------------------------------------------------------------------------- #
# 3. the whole chain                                                           #
# --------------------------------------------------------------------------- #
def run(hourly: pd.DataFrame, name: str = "uploaded data") -> dict:
    data, report = clean(hourly)
    idx = data.index
    if "price" in data and data["price"].notna().all() and "carbon" in data and data["carbon"].notna().all():
        price, carbon, signal_source = data["price"].values, data["carbon"].values, "the file's own price and carbon columns"
    else:
        price, carbon, signal_source = market_signals(idx)
    cont, batch = DA._decompose_total(data[C.TARGET_COL])
    ds = DA.assemble(idx, cont, batch, np.full(len(idx), "normal"), price, carbon, "uploaded", calendar=True)

    # ---- forecast: the configuration selected for the main dataset -------------------------
    feat, sets = FE.make_features(ds)
    card = json.loads(C.MODEL_CARD_FILE.read_text()) if C.MODEL_CARD_FILE.exists() else {}
    set_name = "uniform_calendar" if "uniform_calendar" in sets else "uniform"
    params = C.XGB_CANDIDATES.get(card.get("xgboost_candidate", "standard"), C.XGB_BASE)
    log_target = bool(card.get("log_target", True))
    y = feat[C.TARGET_COL].values
    n = len(feat)
    split = int(n * C.TRAIN_FRACTION)
    X = feat[sets[set_name]].values
    model = FC._xgb(params, log_target).fit(X[:split], y[:split])
    pred = pd.DataFrame({"timestamp": feat["timestamp"].iloc[split:].values, "actual": y[split:],
                         "pred_xgboost": FC._predict(model, X[split:]),
                         "pred_naive_same_hour_last_week": feat["lag_168"].values[split:]})
    hourly_m = FC.metrics(pred["actual"], pred["pred_xgboost"])
    naive_m = FC.metrics(pred["actual"], pred["pred_naive_same_hour_last_week"])
    day = pred.groupby(pred["timestamp"].dt.date)[["actual", "pred_xgboost"]].sum()
    daily_m = FC.metrics(day["actual"], day["pred_xgboost"])

    # ---- plan, apply to the real day, check, account ------------------------------------------
    frame = ds.merge(pred[["timestamp", "pred_xgboost"]], on="timestamp", how="inner")
    rows = []
    for d in O.available_days(frame):
        fday, aday = O.day_inputs(frame, d, "forecast"), O.day_inputs(frame, d, "actual")
        ideal = O.optimize_day(aday)["schedule"]
        plan = O.optimize_day(fday)["schedule"]
        real = O.realised_schedule(plan, aday, cap=True)
        ia, pa, ra = CA.account(ideal), CA.account(plan), CA.account(real)
        rows.append({"date": str(d), "baseline_cost_usd": ia["baseline_cost_usd"],
                     "ideal_saving_usd": ia["cost_savings_usd"], "ideal_saving_pct": ia["cost_savings_pct"],
                     "promised_saving_usd": pa["cost_savings_usd"],
                     "real_saving_usd": ra["cost_savings_usd"], "real_saving_pct": ra["cost_savings_pct"],
                     "real_co2_avoided_kg": ra["co2_avoided_kg"], "real_co2_reduction_pct": ra["co2_reduction_pct"],
                     "ideal_limits_ok": bool((CK.check(ideal)["status"] == "PASS").all()),
                     "real_limits_ok": bool((CK.check(real)["status"] == "PASS").all())})
    days = pd.DataFrame(rows)
    if days.empty:
        raise DataProblem("No whole days were left in the test period after cleaning.")
    summary = {
        "days_tested": len(days),
        "ideal_saving_usd_per_day": days["ideal_saving_usd"].mean(),
        "ideal_saving_pct": days["ideal_saving_pct"].mean(),
        "real_saving_usd_per_day": days["real_saving_usd"].mean(),
        "real_saving_pct": days["real_saving_pct"].mean(),
        "real_co2_avoided_kg_per_day": days["real_co2_avoided_kg"].mean(),
        "real_co2_reduction_pct": days["real_co2_reduction_pct"].mean(),
        "share_of_ideal_kept_pct": days["real_saving_usd"].sum() / max(days["ideal_saving_usd"].sum(), 1e-9) * 100,
        "days_with_real_saving_pct": (days["real_saving_usd"] > 0).mean() * 100,
        "days_limits_ok_pct": days["real_limits_ok"].mean() * 100,
    }
    return {"name": name, "report": report, "signal_source": signal_source, "dataset": ds, "predictions": pred,
            "forecast": {"hourly": hourly_m, "naive_hourly": naive_m, "daily": daily_m, "feature_set": set_name,
                         "train_hours": split, "test_hours": n - split},
            "days": days, "summary": summary}


def demo_day(result: dict, date: str) -> dict:
    """Schedules for one test day of a finished run, for plotting."""
    frame = result["dataset"].merge(result["predictions"][["timestamp", "pred_xgboost"]], on="timestamp")
    fday, aday = O.day_inputs(frame, date, "forecast"), O.day_inputs(frame, date, "actual")
    plan = O.optimize_day(fday)["schedule"]
    return {"forecast": fday, "actual": aday, "plan": plan, "real": O.realised_schedule(plan, aday, cap=True),
            "ideal": O.optimize_day(aday)["schedule"]}

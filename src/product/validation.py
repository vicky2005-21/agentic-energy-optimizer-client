"""Data agent for the product: read, validate and clean a facility dataset.

Every check returns PASS, WARN or FAIL with a plain explanation. Any FAIL stops the pipeline:
the remaining agents never run on data that failed validation.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.agents import custom_data as CD
from src.agents import data_agent as DA
from src.utils import config as C

PRICE_UNITS = {"USD per kWh": 1.0, "USD per MWh": 1 / 1000, "EUR per kWh": C.EUR_TO_USD,
               "EUR per MWh": C.EUR_TO_USD / 1000}
MIN_DAYS = CD.MIN_DAYS
RECOMMENDED_DAYS = 90


def read_csv(data: bytes) -> pd.DataFrame:
    import io
    df = pd.read_csv(io.BytesIO(data))
    if df.shape[1] == 1 and ";" in str(df.columns[0]):
        df = pd.read_csv(io.BytesIO(data), sep=";")
    return df


def dataset_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


def validate(raw: pd.DataFrame, time_col: str | None, load_col: str | None, unit: str = "kWh",
             price_col: str | None = None, price_unit: str = "USD per kWh", carbon_col: str | None = None) -> dict:
    """Returns {checks, ok, hourly (cleaned DataFrame or None), clean_report, provenance, summary}."""
    checks: list[dict] = []

    def add(name, status, detail):
        checks.append({"check": name, "status": status, "detail": detail})

    out = {"checks": checks, "ok": False, "hourly": None, "clean_report": {}, "provenance": [], "summary": {}}
    # 1 required columns
    missing = [n for n, c in (("date/time", time_col), ("energy use", load_col)) if not c or c not in raw.columns]
    if missing:
        add("Required columns", "FAIL", f"Missing column(s): {', '.join(missing)}.")
        return out
    add("Required columns", "PASS", f"Date/time '{time_col}' and energy use '{load_col}' found.")
    # 2 timestamps
    t = CD._parse_times(raw[time_col])
    bad = float(t.isna().mean()) if t is not None else 1.0
    if bad > 0.2:
        add("Timestamps readable", "FAIL", f"{bad:.0%} of '{time_col}' could not be read as dates.")
        return out
    add("Timestamps readable", "PASS" if bad == 0 else "WARN",
        "All timestamps read." if bad == 0 else f"{bad:.1%} unreadable timestamps dropped.")
    tz = getattr(t.dt, "tz", None)
    add("Time zone", "PASS" if tz is None else "WARN",
        "No time zone in the file: local plant time assumed; price and carbon are matched on the local clock."
        if tz is None else f"Time zone {tz} found: converted to local clock time, then matched to market data.")
    # 3 duplicates
    dup = int(t.duplicated().sum())
    add("Duplicate timestamps", "PASS" if dup == 0 else "WARN",
        "None." if dup == 0 else f"{dup} duplicate readings removed (first kept), so energy is not counted twice.")
    raw = raw.loc[~t.duplicated()].copy()
    # 4 numeric load
    v = pd.to_numeric(raw[load_col], errors="coerce")
    nonnum = float(v.isna().mean())
    add("Energy values numeric", "FAIL" if nonnum > 0.2 else ("WARN" if nonnum > 0 else "PASS"),
        f"{nonnum:.1%} of '{load_col}' are not numbers." if nonnum else "All energy values are numbers.")
    if nonnum > 0.2:
        return out
    neg = int((v < 0).sum())
    add("No negative energy", "PASS" if neg == 0 else "WARN",
        "None." if neg == 0 else f"{neg} negative readings set to 0 (meters cannot run backwards).")
    # 5 interval
    step = t.dropna().sort_values().diff().dropna()
    med = step.median() if len(step) else pd.Timedelta(0)
    if med > pd.Timedelta(hours=1):
        add("Reading interval", "FAIL", f"Readings every {med}; hourly or finer is required.")
        return out
    add("Reading interval", "PASS", f"Readings every {int(med.total_seconds() // 60)} minutes; combined into hours "
        f"({'averaged as kW' if unit == 'kW' else 'added up as kWh'}).")
    # 6 hourly frame
    try:
        hourly = CD.to_hourly(raw, time_col, load_col, unit, price_col, carbon_col)
    except CD.DataProblem as e:
        add("Hourly conversion", "FAIL", str(e))
        return out
    if price_col and "price" in hourly:
        hourly["price"] = hourly["price"] * PRICE_UNITS.get(price_unit, 1.0)
    # 7 missing intervals
    miss = int(hourly[C.TARGET_COL].isna().sum())
    share = miss / max(len(hourly), 1)
    longest = int(hourly[C.TARGET_COL].isna().astype(int).groupby(hourly[C.TARGET_COL].notna().cumsum()).sum().max() or 0)
    add("Missing hourly intervals", "FAIL" if share > 0.2 else ("WARN" if miss else "PASS"),
        "None." if not miss else f"{miss} missing hours ({share:.1%}), longest gap {longest} h; filled from neighbouring "
        "readings or the usual value for that weekday and hour.")
    if share > 0.2:
        return out
    # 8 units plausibility
    medv = float(hourly[C.TARGET_COL].median())
    if medv > 1e6:
        add("Units plausible", "WARN", f"Median {medv:,.0f} kWh per hour is very high: values may be in Wh.")
    elif 0 < medv < 0.01:
        add("Units plausible", "WARN", f"Median {medv:.4f} kWh per hour is very low: values may be in MWh.")
    else:
        add("Units plausible", "PASS", f"Median load {medv:,.1f} kWh per hour.")
    # 9 price / carbon columns
    if price_col:
        pr = hourly["price"].dropna()
        okp = pr.between(-1, 5).mean() > 0.99 if len(pr) else False
        add("Price values", "PASS" if okp else "WARN",
            f"Converted from {price_unit} to USD per kWh; range {pr.min():.3f} to {pr.max():.3f}." if len(pr) else "Empty.")
    if carbon_col:
        cb = hourly["carbon"].dropna()
        okc = cb.between(0, 1500).mean() > 0.99 if len(cb) else False
        add("Carbon intensity values", "PASS" if okc else "WARN",
            f"Range {cb.min():.0f} to {cb.max():.0f} g CO2e per kWh." if len(cb) else "Empty.")
    # 10 cleaning and history length
    try:
        clean, rep = CD.clean(hourly)
    except CD.DataProblem as e:
        add("Sufficient history", "FAIL", str(e))
        return out
    days = rep["days_used"]
    add("Sufficient history", "PASS" if days >= RECOMMENDED_DAYS else "WARN",
        f"{days} whole days ({rep['first_day']} to {rep['last_day']})."
        + ("" if days >= RECOMMENDED_DAYS else f" At least {RECOMMENDED_DAYS} days are recommended for a reliable forecast."))
    if rep.get("outliers_capped"):
        add("Extreme values", "WARN", f"{rep['outliers_capped']} readings above mean + 6 standard deviations capped.")
    else:
        add("Extreme values", "PASS", "None above mean + 6 standard deviations.")
    # 11 daylight saving
    per_day = pd.Series(t.dropna().dt.floor("h").unique()).dt.normalize().value_counts()
    odd = int(((per_day == 23) | (per_day == 25)).sum())
    if odd:
        add("Clock changes", "WARN", f"{odd} day(s) with 23 or 25 hours (daylight saving): handled on the hourly grid.")
    signals = "the file's own price and carbon columns" if (price_col and carbon_col) else \
        "German day-ahead prices and generation-mix carbon intensity (Energy-Charts), matched by date and hour"
    out.update(ok=not any(c["status"] == "FAIL" for c in checks), hourly=clean, clean_report=rep,
               summary={"days": days, "first_day": rep["first_day"], "last_day": rep["last_day"],
                        "mean_kwh": float(clean[C.TARGET_COL].mean()), "rows": int(len(clean)), "signals": signals})
    out["provenance"] = provenance(load_col, unit, price_col, carbon_col)
    return out


def provenance(load_col, unit, price_col, carbon_col) -> list[dict]:
    return [
        {"data": f"Hourly energy use ('{load_col}', {unit})", "type": "Measured", "how": "From the uploaded meter readings"},
        {"data": "Electricity price", "type": "Measured",
         "how": "From the file" if price_col else "German day-ahead market price for the same local hour (Energy-Charts / SMARD)"},
        {"data": "Grid carbon intensity", "type": "Measured" if carbon_col else "Derived",
         "how": "From the file" if carbon_col else "German hourly generation mix x IPCC AR5 life-cycle emission factors"},
        {"data": "Hourly values, filled gaps", "type": "Derived", "how": "Readings combined per hour; short gaps filled"},
        {"data": "Operating limits (min, max, peak cap, ramp)", "type": "Derived",
         "how": "From the plant's own load distribution; editable in the facility configuration"},
        {"data": "Planned shutdown days", "type": "Derived", "how": "Non-Sunday days below 40% of a normal weekday's energy"},
        {"data": "Flexible share, energy band", "type": "Assumed", "how": "Set in the facility configuration"},
        {"data": "Batch reactor (power, duration, window)", "type": "Assumed", "how": "Hypothetical process, set in the configuration"},
        {"data": "Equipment availability", "type": "Assumed", "how": "Set in the configuration"},
        {"data": "Next-day load", "type": "Forecast", "how": "XGBoost model output (Forecasting agent)"},
    ]


def assemble(clean: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Cleaned hourly load -> the Data agent table with price, carbon, limits and calendar."""
    idx = clean.index
    if "price" in clean and clean["price"].notna().all() and "carbon" in clean and clean["carbon"].notna().all():
        price, carbon, src = clean["price"].values, clean["carbon"].values, "the file's own price and carbon columns"
    else:
        price, carbon, src = CD.market_signals(idx)
    cont, batch = DA._decompose_total(clean[C.TARGET_COL])
    ds = DA.assemble(idx, cont, batch, np.full(len(idx), "normal"), price, carbon, "facility", calendar=True)
    return ds, src


def last_working_day(ds: pd.DataFrame) -> pd.Timestamp:
    """Most recent whole day that is not a planned shutdown (a representative demonstration day)."""
    day = ds["timestamp"].dt.normalize()
    shut = ds.groupby(day)["planned_shutdown"].max()
    work = shut[shut == 0]
    return work.index.max() if len(work) else day.max()

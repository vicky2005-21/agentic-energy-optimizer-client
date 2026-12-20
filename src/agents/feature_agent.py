"""Feature Engineering Agent.

Design rule: the forecast is DAY-AHEAD (24 h horizon), because the optimizer
schedules the next 24 hours. Therefore every lag / rolling feature is built from
data that is at least 24 h old, and contemporaneous process measurements
(process_load_index, equipment loads, batch_active) are NOT used as predictors -
they would not be known at forecast time and would leak the target.

Known-in-advance covariates that ARE allowed: calendar, the planned operating mode
(production mode, or the steel plant's load-period schedule), and an ambient-temperature
forecast when the data source has one.

Two feature sets are produced so the process-aware idea can be tested honestly:
    uniform        - same lag recipe applied to total load
    process_aware  - separate lag / window recipes for the continuous (slow) and
                     batch (pulsed) parts of the load
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.utils import config as C

H = 24  # forecast horizon: minimum lag


def build_features(df: pd.DataFrame | None = None) -> pd.DataFrame:
    C.ensure_dirs()
    if df is None:
        df = pd.read_csv(C.FINAL_DATASET, parse_dates=["timestamp"])
    f, sets = make_features(df)
    f.to_csv(C.MODEL_FEATURES_FILE, index=False)
    with open(C.FEATURE_COLUMNS_JSON, "w") as fh:
        json.dump({"target": C.TARGET_COL, "horizon_hours": H, **sets}, fh, indent=2)
    return f


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Feature table and the named feature sets. Writes nothing (also used for uploads)."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    y = df[C.TARGET_COL]
    cont, batch = df["continuous_load_kwh"], df["batch_load_kwh"]
    f = pd.DataFrame({"timestamp": df["timestamp"], C.TARGET_COL: y})

    # ---- calendar (known in advance) ----
    hour, dow, month = df["timestamp"].dt.hour, df["timestamp"].dt.dayofweek, df["timestamp"].dt.month
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    f["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    f["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    f["is_weekend"] = (dow >= 5).astype(int)

    # ---- planned / forecast covariates (temperature only when the source has it) ----
    known = []
    if "ambient_temp_c" in df.columns:
        f["ambient_temp_c"] = df["ambient_temp_c"]
        known.append("ambient_temp_c")
    for m in sorted(df["production_mode"].unique()):
        f[f"mode_{m}"] = (df["production_mode"] == m).astype(int)
        known.append(f"mode_{m}")
    calendar = []
    if "planned_shutdown" in df.columns:          # production calendar: known a day ahead
        f["planned_shutdown"] = df["planned_shutdown"]
        f["shutdown_yesterday"] = df["planned_shutdown"].shift(24)
        calendar = ["planned_shutdown", "shutdown_yesterday"]

    # ---- uniform lag recipe (total load) ----
    f["lag_24"] = y.shift(24)
    f["lag_48"] = y.shift(48)
    f["lag_168"] = y.shift(168)
    f["roll_mean_24"] = y.shift(H).rolling(24).mean()
    f["roll_mean_168"] = y.shift(H).rolling(168).mean()

    # ---- process-aware recipe ----
    # continuous part: slow dynamics -> long smoothing windows
    f["cont_lag_24"] = cont.shift(24)
    f["cont_lag_168"] = cont.shift(168)
    f["cont_roll_mean_24"] = cont.shift(H).rolling(24).mean()
    f["cont_roll_mean_168"] = cont.shift(H).rolling(168).mean()
    # batch part: pulsed, repeats at the same hour -> same-hour lags
    f["batch_lag_24"] = batch.shift(24)
    f["batch_lag_48"] = batch.shift(48)
    f["batch_lag_72"] = batch.shift(72)
    f["batch_lag_168"] = batch.shift(168)
    f["batch_same_hour_mean_3d"] = (batch.shift(24) + batch.shift(48) + batch.shift(72)) / 3

    calendar_cov = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
                    "is_weekend"] + known
    uniform = calendar_cov + ["lag_24", "lag_48", "lag_168", "roll_mean_24", "roll_mean_168"]
    process_aware = calendar_cov + [
        "cont_lag_24", "cont_lag_168", "cont_roll_mean_24", "cont_roll_mean_168",
        "batch_lag_24", "batch_lag_48", "batch_lag_72", "batch_lag_168", "batch_same_hour_mean_3d"]

    sets = {"uniform": uniform, "process_aware": process_aware}
    if calendar:
        sets["uniform_calendar"] = uniform + calendar
        sets["process_aware_calendar"] = process_aware + calendar

    f = f.dropna().reset_index(drop=True)     # drops the first 191 rows (longest lookback)
    return f, sets


if __name__ == "__main__":
    out = build_features()
    print(out.shape, "NaNs:", int(out.isna().sum().sum()))

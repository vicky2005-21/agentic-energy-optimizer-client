"""Data Agent - builds data/processed/final_energy_process_dataset.csv.

The data source is chosen by config.DATA_SOURCE.

steel_germany_2018 (default)
    Real hourly load of a steel plant (UCI dataset 851, South Korea, 2018), with its
    light / medium / maximum load-period schedule as the operating mode, priced and
    carbon-weighted with real German 2018 hourly day-ahead prices and generation mix
    (see real_data.py). No temperature is available for this source.

uci_household
    The UCI household series, cleaned, resampled to hourly and rescaled to plant size,
    with SIMULATED temperature, production mode, price and carbon intensity.
    If the raw file is missing, a generated base load is used (`generated_base_load`).

In every case the continuous / batch split, the equipment-load percentages and the
operating limits are DERIVED from the load by the rules below, and are labelled as such
in the data dictionary. No plant SCADA data is used or claimed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.agents import real_data as RD
from src.utils import config as C

MODE_MULT = {"startup": 0.90, "normal": 1.00, "high_demand": 1.15}
BATCH_PROFILE = np.array([0.6, 1.0, 1.0, 1.0, 0.7])   # 5-hour batch pulse shape


# --------------------------------------------------------------------------- #
# base load                                                                   #
# --------------------------------------------------------------------------- #
def load_uci_hourly(path) -> pd.Series:
    """Raw UCI file -> hourly average kW (== kWh in that hour)."""
    df = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False,
                     usecols=["Date", "Time", "Global_active_power"])
    ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S",
                        errors="coerce")
    s = pd.Series(pd.to_numeric(df["Global_active_power"], errors="coerce").values, index=ts)
    s = s[~s.index.isna()]
    s = s[~s.index.duplicated(keep="first")].sort_index()
    hourly = s.resample("h").mean()
    hourly = hourly.ffill(limit=6).interpolate(limit_direction="both")
    mu, sd = hourly.mean(), hourly.std()
    hourly = hourly.clip(lower=0, upper=mu + 4 * sd)           # Z-score style outlier cap
    hourly.name = C.TARGET_COL
    return hourly


def _ar1(n: int, rng: np.random.Generator, phi: float, sigma: float) -> np.ndarray:
    e = rng.normal(0, sigma, n)
    out = np.zeros(n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + e[i]
    return out


# --------------------------------------------------------------------------- #
# simulated layers                                                            #
# --------------------------------------------------------------------------- #
def _simulate_environment(idx: pd.DatetimeIndex, rng: np.random.Generator):
    n = len(idx)
    hour, doy = idx.hour.values, idx.dayofyear.values
    temp = (18 + 10 * np.sin(2 * np.pi * (doy - 110) / 365.25)
            + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + _ar1(n, rng, 0.97, 0.35))

    days = idx.normalize().unique()
    day_mode = {}
    for d in days:
        if d.dayofweek >= 5:
            m = "normal"
        else:
            r = rng.random()
            m = "high_demand" if r < 0.22 else ("startup" if r < 0.30 else "normal")
            if d.dayofweek == 0 and rng.random() < 0.5:
                m = "startup"
        day_mode[d] = m
    mode = np.array([day_mode[d] for d in idx.normalize()])
    return temp, mode


def _generate_components(idx, temp, mode, rng):
    """Continuous + batch load for the generated-base-load path."""
    n = len(idx)
    hour, dow = idx.hour.values, idx.dayofweek.values
    mult = np.array([MODE_MULT[m] for m in mode])
    weekend = np.where(dow >= 5, 0.93, 1.0)
    cont = (610 * (1 + 0.012 * (temp - 18)) * mult * weekend
            * (1 + 0.04 * np.sin(2 * np.pi * (hour - 6) / 24)))

    batch = np.zeros(n)
    ndays = n // 24
    for di in range(ndays):
        base = di * 24
        weekday = dow[base] < 5
        starts = [6, 15] if weekday else [10]
        for s0 in starts:
            s = base + s0 + int(rng.integers(-1, 2))
            amp = 330 * mult[base] * (1 + 0.08 * rng.standard_normal())
            for k, w in enumerate(BATCH_PROFILE):
                j = s + k
                if 0 <= j < n:
                    batch[j] += amp * w
    cont = cont * (1 + 0.025 * rng.standard_normal(n))
    batch = batch * (1 + 0.04 * rng.standard_normal(n)).clip(0.8)
    return cont, np.clip(batch, 0, None)


def _decompose_total(total: pd.Series):
    """Split a real total-load shape into slow (continuous) and fast (batch) parts.
    The 24-hour mean is trailing (past and current hour only), so lagged features built
    from these parts never contain information from after their timestamp."""
    cont = 0.65 * total.rolling(24, min_periods=1).mean()
    batch = (total - cont).clip(lower=0)
    return cont.values, batch.values


def _price(idx, rng):
    h, dow, m = idx.hour.values, idx.dayofweek.values, idx.month.values
    base = np.select([h < 6, h < 10, h < 17, h < 22], [0.065, 0.095, 0.110, 0.185], 0.090)
    base = np.where(np.isin(m, [6, 7, 8, 9]) & (h >= 13) & (h < 19), base * 1.25, base)
    base = base * np.where(dow >= 5, 0.88, 1.0)
    day_level = np.exp(rng.normal(0, 0.06, len(idx) // 24 + 2))
    base = base * day_level[np.arange(len(idx)) // 24] * (1 + 0.02 * rng.standard_normal(len(idx)))
    return np.clip(base, 0.03, None)


def _carbon(idx, rng):
    h, doy = idx.hour.values, idx.dayofyear.values
    solar = 0.6 + 0.4 * np.sin(2 * np.pi * (doy - 80) / 365.25)         # more sun in summer
    c = (470 - 190 * solar * np.exp(-((h - 12.5) / 2.8) ** 2)
         + 95 * np.exp(-((h - 19) / 2.2) ** 2))
    day_wind = rng.normal(0, 28, len(idx) // 24 + 2)
    c = c + day_wind[np.arange(len(idx)) // 24] + 6 * rng.standard_normal(len(idx))
    return np.clip(c, 120, None)


# --------------------------------------------------------------------------- #
# main                                                                         #
# --------------------------------------------------------------------------- #
def build_dataset(source: str | None = None) -> pd.DataFrame:
    C.ensure_dirs()
    source = source or C.DATA_SOURCE
    rng = np.random.default_rng(C.RANDOM_SEED)
    price = carbon = renew = temp = None

    if source == "steel_germany_2018" and C.STEEL_FILE.exists():
        steel = RD.load_steel_hourly()
        idx = steel.index
        mode = steel["load_period"].values
        cont, batch = _decompose_total(steel[C.TARGET_COL])
        grid = RD.germany_hourly().reindex(idx)
        price = grid["electricity_price_usd_kwh"].values
        carbon = grid["carbon_intensity_gco2_kwh"].values
        renew = grid["renewable_share_pct"].values
    elif source in ("steel_germany_2018", "uci_household") and C.RAW_UCI_FILE.exists():
        source = "uci_household_scaled"
        base = load_uci_hourly(C.RAW_UCI_FILE)
        base = base * (C.PLANT_MEAN_KWH / base.mean())
        idx = base.index
        temp, mode = _simulate_environment(idx, rng)
        cont, batch = _decompose_total(base)
    else:
        source = "generated_base_load"
        idx = pd.date_range(C.GENERATED_START, periods=C.GENERATED_HOURS, freq="h")
        temp, mode = _simulate_environment(idx, rng)
        cont, batch = _generate_components(idx, temp, mode, rng)

    df = assemble(idx, cont, batch, mode,
                  _price(idx, rng) if price is None else price,
                  _carbon(idx, rng) if carbon is None else carbon,
                  source, temp=temp, renew=renew, calendar=source == "steel_germany_2018")
    if source == "steel_germany_2018":
        RD.export_market_signals()            # real price / carbon kept for pricing uploaded data
    df.to_csv(C.FINAL_DATASET, index=False)

    # columns that are simulated or derived rather than measured
    sim_cols = ["timestamp", "continuous_load_kwh", "batch_load_kwh", "ambient_temp_c",
                "production_mode", "process_load_index", "batch_active", "reactor_load_pct",
                "separator_load_pct", "compressor_load_pct", "electricity_price_usd_kwh",
                "carbon_intensity_gco2_kwh"]
    if source == "steel_germany_2018":
        sim_cols = [c for c in sim_cols if c not in ("production_mode", "electricity_price_usd_kwh",
                                                     "carbon_intensity_gco2_kwh")]
    df[[c for c in sim_cols if c in df.columns]].to_csv(C.SIMULATED_SIGNALS_FILE, index=False)

    _write_quality(df, source)
    _write_dictionary(source)
    return df


def assemble(idx, cont, batch, mode, price, carbon, source: str, temp=None, renew=None,
             calendar: bool = False) -> pd.DataFrame:
    """The hourly table every later agent reads: load and its continuous / batch parts,
    derived process columns, price, carbon intensity and the derived operating limits.
    Writes nothing, so it is also used for data uploaded on the website."""
    cont, batch = np.asarray(cont, float), np.asarray(batch, float)
    total = cont + batch
    df = pd.DataFrame({"timestamp": idx})
    df[C.TARGET_COL] = total
    df["continuous_load_kwh"] = cont
    df["batch_load_kwh"] = batch
    if temp is not None:
        df["ambient_temp_c"] = temp
    df["production_mode"] = mode

    s = pd.Series(total)
    df["process_load_index"] = s / s.median()
    df["batch_active"] = (batch > 0.25 * np.nanmax(batch)).astype(int)
    df["reactor_load_pct"] = np.clip(100 * cont / np.quantile(cont, 0.99), 0, 100)
    df["separator_load_pct"] = np.clip(100 * batch / max(np.quantile(batch, 0.99), 1e-9), 0, 100)
    df["compressor_load_pct"] = np.clip(100 * total / np.quantile(total, 0.99), 0, 100)

    df["electricity_price_usd_kwh"] = price
    df["carbon_intensity_gco2_kwh"] = carbon
    if renew is not None:
        df["grid_renewable_share_pct"] = renew

    # operating limits (static plant parameters derived from the load distribution)
    p01, p50, p98 = np.quantile(total, [0.01, 0.50, 0.98])
    ramp = np.abs(np.diff(total)).max() * 1.05
    df["min_load_kwh"] = 0.90 * p01
    df["peak_cap_kwh"] = p98
    df["max_load_kwh"] = 1.15 * p98
    df["ramp_limit_kwh"] = ramp
    df["shiftable_load_kwh"] = C.SHIFT_FRACTION * total
    if calendar:
        df["planned_shutdown"] = _production_calendar(df)
    df["data_source"] = source

    # hygiene
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    num_cols = df.select_dtypes("number").columns
    df[num_cols] = df[num_cols].round(4)
    return df


def _production_calendar(df: pd.DataFrame) -> np.ndarray:
    """1 for every hour of a planned shutdown day (see config.SHUTDOWN_THRESHOLD).
    Stands in for the plant's own production calendar, which a plant knows a day ahead."""
    day = df["timestamp"].dt.normalize()
    energy = df.groupby(day)[C.TARGET_COL].sum()
    weekday = energy.index.dayofweek
    closed = energy.index[(weekday != 6) & (energy.values < C.SHUTDOWN_THRESHOLD * np.median(energy.values[weekday < 5]))]
    return day.isin(closed).astype(int).values


def _write_quality(df: pd.DataFrame, source: str) -> None:
    q = {
        "rows": len(df),
        "start": df["timestamp"].min(),
        "end": df["timestamp"].max(),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_timestamps": int(df["timestamp"].duplicated().sum()),
        "negative_energy_values": int((df[C.TARGET_COL] < 0).sum()),
        "avg_energy_load_kwh": round(df[C.TARGET_COL].mean(), 2),
        "avg_carbon_intensity_gco2_kwh": round(df["carbon_intensity_gco2_kwh"].mean(), 2),
        "avg_price_usd_kwh": round(df["electricity_price_usd_kwh"].mean(), 4),
        "data_source": source,
    }
    pd.DataFrame({"metric": list(q.keys()), "value": [str(v) for v in q.values()]}) \
        .to_csv(C.DATA_QUALITY_FILE, index=False)


def _write_dictionary(source: str) -> None:
    steel = source == "steel_germany_2018"
    base_kind = {"steel_germany_2018": "real (UCI steel plant, 2018)",
                 "uci_household_scaled": "real (UCI household, rescaled)"}.get(source, "generated")
    rows = [
        ("timestamp", "index", "Hourly timestamp (local plant time, hour start)"),
        (C.TARGET_COL, base_kind, "Total facility energy per hour (kWh)" +
         (": sum of the four 15-minute readings of the steel plant" if steel else ". Base load signal.")),
        ("continuous_load_kwh", "derived", "Slow share of load = 0.65 x trailing 24-hour mean of total load"),
        ("batch_load_kwh", "derived", "Pulsed share of load = total minus continuous part (never below 0)"),
    ]
    if not steel:
        rows.append(("ambient_temp_c", "simulated", "Ambient temperature, seasonal + daily cycle + AR(1) noise"))
    rows += [
        ("production_mode", "real (UCI steel plant)" if steel else "simulated",
         "Load period from the steel dataset (light_load / medium_load / maximum_load), a fixed time-of-day "
         "schedule known in advance" if steel else "startup / normal / high_demand, set per day"),
        ("process_load_index", "derived", "Load divided by its median"),
        ("batch_active", "derived", "1 when batch load is above 25 % of its maximum"),
        ("reactor_load_pct", "derived", "Continuous load as % of its 99th percentile"),
        ("separator_load_pct", "derived", "Batch load as % of its 99th percentile"),
        ("compressor_load_pct", "derived", "Total load as % of its 99th percentile"),
        ("electricity_price_usd_kwh", "real (German day-ahead market, 2018)" if steel else "simulated",
         f"EPEX day-ahead price, bidding zone DE-AT-LU / DE-LU, converted at {C.EUR_TO_USD} USD/EUR "
         "(Energy-Charts, SMARD, CC BY 4.0). Wholesale energy component only" if steel
         else "Time-of-use price curve with day-level noise"),
        ("carbon_intensity_gco2_kwh", "real (German generation mix, 2018)" if steel else "simulated",
         "Hourly German public net generation by fuel x IPCC AR5 life-cycle emission factors "
         "(see config.EMISSION_FACTORS)" if steel else "Grid carbon intensity: midday solar dip, evening peak"),
    ]
    if steel:
        rows.append(("planned_shutdown", "reconstructed (production calendar)",
                     f"1 on planned shutdown days: days other than Sunday with total energy below "
                     f"{C.SHUTDOWN_THRESHOLD:.0%} of the median weekday. Stands in for the plant's own production "
                     "calendar, which a plant knows a day ahead"))
        rows.append(("grid_renewable_share_pct", "real (German generation mix, 2018)",
                     "Share of German public net generation from renewable sources"))
    rows += [
        ("min_load_kwh", "derived", "Minimum operating load = 0.9 x 1st percentile of load"),
        ("peak_cap_kwh", "derived", "Peak demand cap = 98th percentile of load"),
        ("max_load_kwh", "derived", "Equipment maximum = 1.15 x peak cap"),
        ("ramp_limit_kwh", "derived", "Max hour-to-hour change = 1.05 x largest observed ramp"),
        ("shiftable_load_kwh", "derived", "Shiftable share = SHIFT_FRACTION x load"),
        ("data_source", "meta", source),
    ]
    pd.DataFrame(rows, columns=["column", "type", "description"]).to_csv(C.DATA_DICTIONARY_FILE, index=False)


if __name__ == "__main__":
    out = build_dataset()
    print(out.shape, out["data_source"].iloc[0])

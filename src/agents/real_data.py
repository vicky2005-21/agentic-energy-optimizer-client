"""Real data sources for the Data Agent.

Steel load
    UCI dataset 851, "Steel Industry Energy Consumption": a steel plant in South Korea,
    15-minute energy readings for 2018. Readings are interval-ending; a '00:00' row
    carries the date of the day it closes (it is really 24:00), so it is moved one day on.

German market and grid, 2018
    Energy-Charts API (Fraunhofer ISE), data from Bundesnetzagentur | SMARD.de, CC BY 4.0.
    * day-ahead price, hourly, EUR/MWh (bidding zone DE-AT-LU until 30 Sep 2018, DE-LU after)
    * public net generation by fuel, 15-minute, MW
    Downloads are cached in data/raw/germany_2018/ so the pipeline runs offline afterwards.

Both are put on the same local wall-clock hours: the plant's local hour h is paired with
German local hour h on the same date ("the plant buys power in the German market").
"""
from __future__ import annotations

import json
import time
import urllib.request

import numpy as np
import pandas as pd

from src.utils import config as C

def price_zones(year: int) -> tuple:
    """German day-ahead bidding zone(s): DE-AT-LU until 30 Sep 2018, DE-LU from 1 Oct 2018."""
    if year < 2018:
        return (("DE-AT-LU", f"{year}-01-01", f"{year}-12-31"),)
    if year == 2018:
        return (("DE-AT-LU", "2018-01-01", "2018-09-30"), ("DE-LU", "2018-10-01", "2018-12-31"))
    return (("DE-LU", f"{year}-01-01", f"{year}-12-31"),)


LOCAL_TZ = "Europe/Berlin"


# --------------------------------------------------------------------------- #
# steel plant load                                                             #
# --------------------------------------------------------------------------- #
def load_steel_hourly(path=None) -> pd.DataFrame:
    """Hourly energy (kWh) and load period of the steel plant, indexed by hour start."""
    df = pd.read_csv(path or C.STEEL_FILE, encoding="utf-8-sig")
    end = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    end = end.where(~(end.dt.hour.eq(0) & end.dt.minute.eq(0)), end + pd.Timedelta(days=1))
    hour = (end - pd.Timedelta(minutes=15)).dt.floor("h")
    out = pd.DataFrame({
        C.TARGET_COL: df["Usage_kWh"].groupby(hour.values).sum(),
        # light / medium / maximum load period: a fixed time-of-day schedule in the dataset
        "load_period": df["Load_Type"].str.lower().groupby(hour.values).agg(lambda s: s.mode().iloc[0]),
    })
    out.index.name = "timestamp"
    return out


# --------------------------------------------------------------------------- #
# German price and carbon                                                      #
# --------------------------------------------------------------------------- #
def _get(endpoint: str, params: dict) -> dict:
    url = f"{C.ENERGY_CHARTS_API}/{endpoint}?" + "&".join(f"{k}={v}" for k, v in params.items())
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def germany_dir(year: int = C.REAL_YEAR):
    return C.GERMANY_DIR if year == C.REAL_YEAR else C.DATA_RAW / f"germany_{year}"


def fetch_germany(year: int = C.REAL_YEAR, force: bool = False) -> None:
    """Download a year of prices and generation mix, month by month, into the cache folder."""
    folder = germany_dir(year)
    folder.mkdir(parents=True, exist_ok=True)
    price_file, gen_file = folder / "day_ahead_price.csv", folder / "public_power.csv"
    zones = price_zones(year)

    if force or not price_file.exists():
        parts = []
        for zone, start, end in zones:
            d = _get("price", {"bzn": zone, "start": start, "end": end})
            parts.append(pd.DataFrame({"unix_seconds": d["unix_seconds"], "eur_mwh": d["price"], "zone": zone}))
        pd.concat(parts).to_csv(price_file, index=False)

    if force or not gen_file.exists():
        parts = []
        for m in range(1, 13):
            start = pd.Timestamp(year, m, 1)
            end = start + pd.offsets.MonthEnd(0)
            d = _get("public_power", {"country": "de", "start": start.date(), "end": end.date()})
            frame = pd.DataFrame({p["name"]: p["data"] for p in d["production_types"]})
            frame.insert(0, "unix_seconds", d["unix_seconds"])
            parts.append(frame)
        pd.concat(parts).drop_duplicates("unix_seconds").to_csv(gen_file, index=False)

    (folder / "SOURCE.txt").write_text(
        "Energy-Charts API (Fraunhofer ISE), https://api.energy-charts.info\n"
        "Data: Bundesnetzagentur | SMARD.de, licence CC BY 4.0\n"
        f"Day-ahead price: {', '.join(z for z, _, _ in zones)}; public net generation by fuel, Germany, {year}\n")


def _to_local_hour(unix_seconds: pd.Series) -> pd.Series:
    t = pd.to_datetime(unix_seconds, unit="s", utc=True).dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    return t.dt.floor("h")


def _on_year_grid(s: pd.Series, year: int) -> pd.Series:
    """Local wall-clock hours of the whole year. The repeated autumn hour is averaged;
    the missing spring hour is interpolated."""
    s = s.groupby(level=0).mean()
    grid = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    return s.reindex(grid).interpolate(limit_direction="both")


def germany_hourly(year: int = C.REAL_YEAR) -> pd.DataFrame:
    """Hourly price (USD/kWh) and carbon intensity (g CO2/kWh) on local German time."""
    fetch_germany(year)
    folder = germany_dir(year)
    pr = pd.read_csv(folder / "day_ahead_price.csv")
    price = pr.set_index(_to_local_hour(pr["unix_seconds"]))["eur_mwh"]
    price = _on_year_grid(price, year) / 1000 * C.EUR_TO_USD_BY_YEAR.get(year, C.EUR_TO_USD)

    gen = pd.read_csv(folder / "public_power.csv")
    fuels = [f for f in C.EMISSION_FACTORS if f in gen.columns]
    mw = gen[fuels].clip(lower=0).fillna(0)
    mw.index = _to_local_hour(gen["unix_seconds"])
    mw = mw.groupby(level=0).mean()                    # 15-min MW -> hourly MWh
    ef = pd.Series(C.EMISSION_FACTORS)[fuels]
    carbon = (mw * ef).sum(axis=1) / mw.sum(axis=1)
    renew = mw[[f for f in fuels if f in ("Biomass", "Geothermal", "Hydro Run-of-River", "Hydro water reservoir",
                                            "Wind onshore", "Wind offshore", "Solar")]].sum(axis=1) / mw.sum(axis=1)
    out = pd.DataFrame({"electricity_price_usd_kwh": price,
                        "carbon_intensity_gco2_kwh": _on_year_grid(carbon, year),
                        "renewable_share_pct": _on_year_grid(renew, year) * 100})
    out.index.name = "timestamp"
    return out


def export_market_signals(years=C.MARKET_SIGNAL_YEARS) -> pd.DataFrame:
    """One file of real hourly German price and carbon intensity for the given years, used to
    price data uploaded on the website (data/processed/market_signals_germany.csv)."""
    out = pd.concat([germany_hourly(y) for y in years]).reset_index()
    out.to_csv(C.MARKET_SIGNALS_FILE, index=False)
    return out


if __name__ == "__main__":
    g = germany_hourly()
    print(g.describe().round(3).to_string())
    print("negative-price hours:", int((g["electricity_price_usd_kwh"] < 0).sum()))
    s = load_steel_hourly()
    print(s[C.TARGET_COL].describe().round(1).to_string(), s["load_period"].value_counts().to_dict())
    print(np.isfinite(g.values).all())

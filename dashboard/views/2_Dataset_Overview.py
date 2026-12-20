import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from dashboard import common as D
from src.utils import config as C
from src.utils.sources import info

D.header("Dataset overview",
         "The data covers a full year with a real daily and weekly rhythm, a time-of-use price and a carbon "
         "intensity that moves through the day. These curves are what the optimizer works with.")

df = D.require(C.FINAL_DATASET, "python -m src.agents.data_agent", parse_dates=("timestamp",))
dq = D.require(C.DATA_QUALITY_FILE, "python -m src.agents.data_agent").set_index("metric")["value"]

SIM = " (simulated)" if info(df["data_source"].iloc[0])["simulated"] else ""
lo, hi = df["timestamp"].min().date(), df["timestamp"].max().date()
c1, c2 = st.columns([2, 3])
rng = c1.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
modes = c2.multiselect("Operating mode", sorted(df["production_mode"].unique()), default=sorted(df["production_mode"].unique()))
if isinstance(rng, tuple) and len(rng) == 2:
    d = df[(df["timestamp"].dt.date >= rng[0]) & (df["timestamp"].dt.date <= rng[1])]
else:
    d = df
d = d[d["production_mode"].isin(modes)]
if d.empty:
    st.info("No rows match this filter. Widen the date range or add a production mode.")
    st.stop()

D.readout([
    ("Rows", D.num(len(d)), f"of {D.num(int(dq['rows']))} hourly rows in total"),
    ("Date range", f"{d['timestamp'].min():%d %b} to {d['timestamp'].max():%d %b %Y}", ""),
    ("Average load", f"{d[C.TARGET_COL].mean():,.0f} kWh", "per hour"),
    ("Average carbon intensity", f"{d['carbon_intensity_gco2_kwh'].mean():,.0f} g", "CO2 per kWh"),
    ("Missing values", str(int(d.isna().sum().sum())), f"duplicate timestamps in file: {dq['duplicate_timestamps']}"),
])

daily = d.set_index("timestamp")[C.TARGET_COL].resample("D").mean().reset_index()
st.plotly_chart(D.line_chart(daily, "timestamp", {C.TARGET_COL: ("Daily average load", D.OPT)},
                             "Energy load over time (daily average)", "kWh per hour", 300), width="stretch")

hour = d.groupby(d["timestamp"].dt.hour)[[C.TARGET_COL, "electricity_price_usd_kwh", "carbon_intensity_gco2_kwh"]].mean()
dow = d.groupby(d["timestamp"].dt.dayofweek)[C.TARGET_COL].mean()
names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
a, b = st.columns(2)
a.plotly_chart(D.bar_chart(hour.index, hour[C.TARGET_COL], "Average load by hour of day", D.OPT, "kWh per hour"), width="stretch")
b.plotly_chart(D.bar_chart([names[i] for i in dow.index], dow.values, "Average load by day of week", D.OPT, "kWh per hour"), width="stretch")
a, b = st.columns(2)
a.plotly_chart(D.line_chart(hour.reset_index(names="hour"), "hour", {"electricity_price_usd_kwh": ("Price", D.INK)},
                            f"Electricity price by hour{SIM}", "$ per kWh", 280), width="stretch")
b.plotly_chart(D.line_chart(hour.reset_index(names="hour"), "hour", {"carbon_intensity_gco2_kwh": ("Carbon intensity", D.CARBON)},
                            f"Grid carbon intensity by hour{SIM}", "g CO2 per kWh", 280), width="stretch")

st.subheader("Rows")
n = st.slider("Rows to preview", 5, 100, 10, step=5)
st.dataframe(d.head(n), hide_index=True, width="stretch")

st.subheader("Missing values by column")
miss = d.isna().sum().rename("missing").reset_index().rename(columns={"index": "column"})
st.dataframe(miss, hide_index=True, width="stretch", height=220)

with st.expander("Which columns are real, generated or simulated"):
    dd = D.require(C.DATA_DICTIONARY_FILE, "python -m src.agents.data_agent")
    st.dataframe(dd, hide_index=True, width="stretch")

D.source(C.FINAL_DATASET, C.DATA_QUALITY_FILE, C.DATA_DICTIONARY_FILE)

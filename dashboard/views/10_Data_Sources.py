import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.utils import config as C
from src.utils.sources import info

D.header("Data: sources and processing",
         "Where every number comes from, what is real and what is derived, how the sources are cleaned and lined up, "
         "and the checks the data passes.")

df = D.require(C.FINAL_DATASET, "python run_pipeline.py", parse_dates=("timestamp",))
dq = D.require(C.DATA_QUALITY_FILE, "python run_pipeline.py").set_index("metric")["value"]
dd = D.require(C.DATA_DICTIONARY_FILE, "python run_pipeline.py")
source = df["data_source"].iloc[0]
src = info(source)
row = df.iloc[0]

D.readout([
    ("Data source", src["label"], src["short"]),
    ("Hourly rows", D.num(int(dq["rows"])), f"{dq['start'][:10]} to {dq['end'][:10]}"),
    ("Missing values", dq["missing_values"], f"duplicate timestamps: {dq['duplicate_timestamps']}"),
    ("Average load", f"{float(dq['avg_energy_load_kwh']):,.1f} kWh", "per hour"),
    ("Average price", f"${float(dq['avg_price_usd_kwh']):.4f}", "per kWh"),
    ("Average carbon intensity", f"{float(dq['avg_carbon_intensity_gco2_kwh']):,.0f} g", "CO2 per kWh"),
])
D.note(f"<b>In short.</b> {src['about']}")

# ---- what is real and what is not ----------------------------------------------------
st.subheader("What is real, what is derived")
kind = dd.copy()
kind["group"] = kind["type"].str.split(" ").str[0].str.capitalize()
counts = kind[kind["group"].isin(["Real", "Derived", "Simulated"])].groupby("group")["column"].apply(lambda s: ", ".join(s))
for g in ("Real", "Derived", "Simulated"):
    if g in counts:
        st.markdown(f"**{g}:** {counts[g]}")
st.caption("'Derived' means calculated from the real load by a rule written for this project (for example, the peak cap is "
           "the 98th percentile of load). 'Simulated' means produced by a formula with random variation.")

if source == "steel_germany_2018":
    # ---- source 1 --------------------------------------------------------------------
    st.subheader("Source 1: the steel plant's energy use")
    st.markdown("""
* **What it is.** Measured electricity use of a steel plant in South Korea, every 15 minutes for all of 2018
  (35,040 readings). Published as dataset 851, *Steel Industry Energy Consumption*, in the UCI Machine Learning
  Repository ([link](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption)), licence CC BY 4.0.
* **Columns used.** `Usage_kWh` (energy in each 15 minutes) and `Load_Type` (light / medium / maximum load period).
  The dataset also has reactive power, power factor and a CO2 column, which are not used.
* **Processing** (code: `load_steel_hourly` in `src/agents/real_data.py`):
    1. Readings are stamped at the *end* of each 15-minute interval. The `00:00` reading carries the date of the day it
       closes, so it is moved to the next day (it is really 24:00).
    2. Each reading is assigned to the hour it falls in, and the four readings of each hour are **added up** to give
       kWh per hour. Result: 8,760 hours, no gaps, no duplicates.
    3. `Load_Type` is a fixed time-of-day schedule (night hours are always 'light', for example), so it is known in
       advance. It becomes the plant's **operating mode** and a forecasting input.
* The load keeps its real size; nothing is rescaled.
""")

    # ---- source 2 --------------------------------------------------------------------
    st.subheader("Source 2: German electricity prices, 2018")
    st.markdown(f"""
* **What it is.** The hourly **day-ahead market price** for Germany in 2018 (EPEX spot), bidding zone DE-AT-LU until
  30 September and DE-LU from 1 October, when the zone was split.
* **Where from.** The Energy-Charts API of Fraunhofer ISE (`{C.ENERGY_CHARTS_API}`), which republishes data from the
  German regulator's SMARD platform (Bundesnetzagentur), licence CC BY 4.0. Downloaded once and kept in
  `data/raw/germany_2018/`, so the project runs offline.
* **Processing.** EUR per MWh is converted to USD per kWh at **{C.EUR_TO_USD} USD/EUR** (the ECB's 2018 average rate).
* **Important.** This is the **wholesale energy price only**. A real industrial bill also has network charges, levies
  and taxes, which are not included, so savings in percent are larger than they would be on a full bill.
  Real prices can be **negative** (when wind and solar exceed demand); the year has
  {int((df['electricity_price_usd_kwh'] < 0).sum())} such hours, and the optimizer handles them.
""")

    # ---- source 3 --------------------------------------------------------------------
    st.subheader("Source 3: German grid carbon intensity, 2018")
    st.markdown("""
* **What it is.** How much CO2 is caused per kWh of grid electricity in each hour, calculated from the real
  generation mix: how many MW each fuel type produced, every 15 minutes, across Germany (same source and licence).
* **Calculation** (code: `germany_hourly` in `src/agents/real_data.py`):
""")
    st.latex(r"\text{carbon intensity}_h \;=\; \frac{\sum_{\text{fuel } f} \text{generation}_{f,h} \times EF_f}{\sum_{\text{fuel } f} \text{generation}_{f,h}}")
    ef = pd.DataFrame({"Fuel": list(C.EMISSION_FACTORS), "Emission factor (g CO2 per kWh)": list(C.EMISSION_FACTORS.values())})
    st.dataframe(ef, hide_index=True, width="stretch", height=300)
    st.caption("Life-cycle median factors from IPCC AR5 (WGIII, Annex III). Where AR5 gives no figure the project assumes: lignite "
               "and coal-derived gas at the coal value, oil 650, waste and 'others' 700. Pumped-storage output is left out because it "
               "is stored energy that was already counted when generated. Using the coal value for lignite understates lignite's "
               "direct emissions.")

    st.subheader("How the three sources are lined up")
    st.markdown("""
* All German data comes with UTC timestamps. It is converted to **German local time** and averaged to whole hours.
* Each hour of the plant's local day is paired with the **same local hour** on the same date in Germany: the plant is
  modelled **as if it bought its power in the German market**. The two countries differ, which is stated wherever the
  results are shown.
* Germany changes its clocks twice a year. The missing spring hour is filled by interpolation and the repeated autumn
  hour is averaged, so every hour of the year has exactly one value.
""")
else:
    st.subheader("Source")
    st.markdown(src["provenance"].capitalize() + ".")

# ---- derived parts ------------------------------------------------------------------
st.subheader("Derived from the load: process split and operating limits")
st.markdown(f"""
* **Continuous and batch load.** The steady part is 65% of the average load over the last 24 hours (past hours only);
  the pulsed part is whatever is above it. They always add up to the total. They let the forecast try a
  'process-aware' recipe (see Methods and logic).
* **Equipment-load percentages** and the **batch-active flag** are rescalings of these parts, kept for display only;
  they are never used as forecasting inputs because they describe the current hour.
""")
limits = pd.DataFrame([
    ("Minimum operating load", "0.9 x the 1st percentile of hourly load", f"{row['min_load_kwh']:,.1f} kWh"),
    ("Peak demand cap", "the 98th percentile of hourly load", f"{row['peak_cap_kwh']:,.1f} kWh"),
    ("Maximum operating load", "1.15 x the peak cap", f"{row['max_load_kwh']:,.1f} kWh"),
    ("Ramp limit", "1.05 x the largest hour-to-hour change seen", f"{row['ramp_limit_kwh']:,.1f} kWh per hour"),
    ("Shiftable share", "fixed share of each hour's load that may move", f"{C.SHIFT_FRACTION:.0%}"),
    ("Daily energy band", "the day's total energy may change by at most", f"plus or minus {C.ENERGY_TOLERANCE:.0%}"),
], columns=["Limit", "Rule", "Value in this data"])
st.dataframe(limits, hide_index=True, width="stretch")
D.note("These limits are <b>assumptions derived from the data</b>, not values supplied by the plant. A real site would replace "
       "them with its engineering limits and its actual flexible load.")

# ---- dictionary, quality, files ----------------------------------------------------
st.subheader("Data dictionary: every column")
st.dataframe(dd.rename(columns={"column": "Column", "type": "Type", "description": "Meaning"}),
             hide_index=True, width="stretch", height=560)

st.subheader("Quality checks")
st.dataframe(dq.reset_index().rename(columns={"metric": "Check", "value": "Result"}), hide_index=True, width="stretch")
st.caption("The automated tests also confirm that timestamps are in order with no duplicates, nothing is missing, load is always "
           "positive, and continuous plus batch load equals total load.")

st.subheader("Data files")
files = pd.DataFrame([
    ("data/raw/steel/Steel_industry_data.csv", "Original steel-plant readings (15-minute)", "downloaded, unchanged"),
    ("data/raw/germany_2018/day_ahead_price.csv", "German day-ahead prices, 2018", "downloaded, unchanged"),
    ("data/raw/germany_2018/public_power.csv", "German generation by fuel, 2018 (15-minute)", "downloaded, unchanged"),
    ("data/raw/germany_2019/", "German day-ahead prices and generation by fuel, 2019", "downloaded, unchanged"),
    ("data/processed/final_energy_process_dataset.csv", "The clean hourly table every other step uses", "Data Agent"),
    ("data/processed/market_signals_germany.csv", "Hourly German price and carbon intensity, 2018-2019, for pricing other plants' data", "Data Agent"),
    ("data/samples/", "Hourly sample data: ten South Korean factories (2019) and the main steel plant", "scripts/build_samples.py"),
    ("data/processed/model_features.csv", "Forecasting inputs", "Feature Agent"),
    ("data/simulated/simulated_signals.csv", "The derived (non-measured) columns on their own", "Data Agent"),
    ("outputs/metrics/data_dictionary.csv", "The dictionary above", "Data Agent"),
    ("outputs/metrics/data_quality_summary.csv", "The quality checks above", "Data Agent"),
], columns=["File", "Content", "Made by"])
st.dataframe(files, hide_index=True, width="stretch")
st.markdown("See **Dataset overview** for charts of the load, price and carbon intensity.")
D.source(C.FINAL_DATASET, C.DATA_DICTIONARY_FILE, C.DATA_QUALITY_FILE)

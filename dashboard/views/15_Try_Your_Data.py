import hashlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from src.agents import custom_data as CD
from src.utils import config as C

D.header("Try it on any plant's data",
         "Run the whole system on another plant's electricity data: pick one of the real factory datasets below or upload "
         "your own file. The same steps run as for the main study: clean, forecast tomorrow, plan, apply the plan to the "
         "real day, check every limit, and count the savings. Nothing you upload is stored or logged.")

SAMPLES = {
    "Cement plant 1 (South Korea, 2019)": "korea_factories_2019/Cement_1.csv",
    "Cement plant 2 (South Korea, 2019)": "korea_factories_2019/Cement_2.csv",
    "Forging plant 1 (South Korea, 2019)": "korea_factories_2019/Forge_1.csv",
    "Forging plant 2 (South Korea, 2019)": "korea_factories_2019/Forge_2.csv",
    "Metal plant 1 (South Korea, 2019)": "korea_factories_2019/Metal_1.csv",
    "Metal plant 2 (South Korea, 2019)": "korea_factories_2019/Metal_2.csv",
    "Metal plant 3 (South Korea, 2019)": "korea_factories_2019/Metal_3.csv",
    "Paper mill (South Korea, 2019)": "korea_factories_2019/Paper.csv",
    "Steel plant 1 (South Korea, 2019)": "korea_factories_2019/Steel_1.csv",
    "Steel plant 2 (South Korea, 2019)": "korea_factories_2019/Steel_2.csv",
    "Steel plant of the main study (South Korea, 2018)": "steel_plant_2018.csv",
}


def _read(data: bytes, nrows: int | None = None) -> pd.DataFrame:
    """Comma-separated by default; files saved with semicolons (common in European Excel) are read too."""
    df = pd.read_csv(io.BytesIO(data), nrows=nrows)
    if df.shape[1] == 1 and ";" in str(df.columns[0]):
        df = pd.read_csv(io.BytesIO(data), nrows=nrows, sep=";")
    return df


@st.cache_data(show_spinner=False, max_entries=16)
def _run(data: bytes, name: str, time_col: str, load_col: str, unit: str, price_col: str | None, carbon_col: str | None):
    return CD.run(CD.to_hourly(_read(data), time_col, load_col, unit, price_col, carbon_col), name)


@st.cache_data(show_spinner=False)
def _template(kind: str) -> bytes:
    """Example files built from a real sample plant, so they run as they are."""
    base = pd.read_csv(C.SAMPLES_DIR / SAMPLES["Cement plant 1 (South Korea, 2019)"], parse_dates=["timestamp"]).head(24 * 56)
    if kind == "hourly_kwh":
        out = base.rename(columns={"load_kwh": "energy_kwh"})
        out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    elif kind == "15min_kw":
        q = base.set_index("timestamp")["load_kwh"].resample("15min").ffill()
        q = q.reindex(pd.date_range(q.index.min(), q.index.max() + pd.Timedelta(minutes=45), freq="15min")).ffill()
        out = pd.DataFrame({"timestamp": q.index.strftime("%d/%m/%Y %H:%M"), "power_kw": q.values.round(2)})
    else:   # with own price and carbon columns
        out = base.rename(columns={"load_kwh": "energy_kwh"})
        h = out["timestamp"].dt.hour
        out["price_usd_per_kwh"] = (0.08 + 0.06 * ((h >= 8) & (h < 20))).round(3)
        out["carbon_g_per_kwh"] = (380 + 120 * ((h >= 17) & (h < 22)) - 90 * ((h >= 10) & (h < 15))).astype(int)
        out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    return out.to_csv(index=False).encode()


# ---- how the file should look -------------------------------------------------------------------
def csv_guide(expanded: bool) -> None:
    with st.expander("How your CSV file should look (format, examples and templates)", expanded=expanded):
        st.markdown(f"""
**In short:** one row per meter reading, one column with the date and time, one column with how much electricity was
used. At least **{CD.MIN_DAYS} whole days** (6 weeks); a few months to a year gives a better forecast.
""")
        st.markdown("**Columns**")
        st.dataframe(pd.DataFrame([
            ("Date and time", "Required", "Any name, e.g. timestamp, date, datetime",
             "2023-01-31 14:00  ·  31/01/2023 14:00  ·  01/31/2023 2:00 PM  ·  2023-01-31T14:00:00",
             "Start of each reading's interval. Time zones are ignored (local time is assumed)."),
            ("Electricity use", "Required", "Any name, e.g. load_kw, kwh, usage",
             "412.5  (numbers only, dot as decimal point, no units or thousands separators)",
             "Either power in kW or energy in kWh per reading; you choose which after uploading."),
            ("Price", "Optional", "Any name",
             "0.124", "US dollars per kWh, for each reading. If missing, real German market prices are used."),
            ("Carbon intensity", "Optional", "Any name",
             "385", "Grams of CO2 per kWh from the grid. If missing, real German grid values are used."),
            ("Anything else", "Ignored", "-", "-", "Extra columns do no harm; only the columns you pick are read."),
        ], columns=["Column", "Needed?", "Column name", "Example values", "Notes"]), hide_index=True, width="stretch")

        st.markdown("""
**Rules**
* **File type:** `.csv`, comma-separated (semicolon-separated also works). The first row must be the column names.
  From Excel: *File → Save As → CSV (comma delimited)*.
* **Reading interval:** every hour or more often (1, 5, 15 or 30 minutes). Readings are combined into hours: kW values are
  **averaged**, kWh values are **added up**.
* **kW or kWh?** A meter that shows the *rate* of use (power) is kW. A meter that shows how much was used *since the
  last reading* is kWh. For hourly readings both give the same number.
* **Length:** at least 6 weeks of whole days. The last 20% of the timeline is used as test days.
* **Gaps:** short gaps (up to 6 hours) are filled from the previous reading, longer ones (up to a day) by drawing a
  straight line, and anything longer from the usual value for that weekday and hour. Days that are not complete after
  this are dropped.
* **Odd values:** negative readings are set to 0; extreme spikes (above average + 6 standard deviations) are capped.
* **Privacy:** the file stays in memory for this session only; nothing is saved or written to the audit log.
""")
        st.markdown("**Three layouts that work**")
        e1, e2, e3 = st.columns(3)
        e1.markdown("*Hourly energy (kWh)*")
        e1.code("timestamp,energy_kwh\n2019-03-01 00:00,1160.69\n2019-03-01 01:00,1158.08\n2019-03-01 02:00,1159.20\n...",
                language="text")
        e1.download_button("Download template (8 weeks)", _template("hourly_kwh"), "template_hourly_kwh.csv", "text/csv",
                           key="t1")
        e2.markdown("*15-minute power (kW), day-first dates*")
        e2.code("timestamp,power_kw\n01/03/2019 00:00,1160.69\n01/03/2019 00:15,1160.69\n01/03/2019 00:30,1160.69\n...",
                language="text")
        e2.download_button("Download template (8 weeks)", _template("15min_kw"), "template_15min_kw.csv", "text/csv",
                           key="t2")
        e3.markdown("*With your own price and carbon*")
        e3.code("timestamp,energy_kwh,price_usd_per_kwh,carbon_g_per_kwh\n2019-03-01 00:00,1160.69,0.08,380\n"
                "2019-03-01 01:00,1158.08,0.08,380\n...", language="text")
        e3.download_button("Download template (8 weeks)", _template("own_signals"), "template_own_price_carbon.csv",
                           "text/csv", key="t3")
        st.caption("The templates are 8 weeks of a real cement plant's load (Cement plant 1 below), so you can upload one "
                   "straight back to see the page work. In the third template the price and carbon values are made-up "
                   "day/night tariffs, only to show the layout.")

        st.markdown("""
**What happens after you press Run** (the same steps as the main study, all in memory)
1. **Read and combine into hours**, using the columns and unit you chose.
2. **Clean:** fill gaps, fix odd values, keep whole days only.
3. **Attach price and carbon intensity:** your columns, or German market data for the same dates (2018-2019), or the
   German average for the same month, weekday/weekend and hour for other years.
4. **Derive the plant's limits from its own data:** minimum load (90% of the 1st percentile), peak cap (98th percentile),
   maximum load (115% of the peak cap), ramp limit (largest hour-to-hour change seen, +5%), and up to
   {:.0%} of each hour's load as movable. Shutdown days are found automatically (a non-Sunday using under 40% of a normal
   weekday's energy).
5. **Forecast:** an XGBoost model is trained on the first 80% of the days, then predicts each test hour from information
   at least 24 hours old.
6. **Plan, then measure:** for every test day, a plan is made on the forecast, applied to what really happened with the
   on-the-day correction, checked against all seven limits and costed.
""".format(C.SHIFT_FRACTION))

        st.markdown("**Common messages and how to fix them**")
        st.dataframe(pd.DataFrame([
            ("'could not be read as dates and times'", "The wrong column was picked as date/time, or the dates are text "
             "like 'Mon 3rd'.", "Pick the right column; save the dates as e.g. 2023-01-31 14:00."),
            ("'has too few numeric values'", "The electricity column contains text, units ('412 kW') or commas as "
             "decimal points.", "Keep only numbers, with a dot as decimal point."),
            ("'At least 42 whole days are needed'", "The file is too short, or has big gaps.", "Upload a longer period."),
            ("'could not be read as CSV'", "The file is an Excel workbook (.xlsx) renamed to .csv.",
             "Open it in Excel and use Save As → CSV."),
            ("Very low or negative R²", "The plant's load is almost flat, so there is little pattern to explain.",
             "Read WAPE instead; for flat loads it is the meaningful measure."),
        ], columns=["Message", "Usual cause", "Fix"]), hide_index=True, width="stretch")


# ---- choose data ----------------------------------------------------------------------------
mode = st.radio("Data", ["Real factory datasets", "Upload a CSV file"], horizontal=True)
csv_guide(expanded=mode == "Upload a CSV file")
if mode == "Real factory datasets":
    name = st.selectbox("Plant", list(SAMPLES))
    path = C.SAMPLES_DIR / SAMPLES[name]
    if not path.exists():
        st.warning("The sample files are missing. Run `python scripts/build_samples.py` first.")
        st.stop()
    data, time_col, load_col, unit, price_col, carbon_col = path.read_bytes(), "timestamp", "load_kwh", "kW", None, None
    st.caption("Ten factories: J. Kim et al., Scientific Data 9, 227 (2022), figshare doi:10.6084/m9.figshare.14822256, "
               "CC BY 4.0; one-minute readings averaged to hours. Main-study steel plant: UCI dataset 851, CC BY 4.0.")
    st.download_button(f"Download this plant's file ({len(data) / 1e3:,.0f} kB) to see the format", data,
                       Path(SAMPLES[name]).name, "text/csv")
else:
    up = st.file_uploader("CSV file", type=["csv"])
    if up is None:
        st.stop()
    data = up.getvalue()
    try:
        head = _read(data, nrows=200)
    except Exception:
        st.error("This file could not be read as CSV. Save it as comma-separated values and try again.")
        st.stop()
    st.dataframe(head.head(5), hide_index=True, width="stretch")
    cols = list(head.columns)
    if len(cols) < 2:
        st.error("The file needs at least two columns: a date/time column and an electricity-use column.")
        st.stop()
    c1, c2, c3 = st.columns(3)
    guess_t = next((c for c in cols if any(k in c.lower() for k in ("time", "date"))), cols[0])
    time_col = c1.selectbox("Date and time column", cols, index=cols.index(guess_t))
    others = [c for c in cols if c != time_col]
    load_col = c2.selectbox("Electricity-use column", others)
    unit = c3.radio("Values are", ["kW", "kWh"], horizontal=True,
                    help="kW: power readings (averaged over each hour). kWh: energy used in each reading's interval (added up per hour).")
    c4, c5 = st.columns(2)
    none = "(not in the file)"
    price_col = c4.selectbox("Price column (USD per kWh)", [none] + others)
    carbon_col = c5.selectbox("Carbon-intensity column (g CO2 per kWh)", [none] + others)
    price_col, carbon_col = (None if price_col == none else price_col), (None if carbon_col == none else carbon_col)
    name = up.name

if not st.button("Run the system on this data", type="primary"):
    if "custom" not in st.session_state or st.session_state["custom_key"] != hashlib.sha1(data).hexdigest() + name:
        st.stop()

try:
    with st.spinner("Cleaning, forecasting, planning and checking every test day"):
        res = _run(data, name, time_col, load_col, unit, price_col, carbon_col)
except CD.DataProblem as e:
    st.error(f"This data cannot be used yet: {e}")
    st.stop()
except Exception as e:      # anything unexpected is explained instead of crashing the page
    st.error(f"Something in this file could not be processed ({type(e).__name__}). Check that the columns chosen "
             "are a date/time column and a numeric electricity-use column.")
    st.stop()
st.session_state["custom"], st.session_state["custom_key"] = True, hashlib.sha1(data).hexdigest() + name

rep, fc, s, ds = res["report"], res["forecast"], res["summary"], res["dataset"]

# ---- 1. the data ------------------------------------------------------------------------------
st.subheader(f"1. The data: {res['name']}")
D.readout([
    ("Days used", str(rep["days_used"]), f"{rep['first_day']} to {rep['last_day']}"),
    ("Average load", f"{ds[C.TARGET_COL].mean():,.0f} kWh", "per hour"),
    ("Gaps filled", str(rep["missing_hours"]), "missing hours, filled from neighbours"),
    ("Planned shutdown days", str(int(ds["planned_shutdown"].sum() / 24)), "found by the production-calendar rule"),
])
st.caption(f"Price and carbon intensity: {res['signal_source']}.")
daily = ds.groupby(ds["timestamp"].dt.date)[C.TARGET_COL].sum().reset_index()
daily.columns = ["day", "kWh"]
st.plotly_chart(D.line_chart(daily, "day", {"kWh": ("Energy per day", D.OPT)}, "Energy used per day", "kWh per day", 280),
                width="stretch")

# ---- 2. the forecast --------------------------------------------------------------------------
st.subheader("2. Forecasting tomorrow")
h, n, dd = fc["hourly"], fc["naive_hourly"], fc["daily"]
D.readout([
    ("Hourly error (WAPE)", f"{h['WAPE_pct']:.0f}%", f"simple rule 'same hour last week': {n['WAPE_pct']:.0f}%"),
    ("Average miss per hour", f"{h['MAE']:,.1f} kWh", ""),
    ("Daily-energy error", f"{dd['WAPE_pct']:.0f}%", "miss on each day's total"),
    ("Variation explained (R2)", f"{h['R2']:.2f}", "see the note below"),
])
st.caption(f"Trained on the first {fc['train_hours']:,} hours, scored on the last {fc['test_hours']:,} hours, which the model "
           "never saw. R2 compares the forecast with simply guessing the average; for plants whose load is almost flat it can be "
           "low or even negative while the error itself is small, so WAPE is the measure to read here.")
pr = res["predictions"]
first = pr[pr["timestamp"] < pr["timestamp"].min() + pd.Timedelta(days=14)]
st.plotly_chart(D.line_chart(first, "timestamp", {"actual": ("Actual", D.INK), "pred_xgboost": ("Forecast", D.OPT)},
                             "Actual and forecast load, first 14 test days", "kWh per hour", 320), width="stretch")

# ---- 3. plan, then measure -----------------------------------------------------------------------
st.subheader("3. Plan on the forecast, then measure on the real day")
D.readout([
    ("Real saving", f"{s['real_saving_pct']:.1f}%", f"${s['real_saving_usd_per_day']:,.2f} a day"),
    ("CO2 avoided", f"{s['real_co2_reduction_pct']:.1f}%", f"{s['real_co2_avoided_kg_per_day']:,.1f} kg a day"),
    ("Share of the ideal kept", f"{s['share_of_ideal_kept_pct']:.0f}%", f"ideal {s['ideal_saving_pct']:.1f}% if tomorrow were known"),
    ("Days that saved money", f"{s['days_with_real_saving_pct']:.0f}%", f"of {s['days_tested']} test days"),
    ("Days inside every limit", f"{s['days_limits_ok_pct']:.0f}%", "checked by the safety agent"),
])
dl = res["days"]
pick = st.selectbox("Look at one test day", dl["date"].tolist(), format_func=lambda d: f"{d}  ({pd.Timestamp(d):%a})")
x = CD.demo_day(res, pick)
hours = pd.to_datetime(x["actual"]["timestamp"]).dt.hour
fig = go.Figure()
fig.add_trace(go.Scatter(x=hours, y=x["forecast"]["baseline_kwh"], name="Forecast", mode="lines",
                         line=dict(color=D.STEEL, width=2, dash="dot", shape="hvh")))
fig.add_trace(go.Scatter(x=hours, y=x["actual"]["baseline_kwh"], name="What really happened", mode="lines",
                         line=dict(color=D.INK, width=2.4, shape="hvh")))
fig.add_trace(go.Scatter(x=hours, y=x["real"]["optimized_kwh"], name="Real day with the plan applied", mode="lines",
                         line=dict(color=D.OPT, width=3, shape="hvh")))
fig.update_layout(title=f"{pick}", yaxis_title="kWh per hour", xaxis_title="Hour of day")
fig.update_xaxes(dtick=2)
st.plotly_chart(D.style(fig, 380), width="stretch")
with st.expander("Every test day"):
    t = dl[["date", "ideal_saving_usd", "promised_saving_usd", "real_saving_usd", "real_co2_avoided_kg", "real_limits_ok"]].copy()
    t.columns = ["Day", "Ideal $", "Promised $", "Real $", "Real kg CO2", "All limits held"]
    st.dataframe(t.style.format({"Ideal $": "{:.2f}", "Promised $": "{:.2f}", "Real $": "{:.2f}", "Real kg CO2": "{:.1f}"}),
                 hide_index=True, width="stretch", height=320)

D.note("<b>What is assumed for another plant.</b> The operating limits are derived from the plant's own data with the same "
       f"rules as the main study, {C.SHIFT_FRACTION:.0%} of each hour's load is treated as movable, and the day's energy may "
       f"change by at most {C.ENERGY_TOLERANCE:.0%}. Shutdown days are recognised from the data itself. With the plant's real "
       "limits, flexible loads and tariff, the same steps would give a site-specific answer.")

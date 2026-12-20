"""Follow one day, and one hour, through all nine agents with the real numbers at every step."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from src.agents import carbon_agent as CA
from src.agents import constraint_agent as CK
from src.agents import feature_agent as FE
from src.agents import optimization_agent as O
from src.utils import config as C

D.header("Follow one day through the system",
         "The whole system, step by step, on one real day and one real hour: the raw meter readings, the cleaned data, "
         "the inputs the model sees, the forecast, the plan, the safety check, the dollars and CO2, the audit record, "
         "and finally what happened on the real day. Every number is computed live from the project's files.")

ds = D.require(C.FINAL_DATASET, "python run_pipeline.py", parse_dates=("timestamp",))
pred = D.require(C.TEST_PREDICTIONS_FILE, "python run_pipeline.py", parse_dates=("timestamp",))
card = D.load_json(C.MODEL_CARD_FILE)
summary = D.load_json(C.RUN_SUMMARY_FILE)


@st.cache_data(show_spinner=False)
def _features(mtime: float):
    return FE.make_features(ds)


@st.cache_data(show_spinner=False)
def _frame(mtime: float):
    return O.load_test_frame()


feat, sets = _features(C.FINAL_DATASET.stat().st_mtime)
frame = _frame(C.TEST_PREDICTIONS_FILE.stat().st_mtime)
days = [str(d) for d in O.available_days(frame)]
demo = summary.get("demo_date", days[0])
c1, c2 = st.columns([3, 2])
day = c1.selectbox("Day (from the test period, which the model never saw)", days,
                   index=days.index(demo) if demo in days else 0, format_func=lambda d: f"{d}  ({pd.Timestamp(d):%A})")
hour = c2.slider("Hour to follow in detail", 0, 23, 18, format="%d:00")
ts = pd.Timestamp(day) + pd.Timedelta(hours=hour)
row = ds[ds["timestamp"] == ts].iloc[0]
st.caption(f"The pipeline's own demonstration day is {demo}, the median test day by saving (not the best one).")

# ---- 1. raw readings ----------------------------------------------------------------------------
st.subheader("Step 1 · Data agent: from meter readings to one clean hour")
if C.STEEL_FILE.exists() and row["data_source"] == "steel_germany_2018":
    raw = pd.read_csv(C.STEEL_FILE, encoding="utf-8-sig", usecols=["date", "Usage_kWh", "Load_Type"])
    end = pd.to_datetime(raw["date"], format="%d/%m/%Y %H:%M")
    end = end.where(~(end.dt.hour.eq(0) & end.dt.minute.eq(0)), end + pd.Timedelta(days=1))
    r = raw[((end - pd.Timedelta(minutes=15)).dt.floor("h")) == ts]
    st.markdown(f"The steel plant's meter records energy every 15 minutes. Each reading is stamped at the **end** of its "
                f"15 minutes, so the four readings below make up the hour starting {ts:%H:%M}:")
    st.dataframe(r.rename(columns={"date": "Reading time (end of interval)", "Usage_kWh": "kWh in 15 minutes",
                                   "Load_Type": "Load period"}), hide_index=True, width="stretch")
    st.markdown(f"Added up: {' + '.join(f'{v:g}' for v in r['Usage_kWh'])} = **{r['Usage_kWh'].sum():.2f} kWh** for the hour.")
else:
    st.markdown("The raw 15-minute file is not included in the online version (to keep it small); the four 15-minute "
                "readings of each hour are added up to give the hourly energy below.")
st.markdown(f"""
The data agent then attaches the German market data for the same local hour and derives the operating limits from the
whole year of load. The resulting row for **{ts:%Y-%m-%d %H:00}**:
""")
st.dataframe(pd.DataFrame([
    ("Energy used", f"{row[C.TARGET_COL]:.2f} kWh", "sum of the four readings"),
    ("Load period", row["production_mode"].replace("_", " "), "light / medium / maximum, from the dataset's tariff schedule"),
    ("Electricity price", f"${row['electricity_price_usd_kwh']:.4f} per kWh", "German day-ahead price, EUR converted at the 2018 average rate"),
    ("Carbon intensity", f"{row['carbon_intensity_gco2_kwh']:.0f} g CO2 per kWh", "German generation mix x IPCC life-cycle factors"),
    ("Planned shutdown day", "yes" if row.get("planned_shutdown", 0) else "no", "reconstructed production calendar"),
    ("Minimum load", f"{row['min_load_kwh']:.1f} kWh", "90% of the lowest 1% of hours"),
    ("Peak cap", f"{row['peak_cap_kwh']:.1f} kWh", "98th percentile of the year"),
    ("Maximum load", f"{row['max_load_kwh']:.1f} kWh", "115% of the peak cap"),
    ("Ramp limit", f"{row['ramp_limit_kwh']:.1f} kWh per hour", "largest hour-to-hour change in the year, +5%"),
    ("Movable this hour", f"{row['shiftable_load_kwh']:.1f} kWh", f"{C.SHIFT_FRACTION:.0%} of the hour's load"),
], columns=["Value", "This hour", "Where it comes from"]), hide_index=True, width="stretch")

# ---- 2. features -----------------------------------------------------------------------------------
st.subheader("Step 2 · Feature agent: what the model is shown")
set_name = card.get("primary_feature_set", "uniform_calendar")
fr = feat[feat["timestamp"] == ts]
MEANING = {
    "hour_sin": "hour of day, as a point on a circle (so 23:00 sits next to 00:00)", "hour_cos": "hour of day (second coordinate)",
    "dow_sin": "day of week, on a circle", "dow_cos": "day of week (second coordinate)",
    "month_sin": "month, on a circle", "month_cos": "month (second coordinate)", "is_weekend": "1 on Saturday and Sunday",
    "lag_24": "load at the same hour yesterday", "lag_48": "load at the same hour two days ago",
    "lag_168": "load at the same hour one week ago", "roll_mean_24": "average load over the 24 hours up to yesterday this hour",
    "roll_mean_168": "average load over the week up to yesterday this hour",
    "planned_shutdown": "1 if tomorrow is a planned shutdown day (known a day ahead)",
    "shutdown_yesterday": "1 if the day before was a shutdown day",
}
if fr.empty:
    st.info("This hour has no feature row (the first week of the year has no history).")
else:
    fv = fr.iloc[0]
    rows = [(c, f"{fv[c]:.3f}" if abs(fv[c]) < 10 else f"{fv[c]:.1f}",
             MEANING.get(c, f"1 if the hour is in the '{c[5:].replace('_', ' ')}' load period" if c.startswith("mode_") else ""))
            for c in sets[set_name]]
    st.markdown(f"The selected input set is **{set_name}** ({len(sets[set_name])} inputs). Every load value is at least "
                "24 hours old, so the same numbers would really be available the day before:")
    st.dataframe(pd.DataFrame(rows, columns=["Input", "Value for this hour", "Meaning"]), hide_index=True, width="stretch")

# ---- 3. forecast -----------------------------------------------------------------------------------
st.subheader("Step 3 · Forecasting agent: tomorrow's load")
pday = pred[pred["timestamp"].dt.date == pd.Timestamp(day).date()]
ph = pday[pday["timestamp"] == ts].iloc[0]
miss = ph["actual"] - ph["pred_xgboost"]
st.markdown(f"""
The XGBoost model ({card.get('xgboost_candidate', 'standard')} setting, trained on
{'the logarithm of the load' if card.get('log_target') else 'the load'}) turns the inputs above into a prediction.
For {ts:%H:00} it predicted **{ph['pred_xgboost']:.1f} kWh**; the plant really used **{ph['actual']:.1f} kWh**, a miss
of **{miss:+.1f} kWh** ({abs(miss) / max(ph['actual'], 1e-9) * 100:.0f}% of the hour). For the whole day: forecast
{pday['pred_xgboost'].sum():,.0f} kWh, actual {pday['actual'].sum():,.0f} kWh
({(pday['pred_xgboost'].sum() - pday['actual'].sum()) / pday['actual'].sum() * 100:+.0f}%).
""")
fig = go.Figure()
fig.add_trace(go.Scatter(x=pday["timestamp"].dt.hour, y=pday["actual"], name="Actual", line=dict(color=D.INK, width=2.4)))
fig.add_trace(go.Scatter(x=pday["timestamp"].dt.hour, y=pday["pred_xgboost"], name="Forecast", line=dict(color=D.OPT, width=2, dash="dot")))
fig.add_vline(x=hour, line=dict(color=D.STEEL, width=1, dash="dash"))
fig.update_layout(title=f"{day}: forecast and actual", xaxis_title="Hour of day", yaxis_title="kWh")
fig.update_xaxes(dtick=2)
st.plotly_chart(D.style(fig, 320), width="stretch")

# ---- 4. optimization ---------------------------------------------------------------------------------
st.subheader("Step 4 · Optimization agent: the best plan that obeys every limit")
aday = O.day_inputs(frame, day, "actual")
res = O.optimize_day(aday, attribution=True)
sch = res["schedule"]
sh = sch.iloc[hour]
st.markdown(f"""
The optimizer chooses 24 numbers, the load for each hour, to make the day as cheap and clean as possible
(weights {C.ALPHA_COST:.0%} cost / {C.BETA_CARBON:.0%} carbon) while obeying all seven limits. It is a **linear program**,
solved by Clarabel in a fraction of a second, so the answer is the proven best for these inputs, not a guess.
Solver status: **{res['status']}**. (Shown here on the actual day, as in the main results; step 9 uses the forecast.)

At {ts:%H:00} the price is ${sh['price_usd_kwh']:.4f}/kWh and carbon intensity {sh['carbon_gco2_kwh']:.0f} g/kWh.
The plan changes this hour from {sh['baseline_kwh']:.1f} to {sh['optimized_kwh']:.1f} kWh
(**{sh['shift_kwh']:+.1f} kWh**; the most it may move is ±{sh['shift_limit_kwh']:.1f}).
""")
t = sch.assign(hour=pd.to_datetime(sch["timestamp"]).dt.strftime("%H:00"))[
    ["hour", "baseline_kwh", "optimized_kwh", "shift_kwh", "price_usd_kwh", "carbon_gco2_kwh"]]
t.columns = ["Hour", "Before (kWh)", "Plan (kWh)", "Change (kWh)", "Price ($/kWh)", "Carbon (g/kWh)"]
st.dataframe(t.style.format({"Before (kWh)": "{:.1f}", "Plan (kWh)": "{:.1f}", "Change (kWh)": "{:+.1f}",
                             "Price ($/kWh)": "{:.4f}", "Carbon (g/kWh)": "{:.0f}"})
             .map(lambda v: "color: #1f7a4d; font-weight: 600" if isinstance(v, float) and v > 0.05 else
                  ("color: #b3261e; font-weight: 600" if isinstance(v, float) and v < -0.05 else ""), subset=["Change (kWh)"]),
             hide_index=True, width="stretch", height=300)
up_h = t.loc[t["Change (kWh)"] > 0.05, "Hour"].tolist()
dn_h = t.loc[t["Change (kWh)"] < -0.05, "Hour"].tolist()
st.markdown(f"Load is **added** in {len(up_h)} hours (cheap or clean ones, e.g. {', '.join(up_h[:4]) or 'none'}) and "
            f"**removed** in {len(dn_h)} hours (expensive or carbon-heavy ones, e.g. {', '.join(dn_h[:4]) or 'none'}).")
if res["attribution"] is not None:
    at = res["attribution"]
    held = at[at["binding"]]
    if len(held):
        st.markdown("**What held the saving back** (each limit loosened by 10% and the day solved again):")
        st.dataframe(held[["constraint", "limit_type", "extra_cost_saving_usd", "extra_co2_saving_kg"]]
                     .rename(columns={"constraint": "Limit", "limit_type": "Kind", "extra_cost_saving_usd": "Extra $ if loosened",
                                      "extra_co2_saving_kg": "Extra kg CO2 if loosened"})
                     .style.format({"Extra $ if loosened": "{:.2f}", "Extra kg CO2 if loosened": "{:.1f}"}),
                     hide_index=True, width="stretch")

# ---- 5. safety ----------------------------------------------------------------------------------------
st.subheader("Step 5 · Constraint safety agent: an independent re-check")
rep = CK.check(sch)
st.markdown("This agent does not trust the solver. It recomputes every limit from the 24 planned numbers themselves. "
            "'Margin' is how far the plan stays from the limit at its closest point; a limit is 'binding' when the plan "
            "touches it (within 1%).")
st.dataframe(rep[["constraint", "description", "limit", "observed", "margin", "status", "binding"]]
             .rename(columns={"constraint": "Limit", "description": "Rule", "limit": "Limit value", "observed": "Plan's value",
                              "margin": "Margin", "status": "Result", "binding": "Binding"})
             .style.format({"Limit value": "{:,.1f}", "Plan's value": "{:,.1f}", "Margin": "{:,.2f}"}),
             hide_index=True, width="stretch")
ok = bool((rep["status"] == "PASS").all())
D.banner(ok, "All seven limits hold" if ok else "A limit failed",
         "If any check failed, the orchestrator would cut the movable share by a fifth and solve again (up to three times).")

# ---- 6. accounting ----------------------------------------------------------------------------------
st.subheader("Step 6 · Carbon accounting agent: dollars and kilograms")
acc = CA.account(sch)
st.markdown(f"""
For each hour: **cost = kWh × price** and **CO2 = kWh × carbon intensity ÷ 1000** (grams to kilograms). For {ts:%H:00}:

* before: {sh['baseline_kwh']:.1f} × ${sh['price_usd_kwh']:.4f} = **${sh['baseline_kwh'] * sh['price_usd_kwh']:.2f}**, and
  {sh['baseline_kwh']:.1f} × {sh['carbon_gco2_kwh']:.0f} ÷ 1000 = **{sh['baseline_kwh'] * sh['carbon_gco2_kwh'] / 1000:.1f} kg CO2**
* plan: {sh['optimized_kwh']:.1f} × ${sh['price_usd_kwh']:.4f} = **${sh['optimized_kwh'] * sh['price_usd_kwh']:.2f}**, and
  {sh['optimized_kwh']:.1f} × {sh['carbon_gco2_kwh']:.0f} ÷ 1000 = **{sh['optimized_kwh'] * sh['carbon_gco2_kwh'] / 1000:.1f} kg CO2**

Added over all 24 hours:
""")
D.readout([
    ("Cost before → plan", f"${acc['baseline_cost_usd']:,.2f} → ${acc['optimized_cost_usd']:,.2f}",
     f"saves ${acc['cost_savings_usd']:,.2f} ({acc['cost_savings_pct']:.1f}%)"),
    ("CO2 before → plan", f"{acc['baseline_co2_kg']:,.0f} → {acc['optimized_co2_kg']:,.0f} kg",
     f"avoids {acc['co2_avoided_kg']:,.1f} kg ({acc['co2_reduction_pct']:.1f}%)"),
    ("Energy change", f"{acc['energy_change_pct']:+.1f}%", f"allowed: ±{C.ENERGY_TOLERANCE:.0%}"),
    ("Saving from moving load", f"${acc['cost_savings_from_shifting_usd']:,.2f}",
     f"and ${acc['cost_savings_from_less_energy_usd']:,.2f} from using less"),
])
st.caption("The split: 'using less' is the energy not used, valued at the day's average price (and average carbon "
           "intensity). Everything else is the value of moving load to better hours.")

# ---- 7. audit ------------------------------------------------------------------------------------------
st.subheader("Step 7 · Audit agent: the record")
log = D.audit_log()
hit = log[(log["date_optimized"].astype(str) == day) & (log["baseline_type"] == "actual")] if not log.empty else log
if len(hit):
    a = hit.iloc[-1]
    st.markdown("The recommendation for this day, as recorded in `outputs/audit_logs/audit_log.csv`:")
    keep = ["run_id", "timestamp_utc", "trigger", "date_optimized", "alpha_cost", "beta_carbon", "solver_status",
            "cost_savings_usd", "co2_avoided_kg", "constraint_status", "binding_constraints", "input_hash", "model_version"]
    st.dataframe(pd.DataFrame({"Field": keep, "Value": [str(a[k]) for k in keep if k in a.index]}),
                 hide_index=True, width="stretch")
else:
    st.markdown("This day was solved in the multi-day experiments but not recorded as a separate recommendation; the "
                f"pipeline records its demonstration day ({demo}) and every run started from the Optimization page.")
st.markdown("The **input hash** is a fingerprint of the exact inputs and settings: the same inputs always give the same "
            "hash, so anyone can later prove which data a recommendation was based on.")

# ---- 8 + 9 -----------------------------------------------------------------------------------------------
st.subheader("Step 8 · Dashboard and report")
st.markdown("Every result file above feeds these pages and the written report (`report/results_summary.md`); a person "
            "reads the plan, the safety banner and the record, and decides. Nothing here switches equipment.")

st.subheader("Step 9 · The real test: plan on the forecast, then measure the real day")
fday = O.day_inputs(frame, day, "forecast")
plan = O.optimize_day(fday)["schedule"]
real = O.realised_schedule(plan, aday, cap=True)
pa, ra, ia = CA.account(plan), CA.account(real), acc
rok = bool((CK.check(real)["status"] == "PASS").all())
st.markdown(f"""
In reality the plan has to be made the day before, on the **forecast** (step 3), not on the actual day used in step 4.
So: plan on the forecast → follow the planned kWh moves on the real day → correct them as little as possible so that
every limit still holds → count what was really saved.
""")
D.readout([
    ("Promised (on the forecast)", f"${pa['cost_savings_usd']:.2f}", "what the plan expected"),
    ("Really saved", f"${ra['cost_savings_usd']:.2f}", f"{ra['co2_avoided_kg']:.1f} kg CO2 avoided"),
    ("Ideal (tomorrow known)", f"${ia['cost_savings_usd']:.2f}", f"{ra['cost_savings_usd'] / ia['cost_savings_usd'] * 100:.0f}% of it kept"
     if abs(ia["cost_savings_usd"]) > 1e-6 else ""),
    ("Limits on the real day", "all held" if rok else "one broken", "re-checked by the safety agent"),
])
D.note("<b>The whole chain in one line:</b> 15-minute readings → clean hourly row with price, carbon and limits → "
       "inputs at least a day old → forecast → best legal plan → independent check → dollars and kg CO2 → audit record → "
       "a person decides → and the plan is measured against what really happened.")
D.source(C.FINAL_DATASET, C.TEST_PREDICTIONS_FILE, C.MODEL_CARD_FILE, C.AUDIT_LOG_FILE)

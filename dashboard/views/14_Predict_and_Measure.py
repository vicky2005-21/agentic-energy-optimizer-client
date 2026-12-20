import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from src.agents import carbon_agent as CA
from src.agents import constraint_agent as CK
from src.agents import optimization_agent as O
from src.utils import config as C

D.header("Predict tomorrow, then measure",
         "The real test of the system: the plan is made today from a forecast of tomorrow, and then checked against "
         "what actually happened tomorrow. Did it still save money, and did it stay inside every limit?")

summ = D.require(C.REALISED_SUMMARY_FILE, "python run_pipeline.py")
days = D.require(C.REALISED_DAYS_FILE, "python run_pipeline.py")

# ---- the idea in four steps --------------------------------------------------------
st.subheader("The idea in four steps")
steps = [("Predict", "today, forecast each hour of tomorrow's load"),
         ("Plan", "find the best schedule for that forecast"),
         ("Tomorrow happens", "the real load turns out different from the forecast"),
         ("Measure", "apply the plan to the real day and count what was really saved")]
st.markdown('<div class="flow">' + "".join(f'<div class="step"><b>{i + 1}. {n}</b><span>{d}</span></div>'
            for i, (n, d) in enumerate(steps)) + "</div>", unsafe_allow_html=True)
st.markdown(
    "Think of a weather forecast and a picnic. You plan the picnic for the hours the forecast says will be sunny. "
    "Tomorrow the weather is a little different. The question is not whether the forecast was perfect, but whether "
    "**your plan still worked**. Here the 'plan' is which hours to run more or less load, and 'worked' means it still "
    "saved money and CO2 on the real day without breaking any operating limit.")

# ---- headline -----------------------------------------------------------------------
rule = summ[(summ.scenario == "balanced") & (summ.execution == "plan with on-the-day correction")].iloc[0]
exact = summ[(summ.scenario == "balanced") & (summ.execution == "plan followed exactly")].iloc[0]
st.subheader("The answer, over all test days")
D.readout([
    ("Average forecast miss", f"{rule['mean_abs_daily_forecast_error_pct']:.0f}%", "of a day's energy, before the day"),
    ("Real saving", f"${rule['realised_cost_savings_usd_per_day']:.2f} a day",
     f"{rule['realised_co2_avoided_kg_per_day']:.0f} kg CO2 a day"),
    ("Share of the ideal saving kept", f"{rule['share_of_perfect_saving_captured_pct']:.0f}%",
     f"ideal = ${rule['perfect_cost_savings_usd_per_day']:.2f} a day if tomorrow were known"),
    ("Days that saved money", f"{rule['days_with_real_saving_pct']:.0f}%", f"of {int(rule['days'])} test days"),
    ("Days inside every limit", f"{rule['days_all_limits_held_pct']:.0f}%", "all seven checks passed"),
])
D.note(f"<b>In plain words.</b> Even though the forecast of a day's energy was off by about "
       f"{rule['mean_abs_daily_forecast_error_pct']:.0f}% on average, plans built on it kept about "
       f"{rule['share_of_perfect_saving_captured_pct']:.0f}% of the saving that a perfect forecast would have given, saved "
       f"money on {rule['days_with_real_saving_pct']:.0f}% of days, and stayed inside every operating limit on "
       f"{rule['days_all_limits_held_pct']:.0f}% of days. That is what 'accurate enough' means for this system: "
       "the forecast does not need to be perfect for the plan to work.")

# ---- how a plan is followed ---------------------------------------------------------------
st.subheader("How the plan is followed on the real day")
st.markdown(f"""
The plan says, for each hour, **how many kWh to move**, for example "run 30 kWh less at 19:00 and 30 kWh more at 03:00".
Two ways of following it were measured:

* **Plan followed exactly.** The planned kWh are moved, no matter what. Because the forecast was wrong in places, this
  sometimes tries to move more load than is really running, which breaks a limit.
* **Plan with an on-the-day correction.** On the day the operator sees the real load. The planned moves are then
  changed **as little as possible** (the smallest total kWh of change) so that every one of the seven limits holds on the
  real load: each hour stays within {C.SHIFT_FRACTION:.0%} of what is really running, within the minimum load, maximum load
  and peak cap, within the ramp limit, and the day's total energy stays within {C.ENERGY_TOLERANCE:.0%}. This is a tiny
  calculation, solved in milliseconds. It does not look at prices again, so any saving still comes from the plan made the
  day before.
""")
st.caption("Simplification: the correction is computed with the whole real day known, as if the operator adjusted with good "
           "knowledge of the day's load. A purely hour-by-hour operator would keep a little less of the saving.")
show = summ.copy()
show["Plan"] = show["scenario"].map({"balanced": "Balanced (may use up to 2% less energy)",
                                     "balanced_energy_neutral": "Energy-neutral (same total energy)"})
show = show[["Plan", "execution", "promised_cost_savings_usd_per_day", "realised_cost_savings_usd_per_day",
             "perfect_cost_savings_usd_per_day", "share_of_perfect_saving_captured_pct", "days_with_real_saving_pct",
             "days_all_limits_held_pct"]]
show.columns = ["Plan", "How it is followed", "Promised $/day (on the forecast)", "Real $/day (on the actual day)",
                "Ideal $/day (if tomorrow were known)", "Share of ideal kept %", "Days that saved money %",
                "Days inside every limit %"]
st.dataframe(show.style.format({c: "{:.2f}" for c in show.columns[2:5]} | {c: "{:.0f}" for c in show.columns[5:]}),
             hide_index=True, width="stretch")
st.caption("Following the plan blindly can show a saving above the ideal, but only because it breaks limits (for example "
           "moving load that is not really there). With the on-the-day correction every limit holds, at the cost of keeping "
           "less of the ideal saving. That is the version the system recommends.")

# ---- one day, in detail -------------------------------------------------------------------
st.subheader("Look at one day")
frame = O.load_test_frame()
dates = sorted(days["date"].unique())
pick = st.selectbox("Day", dates, index=dates.index("2018-11-01") if "2018-11-01" in dates else 0,
                    format_func=lambda d: f"{d}  ({pd.Timestamp(d):%a})")
fday, aday = O.day_inputs(frame, pick, "forecast"), O.day_inputs(frame, pick, "actual")
plan = O.optimize_day(fday)["schedule"]
real = O.realised_schedule(plan, aday, cap=True)
ideal = O.optimize_day(aday)["schedule"]
pa, ra, ia = CA.account(plan), CA.account(real), CA.account(ideal)
ok = (CK.check(real)["status"] == "PASS").all()
hours = pd.to_datetime(aday["timestamp"]).dt.hour

fig = go.Figure()
fig.add_trace(go.Scatter(x=hours, y=fday["baseline_kwh"], name="1. Forecast (made the day before)", mode="lines",
                         line=dict(color=D.STEEL, width=2, dash="dot", shape="hvh")))
fig.add_trace(go.Scatter(x=hours, y=plan["optimized_kwh"], name="2. Plan on the forecast", mode="lines",
                         line=dict(color=D.BASE, width=2, shape="hvh")))
fig.add_trace(go.Scatter(x=hours, y=aday["baseline_kwh"], name="3. What really happened", mode="lines",
                         line=dict(color=D.INK, width=2.4, shape="hvh")))
fig.add_trace(go.Scatter(x=hours, y=real["optimized_kwh"], name="4. Real day with the plan applied", mode="lines",
                         line=dict(color=D.OPT, width=3, shape="hvh")))
fig.update_layout(title=f"{pick}: forecast, plan, reality", yaxis_title="kWh per hour", xaxis_title="Hour of day")
fig.update_xaxes(dtick=2)
st.plotly_chart(D.style(fig, 420), width="stretch")
err = (fday["baseline_kwh"].sum() - aday["baseline_kwh"].sum()) / aday["baseline_kwh"].sum() * 100
D.readout([
    ("Forecast miss", f"{err:+.0f}%", "forecast energy against the real day"),
    ("Promised", f"${pa['cost_savings_usd']:.2f}", "saving the plan expected, on the forecast"),
    ("Real", f"${ra['cost_savings_usd']:.2f}", f"saved on the real day; {ra['co2_avoided_kg']:.0f} kg CO2"),
    ("Ideal", f"${ia['cost_savings_usd']:.2f}", "best possible if tomorrow had been known"),
])
D.banner(bool(ok), "All seven limits held on the real day" if ok else "A limit was broken on the real day",
         "Checked by the independent safety agent against the real load.")

with st.expander("All test days"):
    t = days[days.execution == "plan with on-the-day correction"][
        ["date", "scenario", "forecast_error_pct", "promised_cost_savings_usd", "realised_cost_savings_usd",
         "perfect_cost_savings_usd", "realised_co2_avoided_kg", "realised_constraint_status"]]
    t.columns = ["Day", "Plan", "Forecast miss %", "Promised $", "Real $", "Ideal $", "Real kg CO2", "Limits"]
    st.dataframe(t.style.format({"Forecast miss %": "{:+.1f}", "Promised $": "{:.2f}", "Real $": "{:.2f}",
                                 "Ideal $": "{:.2f}", "Real kg CO2": "{:.1f}"}), hide_index=True, width="stretch", height=360)

D.source(C.REALISED_SUMMARY_FILE, C.REALISED_DAYS_FILE, C.TEST_PREDICTIONS_FILE)

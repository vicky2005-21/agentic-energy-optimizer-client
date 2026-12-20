import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from src.utils import config as C

D.header("Carbon accounting",
         "The saving is calculated hour by hour from the schedule, price and carbon intensity, so every dollar and kilogram "
         "can be traced back to a row.")

log = D.audit_log()
row = D.pick_run(log, "carbon_run")
sched_file = C.RUNS_DIR / row["schedule_file"]
h = D.require(sched_file, "python run_pipeline.py", parse_dates=("timestamp",))

less_cost = row["cost_savings_usd"] - row["cost_savings_from_shifting_usd"]
less_co2 = row["co2_avoided_kg"] - row["co2_avoided_from_shifting_kg"]
D.readout([
    ("Cost saving", f"${row['cost_savings_usd']:,.0f}", f"{row['cost_savings_pct']:.1f}% of ${row['baseline_cost_usd']:,.0f}"),
    ("CO2 avoided", f"{row['co2_avoided_kg']:,.0f} kg", f"{row['co2_reduction_pct']:.1f}% of {row['baseline_co2_kg']:,.0f} kg"),
    ("Energy used", f"{row['energy_change_pct']:+.1f}%", "against the baseline day"),
    ("Saving from shifting", f"${row['cost_savings_from_shifting_usd']:,.0f}",
     f"{row['co2_avoided_from_shifting_kg']:,.0f} kg CO2 from moving load in time"),
])

a, b = st.columns(2)
fig = go.Figure(go.Bar(x=["Baseline", "Optimized"], y=[row["baseline_cost_usd"], row["optimized_cost_usd"]],
                       marker_color=[D.BASE, D.OPT], text=[f"${row['baseline_cost_usd']:,.0f}", f"${row['optimized_cost_usd']:,.0f}"],
                       textposition="outside"))
fig.update_layout(title="Energy cost for the day", yaxis_title="US dollars", hovermode="closest")
a.plotly_chart(D.style(fig, 320, legend=False), width="stretch")
fig = go.Figure(go.Bar(x=["Baseline", "Optimized"], y=[row["baseline_co2_kg"], row["optimized_co2_kg"]],
                       marker_color=[D.BASE, D.CARBON], text=[f"{row['baseline_co2_kg']:,.0f} kg", f"{row['optimized_co2_kg']:,.0f} kg"],
                       textposition="outside"))
fig.update_layout(title="Emissions for the day", yaxis_title="kg CO2", hovermode="closest")
b.plotly_chart(D.style(fig, 320, legend=False), width="stretch")

hours = h["timestamp"].dt.hour
fig = go.Figure()
fig.add_trace(go.Bar(x=hours, y=h["baseline_co2_kg"], name="Baseline", marker_color=D.BASE))
fig.add_trace(go.Bar(x=hours, y=h["optimized_co2_kg"], name="Optimized", marker_color=D.CARBON))
fig.update_layout(title="Emissions by hour", barmode="group", yaxis_title="kg CO2", xaxis_title="Hour of day")
fig.update_xaxes(dtick=2)
st.plotly_chart(D.style(fig, 320), width="stretch")

st.subheader("Where the saving comes from")
src = pd.DataFrame({
    "": ["Cost ($)", "CO2 (kg)"],
    "Total saving": [row["cost_savings_usd"], row["co2_avoided_kg"]],
    "From moving load in time": [row["cost_savings_from_shifting_usd"], row["co2_avoided_from_shifting_kg"]],
    "From using less energy": [less_cost, less_co2]})
st.dataframe(src.style.format({c: "{:,.1f}" for c in src.columns[1:]}), hide_index=True, width="stretch")
D.note("The plan may use up to 2% less energy than the baseline day. Savings from that are real arithmetic but are not scheduling "
       "gains, so they are reported separately. The cleanest claim for this method is the middle column.")

st.subheader("Accounting summary")
summ = pd.DataFrame({"Item": ["Baseline energy (kWh)", "Optimized energy (kWh)", "Baseline cost ($)", "Optimized cost ($)",
                              "Baseline emissions (kg CO2)", "Optimized emissions (kg CO2)"],
                     "Value": [h["baseline_kwh"].sum(), h["optimized_kwh"].sum(), row["baseline_cost_usd"],
                               row["optimized_cost_usd"], row["baseline_co2_kg"], row["optimized_co2_kg"]]})
st.dataframe(summ.style.format({"Value": "{:,.1f}"}), hide_index=True, width="stretch")
D.source(sched_file, C.AUDIT_LOG_FILE)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from src.utils import config as C

D.header("Audit log",
         "Every recommendation, from the pipeline or from the optimization page, adds one permanent row. Nothing is overwritten, "
         "so any number shown elsewhere can be matched to a run.")

log = D.audit_log()
log["when"] = pd.to_datetime(log["timestamp_utc"])
latest = log.iloc[0]

D.readout([
    ("Runs logged", str(len(log)), f"{log['trigger'].nunique()} different triggers"),
    ("Latest run", latest["constraint_status"], f"{latest['run_id']}"),
    ("Latest CO2 avoided", f"{latest['co2_avoided_kg']:,.0f} kg", f"for {latest['date_optimized']}"),
])

c1, c2, c3 = st.columns(3)
lo, hi = log["when"].dt.date.min(), log["when"].dt.date.max()
rng = c1.date_input("Logged between", (lo, hi), min_value=lo, max_value=hi)
status = c2.multiselect("Constraint status", sorted(log["constraint_status"].unique()), default=sorted(log["constraint_status"].unique()))
trig = c3.multiselect("Trigger", sorted(log["trigger"].unique()), default=sorted(log["trigger"].unique()))
f = log[log["constraint_status"].isin(status) & log["trigger"].isin(trig)]
if len(rng) == 2:
    f = f[(f["when"].dt.date >= rng[0]) & (f["when"].dt.date <= rng[1])]
if f.empty:
    st.info("No runs match these filters. Clear a filter to see the log again.")
    st.stop()

fig = go.Figure(go.Bar(x=f["run_id"].str[4:], y=f["co2_avoided_kg"], marker_color=D.CARBON,
                       customdata=f[["trigger", "date_optimized"]], hovertemplate="%{customdata[0]}, %{customdata[1]}<br>%{y:,.0f} kg<extra></extra>"))
fig.update_layout(title="CO2 avoided per run", yaxis_title="kg CO2", xaxis_title="Run", hovermode="closest")
st.plotly_chart(D.style(fig, 300, legend=False), width="stretch")

st.subheader("All runs")
cols = ["run_id", "timestamp_utc", "trigger", "date_optimized", "baseline_type", "alpha_cost", "beta_carbon", "cost_savings_usd",
        "co2_avoided_kg", "constraint_status", "binding_constraints"]
show = f[cols].rename(columns={"run_id": "Run", "timestamp_utc": "Logged (UTC)", "trigger": "Trigger", "date_optimized": "Day scheduled",
                               "baseline_type": "Baseline", "alpha_cost": "Cost weight", "beta_carbon": "Carbon weight",
                               "cost_savings_usd": "Cost saving $", "co2_avoided_kg": "CO2 avoided kg",
                               "constraint_status": "Status", "binding_constraints": "Constraints at limit"})
st.dataframe(D.status_table(show, "Status").format({"Cost weight": "{:.2f}", "Carbon weight": "{:.2f}", "Cost saving $": "{:,.1f}", "CO2 avoided kg": "{:,.1f}"}),
             hide_index=True, width="stretch")
st.download_button("Download audit log (CSV)", f.drop(columns=["when"]).to_csv(index=False).encode(), "audit_log.csv", "text/csv")

st.subheader("One run in full")
pick = st.selectbox("Run", f["run_id"].tolist())
r = f[f["run_id"] == pick].iloc[0].drop(labels=["when"])
detail = pd.DataFrame({"Field": r.index, "Value": [str(v) for v in r.values]})
st.dataframe(detail, hide_index=True, width="stretch", height=420)
D.note("The <b>input hash</b> fingerprints the baseline, price and carbon values plus the settings; if two runs share a hash they were given "
       "identical inputs. <b>Model version</b> names the forecasting model that produced the baseline when a forecast was used.")
D.source(C.AUDIT_LOG_FILE)

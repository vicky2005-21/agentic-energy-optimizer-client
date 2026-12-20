import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from src.utils import config as C

D.header("Constraint safety",
         "A separate agent re-checks the plan against all seven operating limits from the schedule itself. "
         "It does not trust the optimizer's own status.")

log = D.audit_log()
row = D.pick_run(log, "safety_run")
cons = D.require(C.RUNS_DIR / f"{row['run_id']}_constraints.csv", "python run_pipeline.py")
passed = (cons["status"] == "PASS").all()
n_bind = int(cons["binding"].sum())

D.banner(bool(passed), "All constraints passed" if passed else "Constraint violation found",
         f"{len(cons)} limits checked, {int((cons['status'] == 'FAIL').sum())} violations. "
         + ("" if passed else "This plan must not be acted on."))
D.readout([
    ("Limits checked", str(len(cons)), "minimum, maximum, peak, energy band, ramp, shift, production"),
    ("Violations", str(int((cons["status"] == "FAIL").sum())), "any violation rejects the plan"),
    ("At a limit", str(n_bind), "within 1% of the limit; these shape the plan"),
    ("Safety attempts", str(int(row["safety_attempts"])), "re-runs needed before the plan passed"),
])

t = cons.rename(columns={"constraint": "Constraint", "description": "Rule", "limit": "Limit", "observed": "Observed at tightest hour",
                         "margin": "Margin", "status": "Status", "binding": "At limit", "hours_binding": "Hours at limit"})
st.dataframe(D.status_table(t, "Status").format({"Limit": "{:,.1f}", "Observed at tightest hour": "{:,.1f}", "Margin": "{:,.1f}"}),
             hide_index=True, width="stretch")

sched_file = C.RUNS_DIR / row["schedule_file"]
if sched_file.exists():
    h = D.load_csv(sched_file, ("timestamp",))
    if "lim_peak" in h.columns:
        hr = h["timestamp"].dt.hour
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hr, y=h["lim_peak"], name="Peak cap", mode="lines", line=dict(color=D.FAIL, width=1.6, dash="dash")))
        fig.add_trace(go.Scatter(x=hr, y=h["lim_min"], name="Minimum load", mode="lines", line=dict(color=D.STEEL, width=1.4, dash="dot")))
        fig.add_trace(go.Scatter(x=hr, y=h["optimized_kwh"], name="Optimized load", mode="lines", line=dict(color=D.OPT, width=3, shape="hvh")))
        fig.update_layout(title="Optimized load against the limits", yaxis_title="kWh per hour", xaxis_title="Hour of day")
        fig.update_xaxes(dtick=2)
        st.plotly_chart(D.style(fig, 340), width="stretch")

D.note("<b>At a limit</b> means the plan sits within 1% of that limit, which is what a good schedule should do: it uses the room it is allowed. "
       "It is a different test from the optimizer's shadow price on the recommendation page, which asks whether relaxing the limit would change the result.")
D.source(C.RUNS_DIR / f"{row['run_id']}_constraints.csv", sched_file)

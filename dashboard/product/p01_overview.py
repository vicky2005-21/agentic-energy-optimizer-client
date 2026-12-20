import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import product_ui as U
from src.product import pipeline as P
from src.product import store
from src.utils import config as C

U.page("01", "Overview", "Energy Scheduling Assistant",
       "AI-powered industrial energy decision support. Upload facility data, forecast the next 24 hours, generate a "
       "cost- and carbon-aware operating schedule, validate it against every operating limit, and release it for "
       "human approval, with 9 core roles (plus specialist agents in agent-assisted mode) and a full audit trail.")
U.run_context_strip()

c = store.counts()
runs = store.list_runs(50)
latest = store.get_run(runs[runs.status == "COMPLETED"].iloc[0].run_id) if not runs.empty and (runs.status == "COMPLETED").any() else None
la = latest["payload"]["accounting"] if latest else None
U.kpis([
    ("Forecast horizon", "24 hours", "day-ahead, hourly"),
    ("Registered roles", "20", "9 core roles · + specialist agents in agent-assisted mode"),
    ("Analyses run", f"{c['n']}", f"{c['blocked']} blocked · {c['failed']} failed"),
    ("Awaiting review", f"{c['waiting']}", f"{c['approved']} approved · {c['rejected']} rejected", "warn" if c["waiting"] else ""),
    ("Latest recommendation", f"{la['cost_savings_pct']:.1f}% cost" if la else "–",
     f"{la['co2_reduction_pct']:.1f}% CO2 · {latest['forecast_date']}" if la else "no completed run yet", "good" if la else ""),
])

left, right = st.columns([1.05, 1], gap="large")
with left:
    st.subheader("Start a new analysis")
    st.markdown('<p class="muted">Quick start with a real industrial dataset and standard settings. For your own file, '
                'operating limits, the batch process and equipment availability, use <b>New analysis</b>.</p>', unsafe_allow_html=True)
    with st.form("quick"):
        sample = st.selectbox("Facility dataset", list(U.SAMPLES), index=0)
        a, b = st.columns(2)
        flex = a.slider("Flexible energy allowance", 0, 40, 20, 5, format="%d%%",
                        help="Share of the non-batch load that may be moved in each hour.")
        mode = b.selectbox("Optimization mode", ["Balanced", "Minimize cost", "Minimize carbon"])
        when = st.radio("Forecast day", ["Most recent working day in the data (forecast is checked against reality)",
                                         "Next day after the data (true day-ahead forecast)"], index=0)
        go = st.form_submit_button("▶  Run AI optimization pipeline", type="primary", width="stretch")
    if go:
        raw = pd.read_csv(C.SAMPLES_DIR / U.SAMPLES[sample])
        # defaults for limits come from the data; only flexibility and mode are overridden here
        from src.product import scheduler as S, validation as V
        rep = V.validate(raw, "timestamp", "load_kwh", "kWh")
        cfg, day = None, None
        if rep["ok"]:
            ds, _ = V.assemble(rep["hourly"])
            day = str(V.last_working_day(ds).date()) if when.startswith("Most") else None
            lim = ds.iloc[-1][["min_load_kwh", "max_load_kwh", "peak_cap_kwh", "ramp_limit_kwh"]].to_dict()
            cfg = S.default_config(ds[C.TARGET_COL].tail(24 * 28).values, lim).to_dict()
            cfg.update(flexible_pct=float(flex), mode={"Balanced": "balanced", "Minimize cost": "cost",
                                                        "Minimize carbon": "carbon"}[mode])
        res = U.execute(P.Request(raw=raw, mapping=U.SAMPLE_MAPPING, dataset_name=sample, forecast_day=day, config=cfg))
        U.outcome(res)
        n1, n2, n3 = st.columns(3)
        n1.page_link("product/p04_forecasting.py", label="See the forecast", icon=":material/insights:")
        n2.page_link("product/p05_optimization.py", label="Open in Optimization studio", icon=":material/tune:")
        n3.page_link("product/p07_recommendations.py", label="Review and approve", icon=":material/fact_check:")

with right:
    st.subheader("How it works")
    st.markdown("""
<div class="card"><p><b>1 · Input</b>: facility load history (CSV or sample), day-ahead price and grid carbon intensity, operating limits.</p>
<p><b>2 · 9 core roles (plus specialist agents in agent-assisted mode)</b>: data validation → features → AI forecast → optimization → carbon accounting → constraint safety (+ Risk stress-test &amp; revision loop in agent-assisted mode) → audit → dashboard → report.</p>
<p><b>3 · Recommendation</b>: lower cost and CO2 inside every operating limit, explained, or blocked if the conditions are infeasible.</p>
<p><b>4 · Human approval</b>: an operator approves, rejects or requests a revision; every decision is stored.</p></div>
""", unsafe_allow_html=True)
    st.markdown(
        '<p class="muted"><b>Learning vs. deterministic safety:</b> Fourteen agents learn from realised outcomes, '
        'historical plant data, and review feedback via versioned SQLite policies (inspectable with rollback on '
        '<b>Agent brain</b>): <b>Data Quality</b>, <b>Feature Engineering</b>, <b>Forecasting</b>, <b>Accountability</b>, '
        '<b>Preference</b>, <b>Market Signal</b>, <b>Risk &amp; Uncertainty</b>, <b>Mediator</b>, <b>Diagnosis</b>, '
        '<b>Audit &amp; Memory</b>, <b>Insight</b>, <b>Report</b>, <b>RL Scheduling</b> (research comparison with QP '
        'projection), and the advisory <b>Safety Risk Monitor</b>. The grounded <b>Copilot Agent</b> answers questions '
        'and runs live what-ifs offline with a strict number-checker (GR-4). '
        'The <b>Safety Agent</b>\'s rule-based gate remains strictly deterministic (GR-2) and the system never controls equipment (GR-3).</p>',
        unsafe_allow_html=True,
    )

st.subheader("Recent analyses")
if runs.empty:
    st.info("No analyses yet. Run the quick start above.")
else:
    t = runs.head(10)[["run_id", "created_utc", "dataset_name", "forecast_date", "status", "approval_status", "source"]].copy()
    t["created_utc"] = t["created_utc"].str.replace("T", " ").str[:19]
    t.columns = ["Run", "Created (UTC)", "Dataset", "Forecast day", "Status", "Approval", "Source"]
    st.dataframe(t, hide_index=True, width="stretch")
    st.page_link("product/p07_recommendations.py", label="Full audit history", icon=":material/history:")

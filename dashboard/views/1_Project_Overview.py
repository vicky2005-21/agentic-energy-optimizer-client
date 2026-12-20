import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.utils import config as C
from src.utils.sources import info

D.header("Project overview",
         "An industrial plant's load (test case: a real steel plant) is forecast a day ahead, then rescheduled to cost less and emit less CO2 "
         "without breaking an operating limit. A person reviews every recommendation; the system never controls equipment.")

summary = D.load_json(C.RUN_SUMMARY_FILE)
if not summary:
    st.warning("agentic_run_summary.json has not been generated yet. Run `python run_pipeline.py` first, then reload this page.")
    st.stop()

src = info(summary.get("data_source", ""))

D.readout([
    ("Agents", str(summary["n_agents"]), "each does one job and hands over a file"),
    ("Latest pipeline run", summary["pipeline_status"].capitalize(), f"{summary['generated_utc'].replace('T', ' ')} UTC"),
    ("Latest recommendation", "Approved for review" if summary["latest_recommendation_status"] == "PASS" else "Rejected",
     f"all safety checks {summary['latest_recommendation_status'].lower()}ed"),
    ("Data source", src["label"], src["short"]),
])

st.subheader("How the pipeline runs")
flow = [("Data", "build the dataset"), ("Features", "lags, calendar"), ("Forecasting", "next 24 hours"),
        ("Optimization", "cheapest, cleanest plan"), ("Carbon accounting", "dollars and kg CO2"),
        ("Constraint safety", "re-check every limit"), ("Audit log", "record the run"),
        ("Dashboard", "review"), ("Report", "write-up")]
st.markdown('<div class="flow">' + "".join(f'<div class="step"><b>{i + 1}. {n}</b><span>{d}</span></div>'
            for i, (n, d) in enumerate(flow)) + "</div>", unsafe_allow_html=True)

st.subheader("What each agent produces")
agents = [
    ("Data agent", "Cleans the load and attaches price, carbon intensity and operating limits", C.FINAL_DATASET),
    ("Feature agent", "Builds lag, rolling and calendar features that are at least 24 hours old", C.MODEL_FEATURES_FILE),
    ("Forecasting agent", "Trains linear regression and XGBoost; validates walk-forward", C.MODEL_METRICS_FILE),
    ("Optimization agent", "Solves the 24-hour schedule and attributes which limits bind", C.OPTIMIZED_SCHEDULE_FILE),
    ("Carbon accounting agent", "Converts the schedule into dollars and kilograms of CO2", C.CARBON_SUMMARY_FILE),
    ("Constraint safety agent", "Independently re-checks all seven operating limits", C.CONSTRAINT_REPORT_FILE),
    ("Audit log agent", "Appends one permanent row per recommendation", C.AUDIT_LOG_FILE),
    ("Dashboard agent", "Shows every result on these pages", C.ROOT / "dashboard" / "app.py"),
    ("Report agent", "Writes figures and a results summary from the files above", C.RESULTS_SUMMARY_MD),
]
tbl = pd.DataFrame([{"Agent": a, "What it does": w, "Output file": str(f.relative_to(C.ROOT)),
                     "Ready": "Yes" if f.exists() else "Not yet"} for a, w, f in agents])
st.dataframe(tbl, hide_index=True, width="stretch")

D.note(f"<b>About the data.</b> {src['about']} "
       "The Final summary page lists which proposal targets were met and which were not.")
D.source(C.RUN_SUMMARY_FILE, C.FINAL_DATASET)

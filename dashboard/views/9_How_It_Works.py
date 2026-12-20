import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.utils import config as C
from src.utils.sources import info

D.header("How it works",
         "The problem this project solves, the nine steps that solve it, and what happens when one "
         "recommendation is made. Every number on this page is read from the project's own files.")

df = D.require(C.FINAL_DATASET, "python run_pipeline.py", parse_dates=("timestamp",))
summary = D.load_json(C.RUN_SUMMARY_FILE)
src = info(df["data_source"].iloc[0])

# ---- the problem ------------------------------------------------------------------
st.subheader("The problem in plain words")
st.markdown(
    "A plant buys electricity every hour, and two things about that electricity change through the day: "
    "**its price**, and **how much CO2 it causes** (the grid's carbon intensity, in grams of CO2 per kWh). "
    "If part of the plant's load can be moved from expensive, carbon-heavy hours into cheap, clean hours, "
    "the plant pays less and emits less while producing the same.")

h = df.groupby(df["timestamp"].dt.hour)[["electricity_price_usd_kwh", "carbon_intensity_gco2_kwh"]].mean()
hi_p, lo_p = h["electricity_price_usd_kwh"].idxmax(), h["electricity_price_usd_kwh"].idxmin()
p_hi, p_lo = h.loc[hi_p, "electricity_price_usd_kwh"], h.loc[lo_p, "electricity_price_usd_kwh"]
c_hi, c_lo = h.loc[hi_p, "carbon_intensity_gco2_kwh"], h.loc[lo_p, "carbon_intensity_gco2_kwh"]
D.readout([
    ("Most expensive hour", f"{hi_p:02d}:00", f"average ${p_hi:.3f} per kWh, {c_hi:.0f} g CO2 per kWh"),
    ("Cheapest hour", f"{lo_p:02d}:00", f"average ${p_lo:.3f} per kWh, {c_lo:.0f} g CO2 per kWh"),
    ("Moving 100 kWh between them", f"saves ${100 * (p_hi - p_lo):.2f}",
     f"and {100 * (c_hi - c_lo) / 1000:+.1f} kg CO2" if c_hi != c_lo else ""),
])
st.markdown(
    "A real plant cannot move load freely, though. It may not run below a minimum load or above what the "
    "equipment can take; it may not exceed the peak demand agreed with its supplier; it may not change load "
    "too fast from one hour to the next; only part of each hour's load is flexible; and over the day it must "
    "still use roughly the same energy, because energy follows production. Finding the best 24 hourly values "
    "that respect all of this at once, while balancing cost against carbon, is a mathematical optimization "
    "problem. And because the plan is made the day before, tomorrow's load first has to be predicted.")
D.note("<b>In one sentence:</b> predict tomorrow's load, compute the best schedule that obeys every limit, check it "
       "again independently, express it in dollars and kilograms of CO2, record it, and show it to a person who "
       "decides. The system only recommends; it never controls equipment.")

# ---- the nine agents ----------------------------------------------------------------
st.subheader("The nine steps (agents)")
st.markdown("The project calls each step an **agent**. An agent here is an ordinary Python program with one job; "
            "it reads files, does its work and writes files for the next agent. No chatbot or language model is involved.")
flow = [("Data", "clean and combine"), ("Features", "inputs >= 24 h old"), ("Forecasting", "next 24 hours"),
        ("Optimization", "best legal plan"), ("Carbon accounting", "dollars and kg CO2"),
        ("Constraint safety", "re-check 7 limits"), ("Audit log", "record the run"),
        ("Dashboard", "this website"), ("Report", "figures, summary")]
st.markdown('<div class="flow">' + "".join(f'<div class="step"><b>{i + 1}. {n}</b><span>{d}</span></div>'
            for i, (n, d) in enumerate(flow)) + "</div>", unsafe_allow_html=True)

agents = pd.DataFrame([
    ("1. Data", "src/agents/data_agent.py, real_data.py",
     "Reads the raw files, turns 15-minute readings into hourly values, attaches price and carbon intensity, "
     "derives the operating limits, and checks data quality.", "Raw steel and German market files", "One clean hourly table"),
    ("2. Feature engineering", "src/agents/feature_agent.py",
     "Builds the inputs the forecast learns from: calendar, operating mode, and past load at least 24 hours old.",
     "The clean table", "A table of model inputs"),
    ("3. Forecasting", "src/agents/forecasting_agent.py",
     "Trains linear regression and XGBoost, picks the best set-up on past data only, scores it once on unseen data.",
     "Model inputs", "Trained models and day-ahead predictions"),
    ("4. Optimization", "src/agents/optimization_agent.py",
     "Solves the 24-hour schedule as a linear program and explains which limits held the saving back.",
     "One day of load, price, carbon and limits", "A schedule and an attribution table"),
    ("5. Carbon accounting", "src/agents/carbon_agent.py",
     "Turns the schedule into dollars and kg CO2, and splits savings into 'moved load' and 'used less energy'.",
     "A schedule", "Costs, emissions and the savings split"),
    ("6. Constraint safety", "src/agents/constraint_agent.py",
     "Recalculates all seven limits from the schedule itself and gives PASS or FAIL for each.",
     "A schedule", "A seven-row safety report"),
    ("7. Audit log", "src/agents/audit_agent.py",
     "Adds one row per recommendation: run id, time, input fingerprint, model version, settings, results, verdict.",
     "Details of the run", "A new row in audit_log.csv"),
    ("8. Dashboard", "dashboard/",
     "These pages. Reads every result file; the 'Run optimization' button runs steps 4 to 7 live.",
     "All result files", "Screens for a person"),
    ("9. Report", "src/agents/report_agent.py",
     "Draws the data charts and writes the results summary, marking each proposal target met or not met.",
     "All result files", "Figures and report/results_summary.md"),
], columns=["Agent", "Code", "What it does", "Reads", "Writes"])
st.dataframe(agents, hide_index=True, width="stretch")

if summary.get("steps"):
    st.markdown(f"**Last full pipeline run:** {summary['generated_utc'].replace('T', ' ')} UTC, "
                f"{summary['total_seconds']} seconds in total.")
    st.dataframe(pd.DataFrame(summary["steps"]).rename(columns={"agent": "Step", "status": "Status", "seconds": "Seconds"}),
                 hide_index=True, width="stretch")

# ---- one recommendation -----------------------------------------------------------
st.subheader("What happens when one recommendation is made")
st.markdown(
    "The same sequence runs whether the pipeline makes the recommendation or you press **Run optimization** on "
    "the Optimization recommendation page (code: `src/agents/orchestrator.py`):")
st.markdown(f"""
1. **Pick the day.** The 24 hourly values of load (actual or forecast), price, carbon intensity and the limits are read.
2. **Optimize.** The schedule is solved with the chosen cost and carbon weights (default {C.ALPHA_COST:.0%} / {C.BETA_CARBON:.0%}).
   The day is then solved seven more times, each time with one limit loosened, to see which limits held the saving back.
3. **Check.** The safety agent recalculates every limit from the schedule. If any check fails, the flexible share is cut
   by a fifth and the day is solved again, at most three times.
4. **Account.** Cost and CO2 before and after are computed hour by hour, and the saving is split into the part that comes
   from moving load in time and the part that comes from using up to {C.ENERGY_TOLERANCE:.0%} less energy.
5. **Record.** The schedule, the safety report and the attribution are saved under `outputs/optimization/runs/`, and one
   row is added to the audit log.
6. **Show.** The plan appears with a green or red safety banner for a person to approve or reject.
""")

st.subheader("Then: did the plan really work?")
st.markdown("A plan is only useful if it still works when tomorrow turns out different from the forecast. So every test day "
            "is also replayed: the plan made on the forecast is applied to what really happened, corrected only as much as "
            "needed to keep every limit, and its real saving is counted. See **Predict tomorrow, then measure**.")

st.subheader("How the demonstration day is chosen")
st.markdown(f"The pipeline does not show its best result. It solves every full test day, sorts them by cost saving under "
            f"the balanced plan, and shows the **median** day, so the example is typical. In the latest run that day was "
            f"**{summary.get('demo_date', 'not yet available')}**.")

D.note(f"<b>Data used in this run.</b> {src['about']}")
D.source(C.FINAL_DATASET, C.RUN_SUMMARY_FILE)

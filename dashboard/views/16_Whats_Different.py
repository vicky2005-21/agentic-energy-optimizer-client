import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.utils import config as C

D.header("What is different about this project",
         "How this system compares with the usual ways of tackling industrial energy cost and carbon, and where on this "
         "website each difference is shown with real numbers.")

sm = D.require(C.SCENARIO_SUMMARY_FILE, "python run_pipeline.py")
rs = D.require(C.REALISED_SUMMARY_FILE, "python run_pipeline.py")
at = D.require(C.BINDING_ALL_DAYS_FILE, "python run_pipeline.py")
mt = D.require(C.MODEL_METRICS_FILE, "python run_pipeline.py")
act = sm[sm.baseline_type == "actual"].set_index("scenario")
bal, neu, rule = act.loc["balanced"], act.loc["balanced_energy_neutral"], act.loc["rule_based_peak_shaving"]
real = rs[(rs.scenario == "balanced") & (rs.execution == "plan with on-the-day correction")].iloc[0]
xg = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
naive = mt[mt.model == "naive_same_hour_last_week"].iloc[0]

st.subheader("The usual approaches")
st.markdown("""
Most work on industrial energy falls into one of these groups (described here as typical cases, not specific products):

1. **Forecasting-only studies.** Predict a plant's load and report accuracy, but stop there: no schedule, no savings.
   Many analyses of public industrial datasets also predict a reading from other measurements taken at the same moment,
   which would not be available a day ahead.
2. **Scheduling studies that assume tomorrow is known.** Optimize the load against prices, but plan on the *real* future
   load, so the reported savings ignore forecast error.
3. **Monitoring dashboards** (typical energy-management software). Show consumption and alarms, but do not recommend
   what to change.
4. **Rules of thumb**, such as 'move some evening load to the night'. Easy to apply, but blind to the plant's limits.
5. **Black-box optimizers.** Return a schedule without saying why, without an independent safety check and without a record.
""")

st.subheader("Side by side")
yes, part, no = "Yes", "Partly", "No"
grid = pd.DataFrame([
    ("Forecasts tomorrow with only information known today", part, no, no, no, part, yes),
    ("Recommends an hour-by-hour schedule", no, yes, no, part, yes, yes),
    ("Respects physical, contractual and policy limits", "-", yes, "-", no, part, yes),
    ("Measures savings on the real day, with forecast error", no, no, no, no, part, yes),
    ("Explains which limit holds the saving back", no, part, no, no, no, yes),
    ("Separates savings from shifting and from using less", no, no, no, no, no, yes),
    ("Independent safety check of every plan", no, no, part, no, no, yes),
    ("Audit record of every recommendation", no, no, part, no, part, yes),
    ("Person approves; never controls equipment", "-", "-", yes, part, part, yes),
    ("Runs on any plant's data", part, part, yes, yes, part, yes),
], columns=["Capability", "Forecasting-only", "Scheduling with known future", "Monitoring dashboard", "Rule of thumb",
            "Black-box optimizer", "This project"])
grid = grid[["Capability", "This project", "Forecasting-only", "Scheduling with known future", "Monitoring dashboard",
             "Rule of thumb", "Black-box optimizer"]]           # this project first, so it is always visible
st.dataframe(grid.style.map(lambda v: "font-weight: 600; color: #1f7a4d" if v == yes else
                            ("color: #b3261e" if v == no else ""), subset=grid.columns[1:]),
             hide_index=True, width="stretch")
st.caption("'Partly' and the entries for the usual approaches describe typical cases; individual tools and papers vary.")

st.subheader("How this project shows each difference")
diff = pd.DataFrame([
    ("1. Honest day-ahead forecasting",
     f"Inputs are at least 24 hours old, the model is chosen without the test data, and automated tests check for leakage. "
     f"Hourly error (WAPE) {xg['WAPE_pct']:.0f}% against {naive['WAPE_pct']:.0f}% for the simple 'same hour last week' rule.",
     "Forecasting results"),
    ("2. Predict, then measure",
     f"Plans made on the forecast are applied to what really happened. They keep {real['share_of_perfect_saving_captured_pct']:.0f}% "
     f"of the ideal saving, save money on {real['days_with_real_saving_pct']:.0f}% of days and stay inside every limit on "
     f"{real['days_all_limits_held_pct']:.0f}% of days.",
     "Predict tomorrow, then measure"),
    ("3. Explains what holds savings back",
     "Shadow prices and 'what if' re-solves for each limit. Across all test days: "
     + ", ".join(f"{r.constraint.replace('_', ' ')} limits the plan on {r.days_binding_pct:.0f}% of days"
                 for r in at.sort_values("days_binding_pct", ascending=False).head(3).itertuples()) + ".",
     "Methods and logic, Optimization recommendation"),
    ("4. Honest savings",
     f"Balanced plan {bal['cost_savings_pct_mean']:.1f}% cost saving, of which {bal['shift_only_cost_savings_pct_mean']:.1f} points "
     f"come from moving load in time; with no change in total energy {neu['cost_savings_pct_mean']:.1f}%.",
     "Carbon accounting"),
    ("5. Better than a rule of thumb",
     f"The rule 'move evening load to the night' saves {rule['cost_savings_pct_mean']:.1f}% and breaks a limit on "
     f"{100 - rule['days_all_constraints_pass']:.0f}% of days; the optimizer saves {bal['cost_savings_pct_mean']:.1f}% and breaks none.",
     "Final summary"),
    ("6. Safe and accountable",
     "A separate agent re-checks all seven limits for every plan; every recommendation is logged with its inputs' fingerprint.",
     "Constraint safety, Audit log"),
    ("7. Real data, and any plant",
     "A real steel plant with real German prices and carbon intensity, and the same system running live on ten more real "
     "factories (cement, forging, metal, paper, steel) or on an uploaded file.",
     "Data: sources and processing, Try it on any plant's data"),
], columns=["Difference", "Evidence on this website", "Where to see it"])
st.dataframe(diff, hide_index=True, width="stretch")

D.note("<b>In one sentence.</b> Most solutions either predict or optimize; this one predicts, optimizes, checks, explains, "
       "records, and then <b>measures whether the plan really worked</b> on the real day, on real data from more than one plant.")
D.source(C.SCENARIO_SUMMARY_FILE, C.REALISED_SUMMARY_FILE, C.BINDING_ALL_DAYS_FILE, C.MODEL_METRICS_FILE)

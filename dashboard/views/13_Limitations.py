import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.utils import config as C
from src.utils.sources import info

D.header("Limitations and next steps",
         "What the results can and cannot be used for, stated plainly, and what would make them stronger.")

df = D.require(C.FINAL_DATASET, "python run_pipeline.py", parse_dates=("timestamp",))
mt = D.require(C.MODEL_METRICS_FILE, "python run_pipeline.py")
sm = D.require(C.SCENARIO_SUMMARY_FILE, "python run_pipeline.py")
rs = D.require(C.REALISED_SUMMARY_FILE, "python run_pipeline.py")
real = rs[(rs.scenario == "balanced") & (rs.execution == "plan with on-the-day correction")].iloc[0]
at = D.require(C.BINDING_ALL_DAYS_FILE, "python run_pipeline.py")
log = D.audit_log()
source = df["data_source"].iloc[0]
src = info(source)

xg = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
act = sm[sm.baseline_type == "actual"].set_index("scenario")
bal, neu = act.loc["balanced"], act.loc["balanced_energy_neutral"]
never = at.loc[at["days_binding_pct"] == 0, "constraint"].tolist()
runs = log[log["data_source"] == source]
max_attempts = int(runs["safety_attempts"].max()) if len(runs) else 0

st.subheader("What the results support")
st.markdown(f"""
* A complete, repeatable chain from raw data to a reviewed recommendation, guarded by 30 automated checks.
* A scheduler that respects every operating limit on {bal['days_all_constraints_pass']:.0f}% of the {int(bal['days'])} test days and clearly
  beats a simple rule of thumb.
* Honest accounting: {neu['cost_savings_pct_mean']:.1f}% cost and {neu['co2_reduction_pct_mean']:.1f}% CO2 can be saved by moving load
  alone, with no change in total energy.
* For every plan, an explanation of which limits held the saving back.
* Plans made on the **forecast** still work on the real day: they keep {real['share_of_perfect_saving_captured_pct']:.0f}% of the
  ideal saving, save money on {real['days_with_real_saving_pct']:.0f}% of days and stay inside every limit on
  {real['days_all_limits_held_pct']:.0f}% of days.
* The same steps run on ten more real factories and on uploaded data (page **Try it on any plant's data**).
""")

st.subheader("Limitations")
items = [(t, "Data") for t in src["limitations"]] + [
    (f"The forecast explains {xg['R2']:.0%} of the variation in hourly load (R squared {xg['R2']:.2f}); the proposal target was 91%.",
     "Forecast"),
    ("Real-day savings are measured with an on-the-day correction that knows the whole real day when adjusting the plan. "
     "An operator who adjusts hour by hour, knowing only the hours so far, would keep somewhat less of the saving.", "Evaluation"),
    ("The production calendar (planned shutdown days) is reconstructed from the data, because the plant's own calendar is not "
     "published. A real plant would supply it; until then the forecast's accuracy on shutdown days is slightly optimistic.",
     "Forecast"),
    ("The safety check recalculates every limit, but it reads the limit values from the schedule the optimizer produced, so it would "
     "catch a solver error but not a wrong limit.", "Safety check"),
    (f"With the current limit values, {', '.join(never) if never else 'none'} never restrict the plan on any test day; in practice the "
     "shiftable share and the energy band decide the result.", "Constraints"),
    (f"The retry rule (reduce the shiftable share and solve again) has never been needed: the most attempts any run took is {max_attempts}.",
     "Safety check"),
    ("The audit log is an ordinary CSV file that the code only appends to; it is not protected against editing by hand. On the free "
     "hosting plan, runs made from this website are lost when the site restarts.", "Audit log"),
]
st.dataframe(pd.DataFrame([(i + 1, a, t) for i, (t, a) in enumerate(items)], columns=["#", "Area", "Limitation"]),
             hide_index=True, width="stretch")

st.subheader("Proposal targets")
st.dataframe(pd.DataFrame([
    ("Forecast MAPE at most 9.7%", f"{xg['MAPE_pct']:.1f}%", "Not met" if xg["MAPE_pct"] > 9.7 else "Met"),
    ("Forecast R squared at least 0.91", f"{xg['R2']:.3f}", "Not met" if xg["R2"] < 0.91 else "Met"),
    ("Cost reduction of 12 to 18%", f"{bal['cost_savings_pct_mean']:.1f}%", "Not met" if bal["cost_savings_pct_mean"] < 12 else "Met"),
    ("CO2 avoided at least 85 kg per day from shifting", f"{neu['co2_avoided_kg_per_day']:.0f} kg",
     "Not met" if neu["co2_avoided_kg_per_day"] < 85 else "Met"),
    ("No constraint violations", f"{bal['days_all_constraints_pass']:.0f}% of days clean",
     "Met" if bal["days_all_constraints_pass"] == 100 else "Not met"),
], columns=["Target", "Result", "Status"]), hide_index=True, width="stretch")
st.caption("The proposal's targets came from studies of large, smooth industrial loads. This plant is small (about "
           f"{df[C.TARGET_COL].mean():,.0f} kWh per hour on average) and its load swings strongly between production and idle hours, "
           "so kilograms per day and percentage errors are not directly comparable.")

st.subheader("Next steps")
st.markdown("""
1. **Use the client's own data**: metered hourly load, the tariff actually paid, real operating limits, and which loads can really move.
2. **Use local market signals** for that plant (its own country's prices and grid carbon intensity) instead of the German ones.
3. **Correct hour by hour**: test an on-the-day correction that only knows the hours that have already happened.
4. **Give the safety check its own copy of the limits**, read from the plant's specification rather than from the schedule.
5. **Make flexibility hour-specific**: replace the flat 20% shiftable share with what each process can actually move.
6. **Improve the forecast** with production plans and longer history, and report errors in kWh rather than percentages.
""")
D.source(C.MODEL_METRICS_FILE, C.SCENARIO_SUMMARY_FILE, C.BINDING_ALL_DAYS_FILE, C.AUDIT_LOG_FILE)

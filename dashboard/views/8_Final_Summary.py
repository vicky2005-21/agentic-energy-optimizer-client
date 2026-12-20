import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from src.utils import config as C
from src.utils.sources import info

D.header("Final summary",
         "Accuracy, savings and safety in one place, with each target from the proposal marked met or not met.")

mt = D.require(C.MODEL_METRICS_FILE, "python run_pipeline.py")
sm = D.require(C.SCENARIO_SUMMARY_FILE, "python run_pipeline.py")
pred = D.require(C.TEST_PREDICTIONS_FILE, "python run_pipeline.py", parse_dates=("timestamp",))
log = D.audit_log()
card = D.load_json(C.MODEL_CARD_FILE)
summary = D.load_json(C.RUN_SUMMARY_FILE)
rs = D.require(C.REALISED_SUMMARY_FILE, "python run_pipeline.py")
real = rs[(rs.scenario == "balanced") & (rs.execution == "plan with on-the-day correction")].iloc[0]

xg = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
lr = mt[(mt.role == "primary") & (mt.model == "linear_regression")].iloc[0]
act = sm[sm.baseline_type == "actual"].set_index("scenario")
bal, neu = act.loc["balanced"], act.loc["balanced_energy_neutral"]
n_days = int(bal["days"])

D.readout([
    ("Best model", "XGBoost", f"{card.get('primary_feature_set', '').replace('_', ' ')} features"),
    ("Forecast error (WAPE)", D.pct(xg["WAPE_pct"], 1), f"linear regression {lr['WAPE_pct']:.1f}%"),
    ("R squared", f"{xg['R2']:.3f}", f"linear regression {lr['R2']:.3f}"),
    ("Cost saving", D.pct(bal["cost_savings_pct_mean"]), f"{neu['cost_savings_pct_mean']:.1f}% with no change in energy used"),
    ("CO2 reduction", D.pct(bal["co2_reduction_pct_mean"], 2), f"{neu['co2_reduction_pct_mean']:.2f}% with no change in energy used"),
    ("Constraints", "All passed" if bal["days_all_constraints_pass"] == 100 else f"{bal['days_all_constraints_pass']:.0f}% of days",
     f"across {n_days} test days"),
])

a, b = st.columns(2)
w = pred.iloc[:24 * 7]
a.plotly_chart(D.line_chart(w, "timestamp", {"actual": ("Actual", D.INK), "pred_xgboost": ("XGBoost", D.OPT)},
                            "Forecast against actual, first test week", "kWh per hour", 320), width="stretch")
latest = log.iloc[0]
lf = D.load_csv(C.RUNS_DIR / latest["schedule_file"], ("timestamp",))
a2 = D.line_chart(lf.assign(hour=lf["timestamp"].dt.hour), "hour", {"baseline_kwh": ("Baseline", D.BASE), "optimized_kwh": ("Optimized", D.OPT)},
                  f"Baseline against optimized, {latest['date_optimized']}", "kWh per hour", 320)
b.plotly_chart(a2, width="stretch")

names = {"cost_only": "Cost only", "cost_heavy": "Cost heavy", "balanced": "Balanced", "carbon_heavy": "Carbon heavy",
         "carbon_only": "Carbon only", "balanced_energy_neutral": "Balanced, no energy change", "rule_based_peak_shaving": "Rule-based peak shaving"}
order = list(names)
s = act.loc[order]
fig = go.Figure()
fig.add_trace(go.Bar(x=[names[o] for o in order], y=s["cost_savings_pct_mean"], name="Cost saving %", marker_color=D.OPT))
fig.add_trace(go.Bar(x=[names[o] for o in order], y=s["co2_reduction_pct_mean"], name="CO2 reduction %", marker_color=D.CARBON))
fig.update_layout(title=f"Average saving by plan type over {n_days} test days", barmode="group", yaxis_title="Percent of baseline", hovermode="x unified")
st.plotly_chart(D.style(fig, 360), width="stretch")
st.caption("Weighting the plan toward cost gives the largest cost saving; weighting toward carbon gives the largest CO2 reduction. "
           "The optimizer beats the rule-based comparator, which also breaks an operating limit on some days.")

st.subheader("Does the plan work on the real day?")
D.readout([
    ("Real saving, plan made on the forecast", f"${real['realised_cost_savings_usd_per_day']:.2f} a day",
     f"{real['realised_cost_savings_pct']:.1f}% of the day's cost"),
    ("Share of the ideal kept", f"{real['share_of_perfect_saving_captured_pct']:.0f}%", "ideal = tomorrow known exactly"),
    ("Days that saved money", f"{real['days_with_real_saving_pct']:.0f}%", f"of {int(real['days'])} test days"),
    ("Days inside every limit", f"{real['days_all_limits_held_pct']:.0f}%", "after the on-the-day correction"),
])
st.caption("Details on the page Predict tomorrow, then measure.")

st.subheader("Proposal targets")
solver_ms = None
targets = pd.DataFrame([
    ("Forecast MAPE at most 9.7%", f"{xg['MAPE_pct']:.2f}%", xg["MAPE_pct"] <= 9.7),
    ("Forecast R squared at least 0.91", f"{xg['R2']:.3f}", xg["R2"] >= 0.91),
    ("Cost reduction of 12 to 18%", f"{bal['cost_savings_pct_mean']:.1f}%", bal["cost_savings_pct_mean"] >= 12),
    ("CO2 avoided at least 85 kg per day, from shifting alone", f"{neu['co2_avoided_kg_per_day']:.0f} kg per day", neu["co2_avoided_kg_per_day"] >= 85),
    ("No constraint violations", f"{bal['days_all_constraints_pass']:.0f}% of days clean", bal["days_all_constraints_pass"] == 100),
    ("No constraint violations when the plan is made on the forecast", f"{real['days_all_limits_held_pct']:.0f}% of days clean",
     real["days_all_limits_held_pct"] == 100),
], columns=["Target", "Result", "Met"])
targets["Status"] = targets["Met"].map({True: "Met", False: "Not met"})
st.dataframe(targets[["Target", "Result", "Status"]].style.map(
    lambda v: f"color: {D.PASS}; font-weight: 600" if v == "Met" else (f"color: {D.FAIL}; font-weight: 600" if v == "Not met" else ""), subset=["Status"]),
    hide_index=True, width="stretch")

D.note(f"<b>What this does not show.</b> {info(summary.get('data_source', ''))['about']} "
       "What the results do support: day-ahead forecasts beat simple baselines, the optimizer respects every limit on "
       "every test day, and the savings are accounted for hour by hour.")

st.subheader("Result summary")
rows = pd.DataFrame([
    ("Best forecasting model", f"XGBoost, {card.get('primary_feature_set', '')} features", "outputs/metrics/model_metrics.csv"),
    ("Forecast MAE / RMSE", f"{xg['MAE']:.1f} / {xg['RMSE']:.1f} kWh", "outputs/metrics/model_metrics.csv"),
    ("Real saving of plans made on the forecast", f"${real['realised_cost_savings_usd_per_day']:.2f} per day, "
     f"{real['share_of_perfect_saving_captured_pct']:.0f}% of the ideal", "outputs/optimization/realised_savings_summary.csv"),
    ("Average cost saving, balanced plan", f"{bal['cost_savings_pct_mean']:.2f}%  (${bal['cost_savings_usd_per_day']:.0f} per day)", "outputs/optimization/scenario_summary.csv"),
    ("Average CO2 avoided, balanced plan", f"{bal['co2_avoided_kg_per_day']:.0f} kg per day", "outputs/optimization/scenario_summary.csv"),
    ("Saving from moving load only", f"{neu['cost_savings_pct_mean']:.2f}% cost, {neu['co2_reduction_pct_mean']:.2f}% CO2", "outputs/optimization/scenario_summary.csv"),
    ("Runs in the audit log", str(len(log)), "outputs/audit_logs/audit_log.csv"),
], columns=["Result", "Value", "Source file"])
st.dataframe(rows, hide_index=True, width="stretch")
D.source(C.MODEL_METRICS_FILE, C.SCENARIO_SUMMARY_FILE, C.TEST_PREDICTIONS_FILE, C.AUDIT_LOG_FILE)

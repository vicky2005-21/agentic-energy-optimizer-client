"""Every term used on the website in plain words, and answers to the questions people usually ask."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.utils import config as C

D.header("Glossary and common questions",
         "Every technical word on this website explained in plain language, followed by the questions a client, "
         "examiner or plant engineer usually asks, with answers based on this project's own results.")

mt = D.require(C.MODEL_METRICS_FILE, "python run_pipeline.py")
lv = D.require(C.FORECAST_LEVELS_FILE, "python run_pipeline.py")
sm = D.require(C.SCENARIO_SUMMARY_FILE, "python run_pipeline.py")
rs = D.require(C.REALISED_SUMMARY_FILE, "python run_pipeline.py")
xg = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
xg_day = lv[(lv.model == "XGBoost") & (lv.level == "daily energy")].iloc[0]
naive = mt[mt.model == "naive_same_hour_last_week"].iloc[0]
act = sm[sm.baseline_type == "actual"].set_index("scenario")
bal, rule = act.loc["balanced"], act.loc["rule_based_peak_shaving"]
real = rs[(rs.scenario == "balanced") & (rs.execution == "plan with on-the-day correction")].iloc[0]

# ---- glossary ---------------------------------------------------------------------------------
st.subheader("Glossary")
G = {
    "Energy and the grid": [
        ("kW (kilowatt)", "Power: how fast electricity is being used at a moment."),
        ("kWh (kilowatt-hour)", "Energy: how much electricity was used. 100 kW for one hour = 100 kWh. Bills and this "
         "project count kWh per hour."),
        ("Load", "The electricity a plant is using. 'Load profile' = its load hour by hour."),
        ("Day-ahead price", "The wholesale price for each hour of tomorrow, set by an auction the day before. Can be "
         "negative when there is too much wind and solar."),
        ("Carbon intensity", "Grams of CO2 released per kWh taken from the grid at that hour. Low when wind, solar, "
         "hydro or nuclear supply most of the power; high when coal and gas do."),
        ("Generation mix", "Which power plants supply the grid in an hour (wind, solar, coal, gas ...)."),
        ("Emission factor", "CO2 per kWh for one type of power plant over its life cycle (IPCC values, e.g. lignite "
         "about 1,050 g, wind about 11 g)."),
        ("Load shifting", "Moving part of the energy use to other hours without changing how much is produced."),
        ("Peak demand / peak cap", "The highest load in any hour, and the limit agreed with the supplier or set by the "
         "connection."),
    ],
    "Plant and limits": [
        ("Operating mode / load period", "Light, medium or maximum load: a fixed daily schedule in the steel dataset."),
        ("Continuous vs batch load", "Continuous: the slow, steady base. Batch: the pulses on top. Split from the total "
         "with a 24-hour trailing average."),
        ("Minimum / maximum operating load", "The lowest load equipment can run at, and the most it can take."),
        ("Ramp limit", "How much the load may change from one hour to the next."),
        ("Shiftable (movable) share", f"The part of each hour's load allowed to move: {C.SHIFT_FRACTION:.0%} here."),
        ("Energy band", f"The day's total energy must stay within ±{C.ENERGY_TOLERANCE:.0%} of the original, so "
         "production is preserved."),
        ("Planned shutdown day", "A day the plant is mostly closed (holiday, maintenance). Reconstructed from the data."),
    ],
    "Forecasting": [
        ("Forecast / day-ahead forecast", "A prediction of each hour of tomorrow's load, made with information "
         "available today."),
        ("Feature (input)", "A number the model is given to make its prediction, e.g. the load at the same hour "
         "yesterday."),
        ("Lag", "A past value: 'lag 24' = 24 hours ago, 'lag 168' = one week ago."),
        ("Rolling mean", "The average over a moving window, e.g. the last 24 hours."),
        ("Data leakage", "Accidentally giving the model information it could not have at forecast time. Makes "
         "results look better than they are; prevented and tested for here."),
        ("Training / validation / test", "Learn on training data, choose the set-up on validation data, report on "
         "test data that was never used before."),
        ("Walk-forward validation", "Train up to a date, test on the next weeks, move forward and repeat, so the model "
         "is always tested on the future."),
        ("Linear regression", "One weighted sum of the inputs. Simple and transparent."),
        ("XGBoost", "Hundreds of small decision trees, each correcting the previous ones. Good at non-linear patterns."),
        ("Hyperparameters", "Settings of a model chosen before training, e.g. tree depth and number of trees."),
        ("Log target", "The model learns log(1 + load) and converts back, so quiet and busy hours count more evenly."),
        ("Naive baseline", "A simple rule such as 'same hour last week'. A model must beat it to be useful."),
        ("Feature importance", "How much each input helped XGBoost reduce its error."),
    ],
    "Accuracy measures": [
        ("Error / residual", "Actual minus forecast for one hour."),
        ("MAE", "Mean absolute error: the average size of the miss, in kWh."),
        ("RMSE", "Root mean squared error: like MAE but large misses count more, in kWh."),
        ("WAPE", "Total miss divided by total energy, in %. The main measure here."),
        ("MAPE", "Average of each hour's percentage miss. Misleading when loads are near zero."),
        ("R² (R squared)", "Share of the load's variation the model explains; 1 is perfect, 0 is no better than the "
         "average."),
        ("Bias", "Average of forecast minus actual; positive means the forecast is usually too high."),
    ],
    "Optimization": [
        ("Optimization", "Finding the best choice among all choices allowed by the rules."),
        ("Decision variables", "What the optimizer chooses: the 24 hourly loads of the day."),
        ("Objective", f"What is minimized: {C.ALPHA_COST:.0%} × normalised cost + {C.BETA_CARBON:.0%} × normalised CO2."),
        ("Constraint", "A rule the answer must obey (seven families here)."),
        ("Linear program (LP)", "An optimization where the objective and all rules are straight-line formulas. Can be "
         "solved exactly and fast, with a proof that the answer is the best."),
        ("Solver (Clarabel, SCS)", "The program that solves the LP. Clarabel is the default; SCS is the back-up."),
        ("Feasible / infeasible", "Whether any answer satisfies all rules. If not, the original schedule is kept."),
        ("Binding constraint", "A limit the best plan presses against; loosening it would allow more savings."),
        ("Shadow price (dual value)", "How much the objective would improve per unit of loosening a binding limit."),
        ("Relaxation re-solve", "Loosening one limit by 10% and solving again, to measure in dollars what it costs."),
        ("Rule-based comparator", "A rule of thumb ('move evening load to the night') to compare the optimizer with."),
    ],
    "System and results": [
        ("Agent", "Here: an ordinary Python program with one job. No chatbot or language model."),
        ("Orchestrator", "The code that runs the agents in order and retries if the safety check fails."),
        ("Audit log", "One row per recommendation: who/when, inputs' fingerprint, settings, results, verdict."),
        ("Input hash (SHA-256)", "A fingerprint of the inputs; identical inputs always give the identical fingerprint."),
        ("Promised / real / ideal saving", "Promised: what the plan expects on the forecast. Real: what it saves on the "
         "actual day. Ideal: what a perfect forecast would allow."),
        ("On-the-day correction", "Changing the planned moves as little as possible so every limit holds on the real load."),
        ("Share of ideal kept", "Real saving ÷ ideal saving: how much of the perfect-forecast saving survives."),
    ],
}
q = st.text_input("Search the glossary", placeholder="e.g. RMSE, ramp, shadow price")
for group, items in G.items():
    rows = [(t, d) for t, d in items if not q or q.lower() in (t + d).lower()]
    if rows:
        st.markdown(f"**{group}**")
        st.dataframe(pd.DataFrame(rows, columns=["Term", "Meaning"]), hide_index=True, width="stretch")
if q and not any(q.lower() in (t + d).lower() for items in G.values() for t, d in items):
    st.info("No term matches. Try a shorter word.")

# ---- questions -----------------------------------------------------------------------------------
st.subheader("Common questions")
QA = [
    ("Is this real data?",
     "Yes. The load is a real steel plant (UCI dataset 851, 2018, 15-minute readings), prices are real German day-ahead "
     "prices for 2018, and carbon intensity is computed from the real German generation mix. Ten more real factories "
     "are on 'Try it on any plant's data'. The operating limits are derived from the load, because the plant's real "
     "limits are not published."),
    ("Why German prices for a Korean plant?",
     "The plant's own tariff and grid carbon data are not public. Germany publishes hourly prices and generation mix "
     "openly, and its prices move strongly through the day, which is exactly what scheduling uses. The result shows "
     "what such a plant could save under a real, dynamic market."),
    ("How accurate is the forecast?",
     f"Hour by hour it misses about {xg['WAPE_pct']:.0f}% of the energy (WAPE), and {xg_day['WAPE_pct']:.0f}% of each "
     f"day's total. Average miss {xg['MAE']:.0f} kWh per hour; R² {xg['R2']:.2f}. The simple 'same hour last week' "
     f"rule misses {naive['WAPE_pct']:.0f}%. See 'Forecasting results' for every measure explained."),
    ("Why not a higher R²?",
     "Hourly load of a steel plant one day ahead is partly unpredictable: orders, breakdowns and shift changes are not in "
     "the data. The biggest misses were shutdown days and the slow end of the year. The plant's own production plan "
     "would be the biggest improvement. The model was not tuned on the test data to make the number look better."),
    ("Does a forecast error ruin the plan?",
     f"No. Plans made on the forecast and measured on the real day keep {real['share_of_perfect_saving_captured_pct']:.0f}% "
     f"of the ideal saving, save money on {real['days_with_real_saving_pct']:.0f}% of days and keep every limit on "
     f"{real['days_all_limits_held_pct']:.0f}% of days. See 'Predict tomorrow, then measure'."),
    ("How much does it save?",
     f"Balanced plan: {bal['cost_savings_pct_mean']:.1f}% of the electricity cost and {bal['co2_reduction_pct_mean']:.1f}% "
     f"of CO2 on average per test day, with every limit held. The rule of thumb saves {rule['cost_savings_pct_mean']:.1f}% "
     f"and breaks a limit on {100 - rule['days_all_constraints_pass']:.0f}% of days."),
    ("Is the saving only from using less electricity?",
     "No. The carbon accounting agent splits every saving into the part from moving load to better hours and the part "
     "from using up to 2% less energy. A version that keeps total energy exactly the same is also reported."),
    ("Why a linear program and not AI for the scheduling?",
     "Because the rules are hard limits and the answer must be provably the best and explainable. A linear program "
     "gives the exact optimum in milliseconds, tells which limit holds the saving back, and never breaks a rule. "
     "Machine learning is used where it fits: forecasting."),
    ("What does 'agent' mean here? Is there an LLM?",
     "No language model is used. An agent is a Python module with one job (data, forecast, optimize, check, account, "
     "record, show, report), coordinated by an orchestrator that retries when the safety check fails."),
    ("Can it control the plant?",
     "No, by design. It recommends; a person approves. Every recommendation is checked independently and logged."),
    ("Can it work for another factory?",
     "Yes. Upload a CSV of meter readings on 'Try it on any plant's data' (format and templates are on that page). "
     "With the plant's real limits, flexible loads and tariff, the answer becomes site-specific."),
    ("How long does it take to run?",
     "The full pipeline (all nine agents, all test days, all experiments) takes about 75 seconds on a laptop. One day's "
     "plan is solved in well under a second; an uploaded file runs in a few seconds."),
    ("How do you know the results are trustworthy?",
     "30 automated tests check, among other things, that no input uses future information, that model selection never "
     "touches the test set, that every plan passes all limits and that forecast-based plans still hold on the real day. "
     "Every number on this website is read from the files the pipeline writes."),
    ("What are the main limitations?",
     "Limits and flexibility are derived from data, not from the plant; the shutdown calendar is reconstructed; one year "
     "of history; German market data stand in for the plant's own tariff. See 'Limitations and next steps'."),
]
for qq, a in QA:
    with st.expander(qq):
        st.markdown(a)
D.source(C.MODEL_METRICS_FILE, C.SCENARIO_SUMMARY_FILE, C.REALISED_SUMMARY_FILE)

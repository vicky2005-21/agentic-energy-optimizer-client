"""Generate the complete project guide as an IEEE-style (two-column) PDF.

    python scripts/generate_project_guide_pdf.py

Output: report/Project_Complete_Guide.pdf
Tables of results are read from the files the pipeline wrote, so re-running this
script after `python run_pipeline.py` refreshes them.
"""
from __future__ import annotations

import json

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors

from ieee_layout import *  # noqa: F401,F403  (styles, layout helpers, paths)

PDF_PATH = ROOT / "report" / "Project_Complete_Guide.pdf"
TITLE = ("An Agentic Pipeline for Day-Ahead Load Forecasting and Cost- and Carbon-Aware "
         "Load Scheduling in a Chemical Facility: Complete Technical Guide")
AUTHOR_LINES = ["ENGR 295A Graduate Master's Project", "Vertex Digital Solutions"]


# --------------------------------------------------------------------------- #
# data read from the pipeline's own output files                               #
# --------------------------------------------------------------------------- #
card = json.load(open(ROOT / "models" / "model_card.json"))
runsum = json.load(open(OUT / "agentic_run_summary.json"))
optsum = json.load(open(OUT / "optimization" / "optimization_summary.json"))
dq = pd.read_csv(OUT / "metrics" / "data_quality_summary.csv").set_index("metric")["value"]
mt = pd.read_csv(OUT / "metrics" / "model_metrics.csv")
wf = pd.read_csv(OUT / "metrics" / "walk_forward_metrics.csv")
ab = pd.read_csv(OUT / "metrics" / "feature_set_ablation.csv").set_index("feature_set")
fi = pd.read_csv(OUT / "metrics" / "xgboost_feature_importance.csv")
sm = pd.read_csv(OUT / "optimization" / "scenario_summary.csv")
att = pd.read_csv(OUT / "optimization" / "binding_attribution_all_days.csv")
att_day = pd.read_csv(OUT / "optimization" / "binding_constraint_attribution.csv")
sched = pd.read_csv(OUT / "optimization" / "optimized_schedule.csv", parse_dates=["timestamp"])
cons = pd.read_csv(OUT / "optimization" / "constraint_report.csv")
acct = pd.read_csv(OUT / "optimization" / "carbon_accounting_summary.csv").iloc[0]
audit = pd.read_csv(OUT / "audit_logs" / "audit_log.csv")
sens = pd.read_csv(OUT / "optimization" / "shiftable_share_sensitivity.csv")
bench = pd.read_csv(OUT / "optimization" / "solver_benchmark.csv")
ds = pd.read_csv(ROOT / "data" / "processed" / "final_energy_process_dataset.csv", nrows=1).iloc[0]

xg = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
lr = mt[(mt.role == "primary") & (mt.model == "linear_regression")].iloc[0]
act = sm[sm.baseline_type == "actual"].set_index("scenario")
fc = sm[sm.baseline_type == "forecast"].set_index("scenario")
bal, neu, rule = act.loc["balanced"], act.loc["balanced_energy_neutral"], act.loc["rule_based_peak_shaving"]
NDAYS = int(bal["days"])
DEMO = runsum["demo_date"]

# =========================================================================== #
# TITLE BLOCK, ABSTRACT, INDEX TERMS                                           #
# =========================================================================== #
story.append(Paragraph(TITLE, S["title"]))
story.append(Spacer(1, 12))
story.append(Paragraph(AUTHOR_LINES[0], S["author"]))
for a in AUTHOR_LINES[1:]:
    story.append(Paragraph(a, S["affil"]))
story.append(Spacer(1, 18))

col.append(Paragraph(
    "<i>Abstract</i>—This guide documents, step by step, a nine-stage software pipeline that forecasts the hourly "
    "electricity load of a chemical facility one day ahead and then recommends a 24-hour schedule that lowers "
    "electricity cost and Scope 2 carbon emissions while respecting seven operating limits. Every stage (called "
    "an agent) is described in full: what it reads, the exact calculation it performs, what it writes, and how "
    "its output is used by the next stage. The base load is a public household dataset rescaled to plant size; "
    f"price, carbon intensity and operating limits are simulated. On {int(dq['rows']):,} hourly records and "
    f"{NDAYS} test days, the gradient-boosted forecaster reaches a mean absolute percentage error of "
    f"{xg['MAPE_pct']:.1f}% (R<super>2</super> = {xg['R2']:.2f}), which beats naive baselines but misses the proposal "
    f"target. The linear-programming scheduler saves {bal['cost_savings_pct_mean']:.1f}% of cost and "
    f"{bal['co2_reduction_pct_mean']:.1f}% of CO<sub>2</sub> on average with balanced weights "
    f"({neu['cost_savings_pct_mean']:.1f}% and {neu['co2_reduction_pct_mean']:.1f}% with no change in total energy), "
    "passes all constraint checks on every test day, and solves in about 4 ms. A binding-constraint attribution "
    "step, based on dual values and counterfactual re-solves, shows that load flexibility is the limit that "
    "holds savings back. All result tables are read directly from the files the pipeline produced. "
    "Limitations found during a close reading of the code are listed at the end.", S["abstract"]))
col.append(Paragraph(
    "<i>Index Terms</i>—Day-ahead load forecasting, demand-side management, load shifting, linear programming, "
    "shadow prices, carbon accounting, XGBoost, decision support, audit trail.", S["abstract"]))

# =========================================================================== #
# 1. ONE PAGE                                                                  #
# =========================================================================== #
h1("1. The project in one page")
p("A chemical plant uses a lot of electricity. The price of electricity changes during the day (cheap at night, "
  "expensive in the early evening), and so does how 'dirty' the grid is (how many grams of CO2 are emitted for "
  "each kWh). If part of the plant's load can be moved from expensive, dirty hours to cheap, clean hours, the "
  "plant pays less and emits less, without producing less.")
p("This project builds a software system that does exactly that, one day ahead:")
steps([
    "<b>Forecast</b> the plant's electricity use for each of the next 24 hours.",
    "<b>Optimize</b>: find the 24-hour schedule that minimises a weighted mix of cost and carbon, while staying "
    "inside seven operating limits (minimum load, maximum load, peak cap, ramp rate, how much load can be shifted, "
    "and a daily energy band in both directions).",
    "<b>Check</b> the proposed schedule again with a separate piece of code that does not trust the optimizer.",
    "<b>Account</b> for the result in dollars and kilograms of CO2, hour by hour.",
    "<b>Log</b> every recommendation in an audit file.",
    "<b>Show</b> everything on an 8-page dashboard so a person can review and approve the plan.",
])
p("The system only <b>recommends</b>. It never controls equipment. A person reviews each plan.")
h2("The headline results")
tc("Headline results")
tbl(["Question", "Answer"], [
    ["How much data?", f"{int(dq['rows']):,} hourly rows, {dq['start'][:10]} to {dq['end'][:10]}"],
    ["How good is the forecast?",
     f"XGBoost: MAPE {xg['MAPE_pct']:.1f}%, R2 {xg['R2']:.2f}. Better than the simple baselines, but far from "
     "the proposal target (MAPE 9.7%, R2 0.91)."],
    ["How much does the schedule save?",
     f"Balanced plan: {bal['cost_savings_pct_mean']:.1f}% cost and {bal['co2_reduction_pct_mean']:.1f}% CO2 on average "
     f"over {NDAYS} test days. With no change in total energy: {neu['cost_savings_pct_mean']:.1f}% cost, "
     f"{neu['co2_reduction_pct_mean']:.1f}% CO2 ({neu['co2_avoided_kg_per_day']:.0f} kg CO2 per day)."],
    ["Does it ever break a limit?", f"No. {bal['days_all_constraints_pass']:.0f}% of the {NDAYS} test days pass all seven checks."],
    ["How fast is it?", "About 4 milliseconds to solve one day."],
    ["Is the data real plant data?",
     "No. The base load is a real public household dataset (UCI) [1] rescaled to plant size. Price, carbon intensity, "
     "temperature, production mode and the operating limits are simulated."],
], [1.6, 5.3])
note("The word 'agent' in this project means <b>a Python module with one clear job</b>. The agents are not "
     "AI chatbots and they do not make independent decisions. They run one after another in a fixed order, and "
     "each one writes files that the next one reads.", "What 'agent' means here")

# =========================================================================== #
# 2. WORDS                                                                     #
# =========================================================================== #
h1("2. Words you need to know")
p("These terms are used throughout the guide. Each is explained in plain language.")
tc("Glossary of terms")
tbl(["Term", "Meaning"], [
    ["kWh", "Kilowatt-hour: a unit of energy. In this project every row is one hour, so 'load in kWh' means the energy used in that hour."],
    ["Load", "How much electricity the plant is using."],
    ["Baseline", "The load the plant would have had if nothing was changed. The optimizer moves load relative to this. "
                 "It can be the <b>actual</b> load of that day or the <b>forecast</b> for that day."],
    ["Day-ahead", "The plan for tomorrow is made today. So only information that is at least 24 hours old may be used."],
    ["Feature", "An input column the forecasting model looks at (for example 'load at the same hour yesterday')."],
    ["Lag", "A past value. 'lag 24' = the value 24 hours earlier."],
    ["Leakage", "Accidentally giving the model information it would not really have at prediction time. It makes results look better than they are."],
    ["Train / test split", "The model learns from the first 80% of the timeline (train) and is scored on the last 20% (test), which it has never seen."],
    ["Walk-forward validation", "Repeated train-then-test rounds that always train on the past and test on the next block of time."],
    ["MAE", "Mean Absolute Error: the average size of the miss, in kWh."],
    ["RMSE", "Root Mean Squared Error: like MAE but large misses count more."],
    ["MAPE", "Mean Absolute Percentage Error: the average miss as a percentage of the true value."],
    ["R2 (R squared)", "Share of the ups and downs in the data that the model explains. 1 = perfect, 0 = no better than always guessing the average, negative = worse than that."],
    ["XGBoost", "A machine-learning model that combines many small decision trees. The main forecasting model here."],
    ["Linear regression", "The simplest model: a weighted sum of the inputs. Used as a reference."],
    ["LP (linear program)", "An optimisation problem where the goal and all the rules are straight-line (linear) formulas. These can be solved exactly and very fast."],
    ["Constraint", "A rule the schedule must obey (for example 'never go above the peak cap')."],
    ["Binding constraint", "A rule the schedule is pressed right up against. It is the rule that is stopping further savings."],
    ["Dual value / shadow price", "A number the solver gives for each rule: how much the goal would improve if that rule were loosened a tiny bit. Zero means the rule is not holding anything back."],
    ["Counterfactual relaxation", "Solving the same day again with one rule loosened, to see how much more could have been saved."],
    ["Alpha, beta", "The weights on cost (alpha) and carbon (beta) in the goal. They are rescaled so they add up to 1."],
    ["Carbon intensity", "Grams of CO2 emitted per kWh of grid electricity in a given hour."],
    ["Scope 2 emissions", "Emissions caused by the electricity a site buys."],
    ["Shiftable share", "The fraction of an hour's load that is allowed to move (20% by default)."],
    ["Energy band / tolerance", "The total energy for the day must stay within plus or minus 2% of the baseline total."],
    ["Energy-neutral", "A plan with tolerance 0: total daily energy is exactly the same as the baseline. All savings then come only from moving load in time."],
    ["Audit log", "A file with one row for every recommendation ever produced."],
], [1.5, 5.4])

# =========================================================================== #
# 3. BIG PICTURE                                                               #
# =========================================================================== #
h1("3. The big picture: how everything connects")
p("One command, <b>python run_pipeline.py</b>, runs the whole system from raw data to final report. "
  "Fig. 1 shows the order. The top row is the main pipeline. The bottom row is what happens inside one "
  "recommendation run (the 'orchestrator' loop), which is used both by the pipeline and by the dashboard button.")


def flow():
    d = Drawing(496, 215)

    def box(x, y, w, h, title, sub, fill=colors.white, stroke=BLACK):
        d.add(Rect(x, y, w, h, fillColor=fill, strokeColor=stroke, strokeWidth=1))
        d.add(Rect(x, y + h - 3, w, 3, fillColor=stroke, strokeColor=stroke))
        d.add(String(x + w / 2, y + h - 17, title, fontName="Times-Bold", fontSize=7.6, fillColor=INK, textAnchor="middle"))
        for i, s in enumerate(sub):
            d.add(String(x + w / 2, y + h - 28 - 9 * i, s, fontName="Times-Roman", fontSize=6.6, fillColor=STEEL, textAnchor="middle"))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=INK, strokeWidth=1))
        if y1 == y2:
            s = 1 if x2 > x1 else -1
            d.add(Polygon([x2, y2, x2 - 5 * s, y2 + 3, x2 - 5 * s, y2 - 3], fillColor=INK, strokeColor=INK))
        else:
            s = 1 if y2 > y1 else -1
            d.add(Polygon([x2, y2, x2 - 3, y2 - 5 * s, x2 + 3, y2 - 5 * s], fillColor=INK, strokeColor=INK))

    w, gap, y = 72, 12.8, 150
    top = [("1 Data", ["clean + simulate", "34,589 hours"]), ("2 Features", ["lags, calendar", ">= 24 h old"]),
           ("3 Forecasting", ["XGBoost + LR", "80/20 split"]), ("4 Optimization", ["multi-day study", f"{NDAYS} days x 7 plans"]),
           ("Demo-day run", ["orchestrator", "3 logged runs"]), ("9 Report", ["figures +", "results summary"])]
    xs = [i * (w + gap) for i in range(6)]
    for x, (t, s) in zip(xs, top):
        box(x, y, w, 52, t, s)
    for i in range(5):
        arrow(xs[i] + w, y + 26, xs[i + 1], y + 26)

    d.add(String(0, 118, "Inside one recommendation run (src/agents/orchestrator.py):", fontName="Times-Bold",
                 fontSize=8, fillColor=INK))
    y2, w2, gap2 = 50, 86, 16.5
    low = [("4 Optimize one day", ["solve the LP", "duals + attribution"]), ("6 Constraint safety", ["re-check 7 limits", "PASS / FAIL"]),
           ("5 Carbon accounting", ["dollars and kg CO2", "shift vs less energy"]), ("Save run files", ["schedule, checks,", "attribution CSVs"]),
           ("7 Audit log", ["append one row", "id, hash, verdict"])]
    xs2 = [i * (w2 + gap2) for i in range(5)]
    for x, (t, s) in zip(xs2, low):
        box(x, y2, w2, 52, t, s, fill=PALE, stroke=GREY)
    for i in range(4):
        arrow(xs2[i] + w2, y2 + 26, xs2[i + 1], y2 + 26)
    # retry loop
    d.add(Line(xs2[1] + w2 / 2, y2, xs2[1] + w2 / 2, y2 - 16, strokeColor=GREY, strokeWidth=1))
    d.add(Line(xs2[1] + w2 / 2, y2 - 16, xs2[0] + w2 / 2, y2 - 16, strokeColor=GREY, strokeWidth=1))
    arrow(xs2[0] + w2 / 2, y2 - 16, xs2[0] + w2 / 2, y2)
    d.add(String(xs2[0] + w2 / 2 + 6, y2 - 28, "if FAIL: shift share x 0.8 and solve again (max 3 attempts)",
                 fontName="Times-Italic", fontSize=6.8, fillColor=GREY))
    d.add(String(xs2[4] + w2 / 2, y2 - 14, "8 Dashboard reads all files", fontName="Times-Italic", fontSize=6.8,
                 fillColor=STEEL, textAnchor="middle"))
    return d


figure(flow(), "Order of execution. Numbers match the nine agents in the README.")

h2("3.1 The nine agents at a glance")
tc("The nine agents with their inputs and outputs")
tbl(["#", "Agent", "Code file", "Reads", "Writes"], [
    ["1", "Data", "src/agents/data_agent.py", "data/raw/household_power_consumption.txt",
     "final_energy_process_dataset.csv, simulated_signals.csv, data_quality_summary.csv, data_dictionary.csv"],
    ["2", "Feature engineering", "src/agents/feature_agent.py", "final_energy_process_dataset.csv",
     "model_features.csv, feature_columns.json"],
    ["3", "Forecasting", "src/agents/forecasting_agent.py", "model_features.csv, feature_columns.json",
     "6 model .pkl files, model_card.json, test_predictions.csv, model_metrics.csv, walk_forward_metrics.csv, "
     "feature_set_ablation.csv, xgboost_feature_importance.csv, 5 figures"],
    ["4", "Optimization", "src/agents/optimization_agent.py (+ experiments.py)", "dataset + test_predictions.csv",
     "multi_day_results.csv, scenario_summary.csv, binding_attribution_by_day.csv, binding_attribution_all_days.csv"],
    ["5", "Carbon accounting", "src/agents/carbon_agent.py", "a solved schedule", "carbon_accounting_summary.csv"],
    ["6", "Constraint safety", "src/agents/constraint_agent.py", "a solved schedule", "constraint_report.csv"],
    ["7", "Audit log", "src/agents/audit_agent.py", "run details", "audit_log.csv (one new row per run)"],
    ["8", "Dashboard", "dashboard/app.py + 8 pages", "all of the files above", "nothing, except a new audit row when the button is pressed"],
    ["9", "Report", "src/agents/report_agent.py", "all metric files", "6 EDA figures, report/results_summary.md"],
], [0.25, 1.0, 1.7, 1.75, 2.2])
p("Two more files tie the agents together: <b>src/agents/orchestrator.py</b> (runs agents 4, 6, 5 and 7 in a loop "
  "for one day) and <b>run_pipeline.py</b> (runs everything in order).")

h2("3.2 Folder map")
code("""
agentic_energy_optimizer/
  run_pipeline.py            runs the whole pipeline end to end
  requirements.txt           the 9 Python libraries needed
  README.md                  short project description
  src/
    utils/config.py          every path and every setting in one place
    agents/
      data_agent.py          Agent 1
      feature_agent.py       Agent 2
      forecasting_agent.py   Agent 3
      optimization_agent.py  Agent 4 (the LP, duals, attribution, rule-based comparator)
      experiments.py         Agent 4 run over every test day
      carbon_agent.py        Agent 5
      constraint_agent.py    Agent 6
      audit_agent.py         Agent 7
      orchestrator.py        one recommendation run (4 -> 6 -> 5 -> 7)
      report_agent.py        Agent 9
      conference_experiments.py   extra studies (not part of run_pipeline.py)
  dashboard/
    app.py                   Agent 8 entry point
    common.py                shared styling, loaders and chart helpers
    pages/1..8_*.py          the eight pages
  data/raw/                  the UCI text file (127 MB)
  data/processed/            dataset and feature files
  data/simulated/            the simulated columns on their own
  models/                    trained models + model_card.json
  outputs/metrics|figures|predictions|optimization|audit_logs/
  report/                    written reports (markdown + PDF)
  scripts/                   PDF generators (including the one that made this guide)
  tests/test_pipeline.py     15 automated checks
""")

# =========================================================================== #
# 4. CONFIG                                                                    #
# =========================================================================== #
h1("4. The settings file (src/utils/config.py)")
p("Every agent and every dashboard page imports this one file. It holds all folder and file paths and all the "
  "numbers that control the project. Changing a value here changes it everywhere.")
tc("Project-wide settings in config.py")
tbl(["Setting", "Value", "What it controls"], [
    ["RANDOM_SEED", "42", "Makes the simulated signals and the models repeatable: the same run gives the same numbers."],
    ["TARGET_COL", "energy_load_kwh", "The column the forecast predicts."],
    ["PLANT_MEAN_KWH", "900", "The household series is multiplied so its average becomes 900 kWh per hour (plant size)."],
    ["GENERATED_START / GENERATED_HOURS", "2025-01-01, 8,760", "Only used if the UCI file is missing: one generated year is used instead."],
    ["TRAIN_FRACTION", "0.80", "First 80% of rows = training, last 20% = test. Never shuffled."],
    ["WALK_FORWARD_FOLDS", "5", "Number of validation rounds."],
    ["WALK_FORWARD_START_FRACTION", "0.50", "The validation rounds start half way through the data and stay inside the training part."],
    ["FORECAST_HORIZON_H", "24", "Day-ahead: lag features must be at least 24 hours old."],
    ["ALPHA_COST / BETA_CARBON", "0.5 / 0.5", "Default weights: cost and carbon count equally ('balanced')."],
    ["SHIFT_FRACTION", "0.20", "Each hour may move at most 20% above or below its baseline."],
    ["ENERGY_TOLERANCE", "0.02", "Daily energy must stay within plus or minus 2% of the baseline day."],
    ["RELAX_STEP", "0.10", "How much a limit is loosened (10%) in the 'what if' attribution test."],
    ["BINDING_THRESHOLD", "0.01", "The safety agent calls a limit 'binding' when the plan is within 1% of it."],
    ["SCENARIOS", "5 pairs", "cost_only (1, 0), cost_heavy (0.75, 0.25), balanced (0.5, 0.5), carbon_heavy (0.25, 0.75), carbon_only (0, 1)."],
    ["CONSTRAINT_FAMILIES", "7 names", "min_operating_load, max_operating_load, peak_cap, daily_energy_budget, ramp_limit, shiftable_load, production_preservation."],
], [2.0, 1.2, 3.7])
p("The function <b>ensure_dirs()</b> creates every output folder if it does not exist. Each agent calls it first.")

# =========================================================================== #
# 5. DATA AGENT                                                                #
# =========================================================================== #
h1("5. Agent 1 - Data Agent")
p("<b>Job:</b> build one clean hourly table that looks like a chemical plant's energy history, with price, carbon "
  "and operating limits attached. <b>File:</b> src/agents/data_agent.py. <b>Main function:</b> build_dataset().")

h2("5.1 Where the data comes from")
p("The starting point is the <b>UCI Individual Household Electric Power Consumption</b> dataset [1] "
  "(data/raw/household_power_consumption.txt, 127 MB). It is one house measured every minute for almost four "
  "years. It is real data, but it is a house, not a factory. No real chemical-plant data is used anywhere in the "
  "project, and the code and reports say so.")
p("If that file is missing, the agent switches to a fully generated year of data (daily, weekly and seasonal "
  "cycles plus noise) and labels the dataset <b>generated_base_load</b>. The current results use the real UCI "
  "file, labelled <b>uci_household_scaled</b>.")

h2("5.2 Step by step (UCI path)")
steps([
    "<b>Read</b> three columns: Date, Time and Global_active_power (kW). Missing readings are written as '?' in "
    "the file and are turned into empty values.",
    "<b>Build the timestamp</b> from Date + Time. Rows with an unreadable timestamp are dropped. Duplicate "
    "timestamps are dropped (first one kept). Rows are sorted in time order.",
    "<b>Resample to hourly</b>: the 60 one-minute readings of each hour are averaged. An average of kW over one "
    "hour equals the kWh used in that hour.",
    "<b>Fill gaps</b>: short gaps (up to 6 hours) are filled with the last known value; anything left is filled "
    "by drawing a straight line between the neighbours.",
    "<b>Cap outliers</b>: values are limited to the range 0 to (mean + 4 standard deviations).",
    "<b>Rescale to plant size</b>: every value is multiplied by the same factor so the average becomes 900 kWh "
    "per hour.",
    "<b>Simulate temperature and production mode</b> (Section V-C).",
    "<b>Split the load into two parts</b>: a slow 'continuous' part and a spiky 'batch' part (Section V-D).",
    "<b>Add derived process columns</b>, a simulated <b>price</b> and a simulated <b>carbon intensity</b> "
    "(Sections V-E to V-G).",
    "<b>Compute the operating limits</b> from the load itself (Section V-H).",
    "<b>Final clean-up</b>: drop duplicates, sort, round numbers to 4 decimals, save.",
])

h2("5.3 Simulated temperature and production mode")
p("<b>Temperature</b> (ambient_temp_c) is a formula, not a measurement:")
code("temp = 18 + 10 x sin(yearly cycle) + 4 x sin(daily cycle) + slow random drift")
p("The yearly cycle makes summer warm and winter cold, the daily cycle makes afternoons warmer than nights, and "
  "the drift is an AR(1) process (each hour keeps 97% of the previous hour's drift and adds a little new noise).")
p("<b>Production mode</b> is chosen once per day:")
bl(["Saturday and Sunday: always <b>normal</b>.",
    "Weekdays: 22% chance of <b>high_demand</b>, 8% chance of <b>startup</b>, otherwise <b>normal</b>.",
    "Mondays: after that draw, a further 50% chance of being set to <b>startup</b>.",
    "Result in the dataset: about 75% normal, 14% high_demand, 11% startup."])
note("On the UCI path, temperature and production mode are generated <b>independently of the load</b>. The load "
     "comes from the household file and is not changed by them. So these two columns exist to make the dataset "
     "look like a plant, but they carry no real information about the load. (On the generated-data path they do "
     "drive the load.)", "Important detail")

h2("5.4 Splitting the load into continuous and batch parts")
code("""
continuous_load = 0.65 x (24-hour moving average of total load, centred on the current hour)
batch_load      = total load - continuous_load     (never below 0)
energy_load_kwh = continuous_load + batch_load     (this becomes the final 'total')
""")
p("The idea: a plant has steady equipment (reactors, compressors) and pulsed equipment (batch separators, "
  "dryers). The smooth 65% share stands for the steady part and whatever sticks out above it stands for the "
  "pulsed part. Because batch load cannot go below zero, the final total is a little higher than the rescaled "
  f"series: the average ends up at <b>{float(dq['avg_energy_load_kwh']):,.0f} kWh per hour</b> rather than exactly 900.")

h2("5.5 Derived process columns")
tc("Derived process columns")
tbl(["Column", "Formula", "Meaning"], [
    ["process_load_index", "total / median of total", "Load relative to a typical hour (1.0 = typical)."],
    ["batch_active", "1 if batch > 25% of the largest batch value", "Flag: a batch is running."],
    ["reactor_load_pct", "100 x continuous / its 99th percentile (0 to 100)", "How loaded the 'reactor' is."],
    ["separator_load_pct", "100 x batch / its 99th percentile (0 to 100)", "How loaded the 'separator' is."],
    ["compressor_load_pct", "100 x total / its 99th percentile (0 to 100)", "How loaded the 'compressor' is."],
], [1.6, 2.9, 2.4])
p("These five columns describe the <b>current</b> hour, so they would not be known a day ahead. They are stored "
  "for the dashboard but are deliberately <b>never</b> used as forecasting inputs.")

h2("5.6 Simulated electricity price (time-of-use tariff)")
tc("Simulated time-of-use base price")
tbl(["Hours", "Base price ($/kWh)", "Comment"], [
    ["00:00 - 05:59", "0.065", "Night: cheapest"],
    ["06:00 - 09:59", "0.095", "Morning"],
    ["10:00 - 16:59", "0.110", "Daytime"],
    ["17:00 - 21:59", "0.185", "Evening peak: most expensive"],
    ["22:00 - 23:59", "0.090", "Late evening"],
], [1.6, 1.6, 3.7])
bl(["June to September, 13:00 to 18:59: price x 1.25 (summer afternoon surcharge).",
    "Saturday and Sunday: price x 0.88.",
    "Each day gets its own random level (about plus or minus 6%) and each hour a further 2% noise.",
    "The price can never go below $0.03 per kWh. The dataset average is "
    f"${float(dq['avg_price_usd_kwh']):.4f} per kWh."])

h2("5.7 Simulated grid carbon intensity")
code("carbon = 470  -  (solar dip around 12:30)  +  (evening bump around 19:00)  +  daily 'wind' noise  +  hourly noise")
bl(["The <b>solar dip</b> is up to 190 g/kWh deep and is stronger in summer: midday electricity is cleaner.",
    "The <b>evening bump</b> adds up to 95 g/kWh around 19:00: evening electricity is dirtier.",
    "Each day is shifted up or down by a random amount (standard deviation 28 g/kWh) to imitate windy and calm days.",
    f"Floor of 120 g/kWh. Dataset average: {float(dq['avg_carbon_intensity_gco2_kwh']):.0f} g CO2 per kWh."])
p("Notice that the evening is both the most expensive and the dirtiest time. That is why cost savings and carbon "
  "savings mostly point the same way in this project, but not completely: the cleanest hours are at midday while "
  "the cheapest hours are at night.")

h2("5.8 Operating limits")
p("The limits are single numbers for the whole dataset, computed from the load distribution:")
tc("Operating limits derived from the load distribution")
tbl(["Column", "Rule", "Value in this dataset"], [
    ["min_load_kwh", "0.90 x the 1st percentile of load", f"{ds['min_load_kwh']:,.1f} kWh"],
    ["peak_cap_kwh", "the 98th percentile of load", f"{ds['peak_cap_kwh']:,.1f} kWh"],
    ["max_load_kwh", "1.15 x the peak cap", f"{ds['max_load_kwh']:,.1f} kWh"],
    ["ramp_limit_kwh", "1.05 x the largest hour-to-hour change ever seen", f"{ds['ramp_limit_kwh']:,.1f} kWh per hour"],
    ["shiftable_load_kwh", "0.20 x that hour's load", "changes every hour"],
], [1.6, 3.0, 2.3])

h2("5.9 Files written")
tc("Files written by the Data Agent")
tbl(["File", "Content"], [
    ["data/processed/final_energy_process_dataset.csv", f"The full table: {int(dq['rows']):,} rows, 19 columns."],
    ["data/simulated/simulated_signals.csv", "Only the simulated/derived columns, so it is obvious which signals are not real."],
    ["outputs/metrics/data_quality_summary.csv", f"Row count, date range, missing values ({dq['missing_values']}), duplicate timestamps ({dq['duplicate_timestamps']}), negative values ({dq['negative_energy_values']}), averages, data source."],
    ["outputs/metrics/data_dictionary.csv", "For each column: is it real, simulated, derived or metadata, and what it means."],
], [3.0, 3.9])
fig("eda_load_over_time.png", "Figure 2. Total load for the first 30 days of the dataset.")
fig("eda_price_carbon_by_hour.png", "Figure 3. Average simulated price and carbon intensity by hour of day.", 5.0)
fig("eda_load_by_hour.png", "Figure 4. Average load by hour of day.", 4.6)

# =========================================================================== #
# 6. FEATURE AGENT                                                             #
# =========================================================================== #
h1("6. Agent 2 - Feature Engineering Agent")
p("<b>Job:</b> turn the dataset into the input columns the forecasting models learn from. "
  "<b>File:</b> src/agents/feature_agent.py. <b>Main function:</b> build_features().")
h2("6.1 The one rule: nothing newer than 24 hours")
p("The optimizer plans the next 24 hours, so the forecast is made a day ahead. At that moment, today's and "
  "tomorrow's load are not known. Every feature built from past load therefore looks back at least 24 hours. "
  "The 'live' process columns from Section V-E are not used at all.")
p("Things that <b>are</b> allowed because they are known in advance: the calendar, the planned production mode, "
  "and the temperature (assumed to be available as a weather forecast).")

h2("6.2 Every feature, explained")
tc("Every forecasting feature")
tbl(["Feature", "How it is built", "Why"], [
    ["hour_sin, hour_cos", "sin and cos of 2 x pi x hour / 24", "Tells the model the time of day as a circle, so 23:00 and 00:00 are neighbours."],
    ["dow_sin, dow_cos", "sin and cos of 2 x pi x weekday / 7", "Day of week as a circle."],
    ["month_sin, month_cos", "sin and cos of 2 x pi x (month - 1) / 12", "Season as a circle."],
    ["is_weekend", "1 on Saturday and Sunday", "Weekends behave differently."],
    ["ambient_temp_c", "copied from the dataset", "Temperature forecast."],
    ["mode_normal, mode_high_demand, mode_startup", "1/0 flags from production_mode", "Planned production mode."],
    ["lag_24, lag_48, lag_168", "total load 24 h, 48 h and 168 h (one week) earlier", "Same hour yesterday, two days ago, last week."],
    ["roll_mean_24", "average of the 24 hours ending 24 h ago", "Yesterday's overall level."],
    ["roll_mean_168", "average of the 168 hours ending 24 h ago", "Last week's overall level."],
    ["cont_lag_24, cont_lag_168", "continuous load 24 h and 168 h earlier", "Recent level of the steady part."],
    ["cont_roll_mean_24, cont_roll_mean_168", "day and week averages of continuous load, ending 24 h ago", "Smooth trend of the steady part."],
    ["batch_lag_24, _48, _72, _168", "batch load at the same hour 1, 2, 3 and 7 days earlier", "Batches tend to repeat at the same hour."],
    ["batch_same_hour_mean_3d", "average of batch_lag_24, _48 and _72", "Typical batch size at this hour over the last three days."],
], [1.9, 2.5, 2.5])

h2("6.3 Two feature sets")
p("The features are grouped into two competing recipes so the 'process-aware' idea can be tested fairly:")
bl(["<b>uniform</b> (16 features): the 11 calendar/temperature/mode features + lag_24, lag_48, lag_168, "
    "roll_mean_24, roll_mean_168. Treats the load as one signal.",
    "<b>process_aware</b> (20 features): the same 11 + the four 'cont_' features + the five 'batch_' features. "
    "Treats the steady part and the pulsed part separately."])
p("The first 191 rows are dropped because their week-long look-back windows are incomplete. That leaves "
  f"{card['train_rows'] + card['test_rows']:,} usable rows.")
h2("6.4 Files written")
bl(["<b>data/processed/model_features.csv</b>: timestamp, the target and all feature columns.",
    "<b>data/processed/feature_columns.json</b>: the target name, the horizon (24) and the two lists of feature names."])

# =========================================================================== #
# 7. FORECASTING                                                               #
# =========================================================================== #
h1("7. Agent 3 - Forecasting Agent")
p("<b>Job:</b> train models that predict hourly load a day ahead, compare them honestly, and save the "
  "predictions. <b>File:</b> src/agents/forecasting_agent.py. <b>Main function:</b> run().")

h2("7.1 The models")
tc("Forecasting models")
tbl(["Model", "What it is", "Role"], [
    ["Linear regression [3]", "Inputs are standardised (StandardScaler), then a weighted sum is fitted.", "Simple reference model."],
    ["XGBoost [2]", "400 trees, depth 5, learning rate 0.05, 80% row and column sampling, min_child_weight 3, L2 penalty 1.0, 'hist' method, seed 42.", "Main model."],
    ["Naive: same hour yesterday", "Prediction = lag_24.", "Baseline that needs no learning."],
    ["Naive: same hour last week", "Prediction = lag_168.", "Baseline that needs no learning."],
], [1.7, 3.7, 1.5])
p("Linear regression and XGBoost are each trained twice, once per feature set, giving four trained models.")

h2("7.2 The protocol, step by step")
steps([
    f"<b>Chronological split.</b> Rows are kept in time order. The first 80% ({card['train_rows']:,} rows, "
    f"{card['train_period'][0][:10]} to {card['train_period'][1][:10]}) are for training. The last 20% "
    f"({card['test_rows']:,} rows, {card['test_period'][0][:10]} to {card['test_period'][1][:10]}) are the test "
    "set. Nothing is shuffled, so the model never sees the future.",
    "<b>Walk-forward validation inside the training part.</b> The stretch from the 50% mark to the 80% mark is "
    "cut into 5 blocks of about 2,064 hours (86 days) each. For block k, a model is trained on everything before "
    "the block and scored on the block. This is done for both models and both feature sets (20 fits).",
    "<b>Pick the feature set.</b> The feature set whose XGBoost has the lowest average RMSE across the 5 blocks "
    "becomes 'primary'. The test set is not looked at for this choice.",
    "<b>Final fit.</b> All four models are trained once on the whole training part.",
    "<b>Score once on the test set.</b> MAE, RMSE, MAPE and R2 are computed for the four models and the two naive baselines.",
    "<b>Save</b> predictions, metrics, models, feature importance, a model card and five figures.",
])

h2("7.3 Walk-forward results (average over 5 folds)")
g = wf.groupby(["feature_set", "model"])[["MAE", "RMSE", "MAPE_pct", "R2"]].mean().reset_index()
tc("Walk-forward validation, mean over five folds")
tbl(["Feature set", "Model", "MAE (kWh)", "RMSE (kWh)", "MAPE %", "R2"],
    [[r.feature_set, r.model, f2(r.MAE, 1), f2(r.RMSE, 1), f2(r.MAPE_pct, 1), f2(r.R2, 3)] for r in g.itertuples()],
    [1.3, 1.5, 1, 1, 1, 1])
p(f"XGBoost with <b>process_aware</b> features had the lower average RMSE "
  f"({ab.loc['process_aware', 'walk_forward_mean_RMSE']:.1f} vs {ab.loc['uniform', 'walk_forward_mean_RMSE']:.1f} kWh), "
  "so process_aware was selected as the primary feature set. The gap is small (about 0.6%).")
fig("walk_forward_rmse.png", "Figure 5. XGBoost RMSE in each walk-forward fold, for both feature sets.", 4.4)

h2("7.4 Final test-set results")
tc("Test-set forecasting results")
tbl(["Model", "Feature set", "Role", "MAE (kWh)", "RMSE (kWh)", "MAPE %", "R2"],
    [[r.model, r.feature_set, r.role, f2(r.MAE, 1), f2(r.RMSE, 1), f2(r.MAPE_pct, 2), f2(r.R2, 3)] for r in mt.itertuples()],
    [1.9, 1.1, 0.8, 0.8, 0.9, 0.7, 0.7])
h3("How to read this table")
bl([f"The primary model (XGBoost, process_aware) misses by <b>{xg['MAE']:.0f} kWh</b> on average, on a load that "
    f"averages about 1,000 kWh. MAPE is <b>{xg['MAPE_pct']:.1f}%</b> and R2 is <b>{xg['R2']:.2f}</b>.",
    "Both naive baselines have a <b>negative R2</b>: copying yesterday or last week is worse than always guessing "
    "the average. This shows how irregular household load is from one day to the next.",
    f"XGBoost beats linear regression (RMSE {xg['RMSE']:.0f} vs {lr['RMSE']:.0f}) and both naive baselines.",
    f"On the test set the two feature sets are effectively tied: process_aware RMSE {ab.loc['process_aware', 'test_RMSE']:.1f} "
    f"vs uniform {ab.loc['uniform', 'test_RMSE']:.1f}. <b>The project's own report says this gives no evidence that "
    "the process-aware recipe helps on this data.</b>",
    "The proposal targets (MAPE at most 9.7%, R2 at least 0.91) are <b>not met</b>. Those targets came from papers "
    "that used smooth, real industrial load. A single household is far more random."])
fig("actual_vs_predicted.png", "Figure 6. Actual load against XGBoost and linear regression for the first 14 test days.")
fig("residuals.png", "Figure 7. XGBoost errors (actual minus predicted): against the prediction, and as a histogram.")
fig("error_by_hour.png", "Figure 8. Average XGBoost error by hour of day.", 4.4)

h2("7.5 What the model relies on")
tc("Top ten XGBoost features by gain")
tbl(["Rank", "Feature", "Share of total gain"],
    [[i + 1, r.feature, f"{r.importance * 100:.1f}%"] for i, r in enumerate(fi.head(10).itertuples())], [0.6, 3.5, 2.8])
p("The most useful inputs are the batch load at the same hour on previous days, then the season and the time of "
  "day. The three production-mode flags are at the bottom, which is expected because on this dataset the mode is "
  "random and unrelated to the load.")
fig("xgboost_feature_importance.png", "Figure 9. XGBoost feature importance (top 12).", 4.6)

h2("7.6 Files written")
tc("Files written by the Forecasting Agent")
tbl(["File", "Content"], [
    ["models/xgboost_uniform.pkl, xgboost_process_aware.pkl, linear_regression_uniform.pkl, linear_regression_process_aware.pkl", "The four trained models."],
    ["models/xgboost_model.pkl, linear_regression_model.pkl", "Copies of the primary-feature-set models under a fixed name."],
    ["models/model_card.json", "Chosen feature set, selection rule, train/test dates, hyper-parameters, seed, library versions, data source."],
    ["outputs/predictions/test_predictions.csv", "For every test hour: actual load and every model's prediction, plus XGBoost residual."],
    ["outputs/metrics/model_metrics.csv", "The test-set results table."],
    ["outputs/metrics/walk_forward_metrics.csv", "One row per fold, model and feature set."],
    ["outputs/metrics/feature_set_ablation.csv", "uniform vs process_aware side by side."],
    ["outputs/metrics/xgboost_feature_importance.csv", "The feature importance table."],
], [3.6, 3.3])

# =========================================================================== #
# 8. OPTIMIZATION                                                              #
# =========================================================================== #
h1("8. Agent 4 - Optimization Agent")
p("<b>Job:</b> for one day, find the best 24-hour schedule, and explain which limits held it back. "
  "<b>File:</b> src/agents/optimization_agent.py. This is the heart of the project.")

h2("8.1 Inputs for one day")
p("The function <b>load_test_frame()</b> joins the dataset with the XGBoost predictions, so it only contains the "
  f"test period. <b>available_days()</b> keeps days that have all 24 hours ({NDAYS} days). "
  "<b>day_inputs()</b> then prepares one day with these columns:")
bl(["<b>baseline_kwh</b>: either the actual load of that day or the XGBoost forecast, depending on the chosen baseline.",
    "<b>price_usd_kwh</b> and <b>carbon_gco2_kwh</b>: the 24 hourly prices and carbon intensities.",
    "The operating limits from the dataset."])

h2("8.2 The decision")
p("There are 24 unknowns: <b>x(0) ... x(23)</b>, the planned load in each hour. Write <b>b(t)</b> for the "
  "baseline load, <b>p(t)</b> for the price and <b>c(t)</b> for the carbon intensity in hour t.")

h2("8.3 The goal (objective)")
code("""
minimise     alpha x  (cost of the plan / cost of the baseline)
           + beta  x  (carbon of the plan / carbon of the baseline)

cost of a schedule   = sum over 24 hours of  p(t) x load(t)        [dollars]
carbon of a schedule = sum over 24 hours of  c(t) x load(t)        [grams of CO2]
""")
bl(["Dividing by the baseline cost and baseline carbon turns both terms into 'fraction of baseline'. Dollars and "
    "grams can then be added fairly.",
    "alpha and beta are rescaled to sum to 1 (function <b>norm_weights</b>). If both are 0 they become 0.5 and 0.5.",
    "An objective value of 1.0 means 'same as baseline'. A value of 0.95 means the weighted mix of cost and carbon "
    "dropped by 5%."])

h2("8.4 The seven rules (constraints)")
tc("The seven constraint families")
tbl(["#", "Constraint family", "Type", "Rule in formula form", "In words"], [
    ["1", "min_operating_load", "physical", "x(t) >= lo(t)", "Never run below the minimum load."],
    ["2", "max_operating_load", "physical", "x(t) <= hi(t)", "Never exceed what the equipment can take."],
    ["3", "peak_cap", "contractual", "x(t) <= pk(t)", "Never exceed the peak demand agreed with the utility."],
    ["4", "ramp_limit", "physical", "|x(t) - x(t-1)| <= ramp", "Load may not jump too fast from one hour to the next."],
    ["5", "shiftable_load", "operational flexibility", "(1 - s) x b(t) <= x(t) <= (1 + s) x b(t)", "Each hour may move at most s = 20% away from its baseline."],
    ["6", "daily_energy_budget", "policy (energy band)", "sum x <= (1 + tol) x sum b", "The day may not use more than 2% extra energy."],
    ["7", "production_preservation", "policy (energy band)", "sum x >= (1 - tol) x sum b", "The day may not use more than 2% less energy (production must be kept)."],
], [0.25, 1.4, 1.0, 2.1, 2.15])
h3("How the hourly limits are set (function compute_limits)")
code("""
lo(t) = the smaller of  [ min_load_kwh ,  1.2 x b(t) ]
hi(t) = the larger  of  [ max_load_kwh ,  0.8 x b(t) ]
pk(t) = the larger  of  [ peak_cap_kwh ,  0.8 x b(t) ]
""")
p("Normally these are simply the dataset limits. The second term only matters in hours where the baseline itself "
  "is already outside a limit: the limit is then widened just enough that the problem can always be solved "
  "(the plan can always reach it by using its full 20% shift). This guarantees the solver never reports "
  "'impossible' on this data.")

h2("8.5 Solving")
bl(["The problem is written with the <b>CVXPY</b> library [4]. Because the goal and all rules are linear, it is a "
    "linear program with 24 variables.",
    "CVXPY picks its default solver; if that fails, the code retries with the SCS solver [5].",
    "The result counts as usable when the status is 'optimal' (or 'optimal_inaccurate').",
    "<b>Safety net:</b> if no usable solution is found, <b>optimize_day()</b> returns the baseline itself as the "
    "schedule (no change) and marks the status with '_fallback_to_baseline'. This did not happen on any test day.",
    "Typical solve time: about 4 milliseconds."])

h2("8.6 A full worked example: the demo day")
p(f"The pipeline picks its demo day automatically: it sorts all {NDAYS} test days by cost saving under the "
  f"balanced plan and takes the <b>middle one</b> (the median), so the example is typical, not the best case. "
  f"That day is <b>{DEMO}</b>.")
rows = []
for r in sched.itertuples():
    rows.append([f"{r.timestamp:%H}:00", f2(r.baseline_kwh, 0), f2(r.optimized_kwh, 0), f"{r.shift_kwh:+,.0f}",
                 f"{r.shift_kwh / r.baseline_kwh * 100:+.0f}%", f"{r.price_usd_kwh:.3f}", f"{r.carbon_gco2_kwh:.0f}"])
tc("Demo-day schedule, hour by hour")
tbl(["Hour", "Baseline kWh", "Optimized kWh", "Change kWh", "Change %", "Price $/kWh", "Carbon g/kWh"], rows,
    [0.7, 1, 1.1, 1, 0.9, 1, 1])
h3("What the optimizer did")
bl(["<b>Night and midday (cheap and/or clean hours):</b> load is raised by the full +20% allowed.",
    "<b>17:00 to 21:00 (price about $0.19, carbon above 515 g):</b> load is cut by the full -20% allowed.",
    "<b>A few in-between hours</b> (for example 06:00, 10:00, 15:00) are only partly moved or cut. They are the "
    "'swing' hours the solver uses to land exactly on the daily energy floor.",
    f"<b>Total energy</b> went from {acct['baseline_energy_kwh']:,.0f} to {acct['optimized_energy_kwh']:,.0f} kWh "
    f"({acct['energy_change_pct']:+.1f}%): the plan uses the full 2% energy reduction it is allowed, because using "
    "less energy always lowers both cost and carbon."])
tc("Demo-day cost, CO2 and objective")
tbl(["", "Baseline", "Optimized", "Saving"], [
    ["Cost", f"${acct['baseline_cost_usd']:,.2f}", f"${acct['optimized_cost_usd']:,.2f}",
     f"${acct['cost_savings_usd']:,.2f} ({acct['cost_savings_pct']:.2f}%)"],
    ["CO2", f"{acct['baseline_co2_kg']:,.1f} kg", f"{acct['optimized_co2_kg']:,.1f} kg",
     f"{acct['co2_avoided_kg']:,.1f} kg ({acct['co2_reduction_pct']:.2f}%)"],
    ["Objective value", "1.0000", f"{optsum['objective']:.4f}", "-"],
], [1.4, 1.7, 1.7, 2.1])

h2("8.7 Binding-constraint attribution (the project's original contribution)")
p("An ordinary optimizer gives a schedule but does not say <b>why it could not save more</b>. This agent answers "
  "that question in two independent ways for each of the seven constraint families.")
h3("Method A: dual values (shadow prices)")
p("When a linear program is solved, the solver also returns one number per rule, called the dual value. It "
  "measures how much the objective would improve if the rule were loosened slightly. The code adds up the "
  "absolute dual values of all the individual rules in a family (for example, all 48 shift rules). "
  "A family counts as <b>binding</b> when this total is above 0.0000001.")
h3("Method B: counterfactual relaxation")
p("The same day is solved seven more times. Each time exactly one family is loosened, and the extra saving is "
  "recorded:")
tc("Relaxation applied to each constraint family")
tbl(["Family", "How it is loosened"], [
    ["min_operating_load", "lower bound reduced by 10%"],
    ["max_operating_load", "upper bound raised by 10%"],
    ["peak_cap", "peak cap raised by 10%"],
    ["ramp_limit", "ramp limit raised by 10%"],
    ["shiftable_load", "shiftable share raised by 10% of itself (20% becomes 22%)"],
    ["daily_energy_budget", "ceiling raised by 1% of baseline energy"],
    ["production_preservation", "floor lowered by 1% of baseline energy"],
], [2.3, 4.6])
p("Tiny values caused by solver rounding are cleaned to exactly zero: if a family's dual is essentially zero, or "
  "loosening it improves the objective by less than 0.0001, its extra savings are reported as 0.")
h3("Result for the demo day")
tc("Binding-constraint attribution for the demo day")
tbl(["Constraint", "Type", "Binding?", "Dual value", "Extra cost saving if relaxed", "Extra CO2 saving if relaxed"],
    [[r.constraint, r.limit_type, "Yes" if r.binding else "No", f"{r.dual_value:.6f}",
      f"${r.extra_cost_saving_usd:.2f}", f"{r.extra_co2_saving_kg:.2f} kg"] for r in att_day.itertuples()],
    [1.7, 1.3, 0.6, 0.8, 1.3, 1.2])
p("Reading it: on this day only two things stopped the plan from saving more. (1) The <b>20% shiftable share</b>: "
  "allowing 22% would save a further $5.36 and 5.6 kg. (2) The <b>production floor</b>: allowing 1% less energy "
  "would save $8.11 and 42.7 kg, but that is simply producing less, so it is a policy choice and not a free "
  "saving. The peak cap, ramp, minimum and maximum limits were nowhere near being reached.")

h2("8.8 The rule-based comparator")
p("To show that the optimizer is worth having, <b>heuristic_schedule()</b> implements the kind of simple rule an "
  "operator might use: <i>take 20% of the load out of 17:00-21:00 and put it into 00:00-05:00, keeping total "
  "energy the same</i>. The moved amount is spread over the night hours according to how much room each has. "
  "This rule knows nothing about ramp limits, so it can break one. Its results are in Section XII.")

# =========================================================================== #
# 9. SAFETY                                                                    #
# =========================================================================== #
h1("9. Agent 6 - Constraint Safety Agent")
p("<b>Job:</b> take any schedule and check all seven limits again, using only the numbers in the schedule. "
  "It does not look at the solver's status. <b>File:</b> src/agents/constraint_agent.py. "
  "<b>Functions:</b> check() and overall().")
h2("9.1 What it computes")
p("For each constraint it calculates a <b>margin</b>: how much room is left before the limit is hit. A positive "
  "margin is safe; a negative margin is a violation.")
tc("Margin computed for each constraint")
tbl(["Constraint", "Margin formula", "Checked per"], [
    ["min_operating_load", "optimized - lim_min", "hour (worst hour reported)"],
    ["max_operating_load", "lim_max - optimized", "hour"],
    ["peak_cap", "lim_peak - optimized", "hour"],
    ["ramp_limit", "ramp limit - |change from previous hour|", "pair of hours (23 pairs)"],
    ["shiftable_load", "shift limit - |optimized - baseline|", "hour"],
    ["daily_energy_budget", "(1 + tol) x baseline total - optimized total", "day"],
    ["production_preservation", "optimized total - (1 - tol) x baseline total", "day"],
], [1.8, 3.2, 1.9])
bl(["<b>PASS / FAIL:</b> PASS if the worst margin is at least -0.001 kWh. That tiny allowance covers solver rounding.",
    "<b>Binding:</b> flagged when the margin is within 1% of the limit. 'hours_binding' counts how many hours are that close.",
    "<b>overall()</b> gives the verdict for the whole plan: PASS only if all seven pass; it also lists the binding constraints."])

h2("9.2 Demo-day report")
tc("Constraint safety report for the demo day")
tbl(["Constraint", "Limit", "Observed (tightest)", "Margin", "Status", "At limit", "Hours at limit"],
    [[r.constraint, f2(r.limit, 1), f2(r.observed, 1), f2(r.margin, 1), r.status, "Yes" if r.binding else "No",
      r.hours_binding] for r in cons.itertuples()], [1.8, 0.9, 1.1, 0.9, 0.6, 0.7, 0.9])
p("All seven pass. The shift limit is reached in 23 of 24 hours and the production floor is reached exactly, "
  "which matches the attribution in Section VIII-G.")
note("'Binding' has two slightly different meanings in the project. The <b>optimizer</b> calls a rule binding "
     "when its dual value is above zero. The <b>safety agent</b> calls it binding when the plan is within 1% of "
     "the limit. They usually agree, but they are separate tests.", "Two definitions of binding")

# =========================================================================== #
# 10. CARBON                                                                   #
# =========================================================================== #
h1("10. Agent 5 - Carbon Accounting Agent")
p("<b>Job:</b> pure arithmetic. Turn a schedule into dollars and kilograms of CO2, and separate honest "
  "'shifting' savings from 'used less energy' savings. It never runs a model or the optimizer. "
  "<b>File:</b> src/agents/carbon_agent.py.")
h2("10.1 The formulas")
code("""
cost   = sum over hours of  load(t) x price(t)                         [dollars]
CO2    = sum over hours of  load(t) x carbon(t) / 1000                 [kg]

cost saving  = baseline cost - optimized cost
CO2 avoided  = baseline CO2  - optimized CO2

saving from using less energy = (baseline energy - optimized energy) x (baseline cost / baseline energy)
saving from shifting          = total saving - saving from using less energy
(the same split is done for CO2)
""")
p("In words: the energy that was simply not used is valued at the day's <b>average</b> baseline price (and "
  "average carbon intensity). Whatever saving is left after that comes from moving load to better hours.")
h2("10.2 Why this split matters")
p("The plan is allowed to use up to 2% less energy, and it always does. Using less energy obviously costs less, "
  "but it is not a scheduling achievement. Reporting the two parts separately keeps the claims honest.")
h3("Demo day")
tc("Demo-day savings split by source")
tbl(["", "Total saving", "From moving load in time", "From using 2% less energy"], [
    ["Cost", f"${acct['cost_savings_usd']:.2f}", f"${acct['cost_savings_from_shifting_usd']:.2f}",
     f"${acct['cost_savings_from_less_energy_usd']:.2f}"],
    ["CO2", f"{acct['co2_avoided_kg']:.1f} kg", f"{acct['co2_avoided_from_shifting_kg']:.1f} kg",
     f"{acct['co2_avoided_from_less_energy_kg']:.1f} kg"],
], [1.0, 1.7, 2.1, 2.1])
p("For cost, most of the saving (about 71%) is real shifting. For CO2 it is the other way round: about 61% of "
  "the avoided CO2 on this day comes from just using less energy.")
h2("10.3 Functions and files")
bl(["<b>account(schedule)</b>: returns the 15 summary numbers.",
    "<b>hourly_table(schedule)</b>: adds per-hour cost and CO2 columns for baseline and optimized.",
    "<b>write_latest()</b>: saves the summary to outputs/optimization/carbon_accounting_summary.csv."])

# =========================================================================== #
# 11. AUDIT                                                                    #
# =========================================================================== #
h1("11. Agent 7 - Audit Logging Agent")
p("<b>Job:</b> record every recommendation so that any number can be traced back to a specific run. "
  "<b>File:</b> src/agents/audit_agent.py. <b>Log file:</b> outputs/audit_logs/audit_log.csv.")
h2("11.1 How a run is identified")
bl(["<b>Run ID</b>: 'RUN-' + the real UTC date and time + 4 random hex characters, for example "
    f"{runsum['latest_run_id']}.",
    "<b>Input hash</b>: a SHA-256 fingerprint (first 16 characters) of the baseline, price and carbon values plus "
    "the settings (alpha, beta, shift fraction, tolerance, baseline type, seed). Two runs with identical inputs "
    "get the same hash.",
    "<b>Model version</b>: 'xgboost-' + library version + feature set + the first 8 characters of a fingerprint "
    "of the model file, for example " + str(audit.iloc[-1]["model_version"]) + ".",
    "<b>Data source</b>: read from the dataset (uci_household_scaled or generated_base_load)."])
h2("11.2 The 32 columns of each row")
tc("Audit log columns")
tbl(["Group", "Columns"], [
    ["Identity", "run_id, timestamp_utc, trigger (pipeline / pipeline_cost_only / pipeline_carbon_only / dashboard), date_optimized, baseline_type"],
    ["Settings", "alpha_cost, beta_carbon, shift_fraction, energy_tolerance, random_seed"],
    ["Solver", "solver_status, objective_value"],
    ["Money", "baseline_cost_usd, optimized_cost_usd, cost_savings_usd, cost_savings_pct, cost_savings_from_shifting_usd"],
    ["Carbon", "baseline_co2_kg, optimized_co2_kg, co2_avoided_kg, co2_reduction_pct, co2_avoided_from_shifting_kg"],
    ["Energy", "energy_change_pct"],
    ["Safety", "constraint_status, n_constraints_checked, n_violations, binding_constraints, safety_attempts"],
    ["Traceability", "input_hash, model_version, data_source, schedule_file"],
], [1.2, 5.7])
h2("11.3 How a row is added")
p("<b>log_run()</b> reads the existing CSV, adds the new row at the bottom and writes the file back. Existing "
  "rows are never edited by the code. <b>read_log()</b> returns the whole log.")
ds_counts = audit["data_source"].value_counts().to_dict()
p(f"The log currently holds <b>{len(audit)} runs</b>: "
  + ", ".join(f"{v} with data source '{k}'" for k, v in ds_counts.items())
  + ". The 'generated_base_load' rows are from earlier pipeline runs made before the UCI file was put in place; "
    "they are kept because the log is never cleared.")

# =========================================================================== #
# 12. ORCHESTRATOR + EXPERIMENTS                                               #
# =========================================================================== #
h1("12. The orchestrator and the multi-day study")
h2("12.1 Orchestrator: one recommendation from start to finish")
p("<b>File:</b> src/agents/orchestrator.py. <b>Function:</b> recommend(day, ...). This is what the pipeline "
  "calls for the demo day and what the dashboard's 'Run optimization' button calls.")
steps([
    "Solve the day with the Optimization Agent, with attribution switched on.",
    "Pass the schedule to the Constraint Safety Agent.",
    "If the verdict is FAIL and fewer than 3 attempts have been made: multiply the shiftable share by 0.8 "
    "(20% -> 16% -> 12.8%) and go back to step 1. Otherwise continue.",
    "Run the Carbon Accounting Agent on the schedule.",
    "Create a run ID and save three files in outputs/optimization/runs/: <i>RUN-..._schedule.csv</i>, "
    "<i>RUN-..._constraints.csv</i>, <i>RUN-..._attribution.csv</i>.",
    "Build the audit row and append it to the audit log.",
    "If asked (write_latest=True, used by the pipeline's main run), also overwrite the 'latest' files the "
    "dashboard shows by default: optimized_schedule.csv, constraint_report.csv, carbon_accounting_summary.csv, "
    "binding_constraint_attribution.csv, optimization_summary.json.",
])
p("In every run logged so far the plan passed on the first attempt (safety_attempts = 1).")

h2("12.2 Multi-day study (src/agents/experiments.py)")
p(f"One demo day proves little, so <b>run_all()</b> repeats the optimization on <b>every</b> full test day "
  f"({NDAYS} days) for both baselines (actual load and forecast). For each day it produces 7 plans:")
bl(["the five weightings from the settings file (cost_only, cost_heavy, balanced, carbon_heavy, carbon_only);",
    "<b>balanced_energy_neutral</b>: balanced weights with tolerance 0, so total energy is unchanged and every "
    "saving is pure shifting;",
    "<b>rule_based_peak_shaving</b>: the simple rule from Section VIII-H."])
p(f"That is {NDAYS} x 2 x 7 = {NDAYS * 14:,} schedules, each run through carbon accounting and the safety check. "
  "For the actual-load baseline, the balanced plan is also solved with attribution on every day. "
  "This is the slowest part of the pipeline (about 32 of the 44 seconds).")

h3("Results with the actual-load baseline")
order = ["cost_only", "cost_heavy", "balanced", "carbon_heavy", "carbon_only", "balanced_energy_neutral", "rule_based_peak_shaving"]
tc("Mean results over all test days, actual-load baseline")
tbl(["Plan", "Cost saving %", "CO2 reduction %", "Cost % (shifting only)", "CO2 % (shifting only)", "Energy change %", "$ / day", "kg CO2 / day", "Days all pass %"],
    [[o, f2(act.loc[o, "cost_savings_pct_mean"]), f2(act.loc[o, "co2_reduction_pct_mean"]),
      f2(act.loc[o, "shift_only_cost_savings_pct_mean"]), f2(act.loc[o, "shift_only_co2_reduction_pct_mean"]),
      f2(act.loc[o, "energy_change_pct_mean"]), f2(act.loc[o, "cost_savings_usd_per_day"], 0),
      f2(act.loc[o, "co2_avoided_kg_per_day"], 0), f2(act.loc[o, "days_all_constraints_pass"], 1)] for o in order],
    [1.75, 0.7, 0.75, 0.8, 0.8, 0.7, 0.55, 0.65, 0.7])
h3("What this table says")
bl(["<b>The weights work as intended.</b> Moving from cost_only to carbon_only, the cost saving falls from "
    f"{act.loc['cost_only', 'cost_savings_pct_mean']:.1f}% to {act.loc['carbon_only', 'cost_savings_pct_mean']:.1f}% "
    f"while the CO2 reduction rises from {act.loc['cost_only', 'co2_reduction_pct_mean']:.1f}% to "
    f"{act.loc['carbon_only', 'co2_reduction_pct_mean']:.1f}%.",
    "<b>Every plan uses 2% less energy</b> (energy change -2.00), except the energy-neutral one. That 2% accounts "
    "for 2 percentage points of every cost and CO2 figure.",
    f"<b>cost_only slightly increases shifting-related CO2</b> ({act.loc['cost_only', 'shift_only_co2_reduction_pct_mean']:.2f}%): "
    "chasing the cheapest hours (night) is not the same as chasing the cleanest hours (midday).",
    f"<b>The cleanest claim</b> is the energy-neutral plan: {neu['cost_savings_pct_mean']:.1f}% cost and "
    f"{neu['co2_reduction_pct_mean']:.1f}% CO2, i.e. ${neu['cost_savings_usd_per_day']:.0f} and "
    f"{neu['co2_avoided_kg_per_day']:.0f} kg CO2 per day, with no change in production.",
    f"<b>The optimizer beats the simple rule</b>: {rule['cost_savings_pct_mean']:.1f}% cost for the rule, and the rule "
    f"passes all limits on only {rule['days_all_constraints_pass']:.0f}% of days, against 100% for the optimizer."])

h3("Results when planning on the forecast instead")
tc("Mean results over all test days, forecast baseline")
tbl(["Plan", "Cost saving %", "CO2 reduction %", "Days all pass %"],
    [[o, f2(fc.loc[o, "cost_savings_pct_mean"]), f2(fc.loc[o, "co2_reduction_pct_mean"]),
      f2(fc.loc[o, "days_all_constraints_pass"], 1)] for o in order], [2.6, 1.4, 1.5, 1.4])
note("These forecast-based savings are measured <b>against the forecast itself</b>, not against what really "
     "happened that day. They show that the optimizer produces a good plan for whatever baseline it is given. "
     "They do <b>not</b> show how much would actually be saved if the plant followed a plan built on an "
     "imperfect forecast. That measurement is not part of the project yet.", "How to read the forecast table")

h3("Which limits hold savings back, across all days")
tc("Binding-constraint attribution across all test days")
tbl(["Constraint", "Type", "% of days binding", "Avg extra $ / day if relaxed", "Avg extra kg CO2 / day if relaxed", "Relaxation tested"],
    [[r.constraint, r.limit_type, f2(r.days_binding_pct, 0), f2(r.mean_extra_cost_saving_usd), f2(r.mean_extra_co2_saving_kg),
      r.relaxation_applied] for r in att.itertuples()], [1.6, 1.2, 0.8, 1.0, 1.1, 1.6])
bl(["<b>production_preservation</b> and <b>shiftable_load</b> are binding on every single day.",
    "<b>peak_cap</b> matters on about 9% of days and only slightly.",
    "<b>ramp, minimum load, maximum load and the energy ceiling never bind.</b>",
    "Practical conclusion: on this data the only real lever for more savings is <b>flexibility</b> (how much load "
    "can be moved). Loosening the production floor also 'saves', but only by producing less."])
h3("Files written by the study")
bl(["outputs/optimization/multi_day_results.csv: one row per day, baseline and plan.",
    "outputs/optimization/scenario_summary.csv: averages, medians and spreads per plan.",
    "outputs/optimization/binding_attribution_by_day.csv: the attribution table for every day.",
    "outputs/optimization/binding_attribution_all_days.csv: the aggregated table above."])

# =========================================================================== #
# 13. CONFERENCE                                                               #
# =========================================================================== #
h1("13. Extra studies (conference_experiments.py)")
p("<b>File:</b> src/agents/conference_experiments.py. This script is <b>not</b> called by run_pipeline.py; it "
  "is run on its own with <b>python -m src.agents.conference_experiments</b>. It adds two studies.")
h2("13.1 How do savings change with flexibility?")
p("The balanced plan is solved on all test days for shiftable shares of 5%, 10%, 15%, 20%, 25% and 30%.")
tc("Sensitivity of savings to the shiftable share")
tbl(["Shiftable share %", "Cost saving %", "CO2 reduction %", "Cost % (shifting only)", "CO2 % (shifting only)", "Days all pass %", "Median solve ms"],
    [[r.shiftable_share_pct, r.cost_saving_pct_mean, r.co2_reduction_pct_mean, r.cost_saving_shift_only_mean,
      r.co2_saving_shift_only_mean, r.constraint_pass_rate_pct, r.median_solve_ms] for r in sens.itertuples()])
p("The relationship is almost a straight line: each extra 5 points of flexibility adds about 1.3 points of cost "
  "saving and about 0.33 points of CO2 reduction. All days pass all limits at every level. This confirms the "
  "attribution result: flexibility is the lever.")
fig("shiftable_share_sensitivity.png", "Figure 10. Savings as a function of the shiftable share.", 4.8)
h2("13.2 Which solver is fastest?")
p("The same balanced problem is solved on all test days with three different solvers: Clarabel [6], HiGHS [7] and OSQP [8].")
tc("Solver benchmark")
tbl(["Solver", "Days", "Optimal status %", "Mean ms", "Median ms", "95th percentile ms", "Mean objective"],
    [[r.solver, r.days_tested, r.optimal_status_pct, r.mean_solve_ms, r.median_solve_ms, r.p95_solve_ms, r.mean_objective]
     for r in bench.itertuples()])
p("Clarabel and HiGHS are both about 3.5 ms and agree on the answer. OSQP is about twice as slow and reaches a "
  "clean 'optimal' status on 98.6% of days. All are far below the 100 ms target.")
fig("solver_benchmark.png", "Figure 11. Solver timing comparison.", 4.4)
note("The header comment of this file also lists a third study, 'tariff peak-to-trough spread sensitivity'. "
     "That study is <b>not implemented</b> in the code.", "Not implemented")

# =========================================================================== #
# 14. DASHBOARD                                                                #
# =========================================================================== #
h1("14. Agent 8 - The dashboard")
p("<b>Start it with:</b> streamlit run dashboard/app.py, then open http://localhost:8501. "
  "It is a Streamlit web app with a sidebar and eight pages.")
h2("14.1 Shared building blocks (dashboard/common.py)")
bl(["One colour palette and font for every page; a 'readout' strip for key numbers; a green/red banner for "
    "PASS/FAIL; a note box; a 'Data:' line at the bottom of each page naming the files it used.",
    "<b>require()</b>: loads a CSV, or, if the file does not exist yet, shows a plain message such as "
    "'Run python run_pipeline.py first' and stops the page instead of crashing.",
    "<b>pick_run()</b>: a drop-down to choose any run from the audit log.",
    "Chart helpers: line chart, bar chart and the main schedule chart (baseline vs optimized load with a price "
    "strip and a carbon strip underneath)."])
h2("14.2 The eight pages")
tc("The eight dashboard pages")
tbl(["Page", "What it shows", "What you can do"], [
    ["1. Project overview", "Number of agents, status and time of the last pipeline run, whether the latest plan was approved, the data source, the pipeline steps, and a table of each agent's output file with a 'Ready' flag.", "Read only."],
    ["2. Dataset overview", "Row count, date range, average load and carbon intensity, missing values; load over time; load by hour and weekday; price and carbon by hour; a preview of rows; which columns are real or simulated.", "Filter by date range and production mode; choose how many rows to preview."],
    ["3. Forecasting results", "MAE, RMSE, MAPE, R2 for the chosen model; actual vs predicted chart; residual scatter; error by hour; feature importance; all models table; walk-forward table; a note on whether process-aware features helped.", "Choose the model and date range."],
    ["4. Optimization recommendation", "Baseline and optimized energy, cost saving, CO2 avoided, PASS/FAIL banner, the schedule chart, the hour-by-hour table, the 'which limits held the saving back' table, and the two extra studies.", "Pick a day, pick actual or forecast baseline, set cost and carbon weights, press <b>Run optimization</b>. This runs the orchestrator live and adds a row to the audit log."],
    ["5. Carbon accounting", "Cost and CO2 before and after, emissions by hour, and the split between 'moving load' and 'using less energy'.", "Choose any logged run."],
    ["6. Constraint safety", "PASS/FAIL banner, the seven-row check table, number of limits reached, safety attempts, and the optimized load drawn against the peak cap and minimum load.", "Choose any logged run."],
    ["7. Audit log", "Number of runs, latest run, CO2 avoided per run, the full table, and every field of one chosen run.", "Filter by date, status and trigger; download the log as CSV."],
    ["8. Final summary", "Best model, forecast accuracy, savings, constraint result, forecast and schedule charts, average saving by plan type, and the proposal targets marked Met / Not met.", "Read only."],
], [1.4, 3.6, 1.9])
p("The dashboard never calculates results of its own, with one exception: the 'Run optimization' button on "
  "page 4, which calls the same orchestrator the pipeline uses.")

# =========================================================================== #
# 15. REPORT                                                                   #
# =========================================================================== #
h1("15. Agent 9 - Report Agent and the written reports")
h2("15.1 Report Agent (src/agents/report_agent.py)")
bl(["<b>eda_figures()</b> draws six charts into outputs/figures/: load over time, load by hour, load by weekday, "
    "price and carbon by hour, and a correlation matrix.",
    "<b>solver_time_ms()</b> times the solver on the first 40 test days and returns the median.",
    "<b>write_summary()</b> writes report/results_summary.md. Every number in it is read from an output file, and "
    "each proposal target is printed as 'met' or 'NOT met' by a comparison in the code, not by hand."])
fig("eda_correlation.png", "Figure 12. Correlation between the main columns of the dataset.", 3.8)
h2("15.2 Everything in the report/ folder")
tc("Contents of the report folder")
tbl(["File", "How it was made", "Content"], [
    ["results_summary.md", "Automatically, by the Report Agent on every pipeline run", "Data provenance, forecast table, optimization tables, attribution, audit count, limitations."],
    ["academic_report.md", "Written by hand", "The ENGR 295A course report."],
    ["ieee_conference_paper.md / IEEE_Conference_Paper.pdf", "Written by hand; PDF made by scripts/generate_ieee_paper_pdf.py", "A conference-style paper. It still contains '[ATTACH FIGURE HERE]' placeholders."],
    ["ieee_prd_specification.md / IEEE_PRD_Specification.pdf", "Written by hand; PDF made by scripts/generate_ieee_prd_pdf.py", "Product requirements document."],
    ["demo_script.md", "Written by hand", "A 5-minute presentation script."],
    ["Project_Complete_Guide.pdf", "scripts/generate_project_guide_pdf.py", "This document."],
], [2.3, 2.3, 2.3])

# =========================================================================== #
# 16. PIPELINE RUN                                                             #
# =========================================================================== #
h1("16. What happens when you run the pipeline")
p("<b>python run_pipeline.py</b> performs these steps in order and prints one line per step:")
tc("Pipeline steps and run time of the last run")
tbl(["Step", "What runs", "Seconds in the last run"],
    [[i + 1, s["agent"], s["seconds"]] for i, s in enumerate(runsum["steps"])], [0.6, 4.6, 1.7])
steps([
    "Data Agent builds the dataset.",
    "Feature Agent builds the features.",
    "Forecasting Agent trains, validates and scores the models.",
    f"The multi-day study solves every test day ({NDAYS} days, two baselines, seven plans).",
    f"The demo day is chosen: the day with the <b>median</b> cost saving under the balanced plan ({DEMO}). "
    "The orchestrator is run three times on it: balanced (this one also updates the 'latest' files), cost_only "
    "and carbon_only. Three rows are added to the audit log.",
    "The Report Agent draws the EDA figures and writes results_summary.md.",
    "A summary of the run is saved to outputs/agentic_run_summary.json (time, status, run id, demo date, data "
    "source, forecast accuracy, seconds per step).",
])
p(f"Total time of the last run: <b>{runsum['total_seconds']} seconds</b>.")

h2("16.1 The automated tests (tests/test_pipeline.py)")
p("Run with <b>pytest -q</b>. There are 15 checks (11 test functions; one of them runs once for each of the 5 "
  "plans). All 15 pass on the current files. They protect the claims the reports make:")
tc("Automated tests")
tbl(["Test", "What it proves"], [
    ["test_dataset_is_clean", "Timestamps are in order with no duplicates; no missing values; load is always positive; total = continuous + batch; one data source."],
    ["test_no_feature_leakage", "lag_24/48/168 and roll_mean_24 really are the shifted values; no 'live' process column is in either feature list; multiplying one hour's load by 5 does not change that hour's own uniform features."],
    ["test_test_set_is_after_training_set", "Training ends before testing begins, and no prediction is dated before the test period."],
    ["test_xgboost_beats_baselines", "XGBoost has lower RMSE than both naive baselines and linear regression."],
    ["test_optimizer_respects_all_constraints (x5)", "For each of the 5 plans, on every 7th test day, with both baselines: solver status is 'optimal' and all seven checks pass."],
    ["test_energy_neutral_mode_conserves_energy", "With tolerance 0, total energy is unchanged and all cost saving is counted as shifting."],
    ["test_savings_decomposition_adds_up", "Shifting + less-energy = total, for both cost and CO2; saving is positive."],
    ["test_checker_catches_a_bad_schedule", "If one hour is pushed 20% over the peak cap by hand, the safety agent reports FAIL on peak_cap."],
    ["test_weights_are_normalised", "(2, 2) becomes (0.5, 0.5); (1, 0) stays; (0, 0) becomes (0.5, 0.5)."],
    ["test_duals_match_counterfactuals", "A rule with zero dual gives zero improvement when relaxed; a binding rule gives a positive improvement."],
    ["test_audit_log_is_append_only", "Two runs give two rows; the first row is unchanged; same inputs give the same hash; the run ID uses today's real date; the model version is recorded."],
], [2.6, 4.3])

h2("16.2 How to run everything")
code("""
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest      # on Apple Silicon Macs first: brew install libomp

pytest -q                                    # the 15 checks
python run_pipeline.py                       # whole pipeline, about 45 seconds
python -m src.agents.conference_experiments  # optional extra studies
streamlit run dashboard/app.py               # dashboard at http://localhost:8501
""")
p("Libraries used: pandas, numpy, scikit-learn, xgboost, cvxpy, streamlit, plotly, matplotlib, joblib "
  f"(model card records xgboost {card['versions']['xgboost']}, scikit-learn {card['versions']['sklearn']}, "
  f"Python {card['versions']['python']}).")

# =========================================================================== #
# 17. TARGETS                                                                  #
# =========================================================================== #
h1("17. Results against the proposal targets")
tc("Results against the proposal targets")
tbl(["Target from the proposal", "Result", "Status", "Comment"], [
    ["Forecast MAPE at most 9.7%", f"{xg['MAPE_pct']:.2f}%", "Not met", "Household data is far more irregular than real plant load."],
    ["Forecast R2 at least 0.91", f"{xg['R2']:.3f}", "Not met", "Same reason."],
    ["Cost reduction 12% to 18%", f"{bal['cost_savings_pct_mean']:.2f}% balanced; {act.loc['cost_only', 'cost_savings_pct_mean']:.2f}% at most; "
     f"{neu['cost_savings_pct_mean']:.2f}% energy-neutral", "Not met", "Limited by the 20% shiftable share and the size of the price spread."],
    ["CO2 avoided at least 85 kg per day", f"{neu['co2_avoided_kg_per_day']:.0f} kg/day from shifting alone; {bal['co2_avoided_kg_per_day']:.0f} kg/day balanced", "Met", ""],
    ["No constraint violations", f"{bal['days_all_constraints_pass']:.0f}% of {NDAYS} days clean", "Met", ""],
    ["Solve time under 100 ms", "about 4 ms", "Met", ""],
], [1.9, 2.2, 0.7, 2.1])
h2("What the results do support")
bl(["A complete, repeatable pipeline from raw data to a reviewed recommendation, with 15 passing checks.",
    "A scheduler that respects every limit on every test day and clearly beats a simple peak-shaving rule.",
    "Honest accounting that separates real load-shifting savings from savings that come from using less energy.",
    "An explanation, for every plan, of which limits are holding savings back. On this data the answer is "
    "consistently 'flexibility'.",
    "A forecast that beats naive baselines, though by a modest margin."])

# =========================================================================== #
# 18. LIMITATIONS                                                              #
# =========================================================================== #
h1("18. Limitations and open points")
p("These are the things a careful reader should know before relying on the results. Points 1 to 4 are already "
  "stated in the project's own reports. Points 5 to 11 come from reading the code closely.")
tc("Limitations and open points")
tbl(["#", "Point", "Why it matters"], [
    ["1", "The base load is one household rescaled to plant size, not industrial data.", "Absolute savings are illustrative. The forecast is hard for reasons a real plant would not have."],
    ["2", "Price, carbon intensity, temperature, production mode and all operating limits are simulated.", "Savings depend directly on the assumed price and carbon curves."],
    ["3", "Forecast-based plans are scored against the forecast, not against what actually happened.", "With a 45% MAPE, a plan built on the forecast could behave very differently on the real day. The headline results use the actual load as baseline, i.e. perfect knowledge of the day."],
    ["4", "One facility, one simulated set of conditions.", "No evidence yet on how results transfer."],
    ["5", "The continuous/batch split uses a moving average <b>centred</b> on the current hour, so the continuous value at hour t includes load from up to 11 hours after t. The feature 'cont_lag_24' therefore contains information that is only about 13 hours old, not 24.",
     "This breaks the 'nothing newer than 24 hours' rule for the process_aware feature set, which is the primary one. The leakage test only checks the uniform columns, so it does not catch this. The effect on accuracy appears small (the two feature sets score almost the same), but the claim 'zero leakage' is not strictly true. Fix: use a trailing (past-only) moving average."],
    ["6", "On the UCI path, temperature and production mode are random with respect to the load.", "They cannot help the forecast, and the model's feature importance confirms they are among the weakest inputs."],
    ["7", "The safety agent checks the schedule against the limit columns that the optimizer itself wrote into the schedule, and those limits are widened wherever the baseline is already outside them.",
     "The check is a genuine re-calculation, but it is not fully independent: both sides use the same limit values. It would catch a solver error, not a wrong limit."],
    ["8", "The retry loop (shift share x 0.8, up to 3 attempts) has never been triggered.", "Because of point 7 and the widening of limits, the optimizer's plan always passes. Reducing the shift share would also not fix most kinds of failure."],
    ["9", f"The ramp limit ({ds['ramp_limit_kwh']:,.0f} kWh/h) is larger than the maximum load ({ds['max_load_kwh']:,.0f} kWh); the minimum and maximum limits are far from typical load.",
     "These limits can never bind on this data, so in practice only 3 of the 7 constraint families are ever active. They are derived from the percentiles of a very spiky series."],
    ["10", "The audit log is an ordinary CSV file that is read and rewritten on each run.", "It is append-only by convention, not protected. Words like 'immutable' and 'cryptographic' in the README overstate it. The hash is a short fingerprint of inputs, not a signature."],
    ["11", "Small inconsistencies between documents: solve time is quoted as 5 ms (README), 4 ms (results summary) and 3.41 ms (paper, HiGHS); two captions on dashboard page 4 contain typed-in numbers; the conference paper still has figure placeholders and describes the household data as 'empirical power telemetry'; the tariff-sensitivity study is listed but not implemented.",
     "Worth cleaning up before the work is submitted or presented."],
], [0.25, 3.3, 3.35])
h2("Suggested next steps")
steps([
    "Replace the centred moving average with a past-only one and extend the leakage test to the process_aware columns.",
    "Measure <b>realised</b> savings of forecast-based plans: build the plan on the forecast, then cost it against the actual load of that day.",
    "Use a real industrial or commercial load dataset if one can be obtained; this is the single change most likely to close the gap to the forecast targets.",
    "Give the safety agent its own copy of the limits (read from the dataset, not from the schedule).",
    "Set ramp, minimum and maximum limits to realistic engineering values so they can actually bind.",
    "Implement the tariff-spread sensitivity study, and bring the README, paper and dashboard captions in line with the generated numbers.",
])

# =========================================================================== #
# APPENDIX                                                                     #
# =========================================================================== #
h1("Appendix A. Every output file and who writes it")
tc("Output files with their writers and readers")
tbl(["File", "Written by", "Used by"], [
    ["data/processed/final_energy_process_dataset.csv", "Data Agent", "Feature, Optimization, Audit, Report, Dashboard p2/p4"],
    ["data/simulated/simulated_signals.csv", "Data Agent", "reference only"],
    ["data/processed/model_features.csv", "Feature Agent", "Forecasting, tests"],
    ["data/processed/feature_columns.json", "Feature Agent", "Forecasting, tests"],
    ["models/*.pkl (6 files)", "Forecasting Agent", "Audit (model version)"],
    ["models/model_card.json", "Forecasting Agent", "Audit, Report, Dashboard p3/p8"],
    ["outputs/predictions/test_predictions.csv", "Forecasting Agent", "Optimization (forecast baseline), Dashboard p3/p4/p8"],
    ["outputs/metrics/model_metrics.csv", "Forecasting Agent", "Report, Dashboard p3/p8, tests"],
    ["outputs/metrics/walk_forward_metrics.csv", "Forecasting Agent", "Dashboard p3"],
    ["outputs/metrics/feature_set_ablation.csv", "Forecasting Agent", "Report, Dashboard p3"],
    ["outputs/metrics/xgboost_feature_importance.csv", "Forecasting Agent", "Dashboard p3"],
    ["outputs/metrics/data_quality_summary.csv", "Data Agent", "Report, Dashboard p2"],
    ["outputs/metrics/data_dictionary.csv", "Data Agent", "Dashboard p2"],
    ["outputs/optimization/multi_day_results.csv", "experiments.py", "run_pipeline (demo-day choice)"],
    ["outputs/optimization/scenario_summary.csv", "experiments.py", "Report, Dashboard p8"],
    ["outputs/optimization/binding_attribution_by_day.csv", "experiments.py", "reference"],
    ["outputs/optimization/binding_attribution_all_days.csv", "experiments.py", "Report"],
    ["outputs/optimization/optimized_schedule.csv", "Orchestrator (latest)", "Dashboard p4"],
    ["outputs/optimization/constraint_report.csv", "Orchestrator (latest)", "Dashboard p4"],
    ["outputs/optimization/carbon_accounting_summary.csv", "Carbon Agent (latest)", "Dashboard p4"],
    ["outputs/optimization/binding_constraint_attribution.csv", "Orchestrator (latest)", "Dashboard p4"],
    ["outputs/optimization/optimization_summary.json", "Orchestrator (latest)", "reference (includes raw dual values)"],
    ["outputs/optimization/runs/RUN-*_schedule.csv, _constraints.csv, _attribution.csv", "Orchestrator (every run)", "Dashboard p5/p6/p8"],
    ["outputs/optimization/shiftable_share_sensitivity.csv, solver_benchmark.csv", "conference_experiments.py", "Dashboard p4"],
    ["outputs/audit_logs/audit_log.csv", "Audit Agent", "Report, Dashboard p5/p6/p7/p8"],
    ["outputs/figures/*.png (12 files)", "Forecasting, Report, conference_experiments", "reports"],
    ["outputs/agentic_run_summary.json", "run_pipeline.py", "Dashboard p1/p4/p8"],
    ["report/results_summary.md", "Report Agent", "reader"],
], [3.4, 1.6, 1.9])

# =========================================================================== #
# REFERENCES                                                                   #
# =========================================================================== #
h1("References")
for n, r in enumerate([
    'G. Hebrail and A. Berard, "Individual household electric power consumption," UCI Machine Learning Repository, 2012, doi: 10.24432/C58K54.',
    'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in <i>Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining</i>, 2016, pp. 785-794.',
    'F. Pedregosa <i>et al.</i>, "Scikit-learn: Machine learning in Python," <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825-2830, 2011.',
    'S. Diamond and S. Boyd, "CVXPY: A Python-embedded modeling language for convex optimization," <i>J. Mach. Learn. Res.</i>, vol. 17, no. 83, pp. 1-5, 2016.',
    'B. O\'Donoghue, E. Chu, N. Parikh, and S. Boyd, "Conic optimization via operator splitting and homogeneous self-dual embedding," <i>J. Optim. Theory Appl.</i>, vol. 169, no. 3, pp. 1042-1068, 2016.',
    'P. J. Goulart and Y. Chen, "Clarabel: An interior-point solver for conic programs with quadratic objectives," arXiv:2405.12762, 2024.',
    'Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex method," <i>Math. Program. Comput.</i>, vol. 10, no. 1, pp. 119-142, 2018.',
    'B. Stellato, G. Banjac, P. Goulart, A. Bemporad, and S. Boyd, "OSQP: An operator splitting solver for quadratic programs," <i>Math. Program. Comput.</i>, vol. 12, no. 4, pp. 637-672, 2020.',
], 1):
    col.append(Paragraph(r, S["ref"], bulletText=f"[{n}]"))
flush()

build(PDF_PATH, TITLE, AUTHOR_LINES[0])

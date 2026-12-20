"""Generate the client-facing understanding document (IEEE-style PDF).

    python scripts/generate_understanding_doc_pdf.py

Output: report/Project_Understanding_Document.pdf
Explains, in depth, which parts of the project are ready-made tools and which
parts were written from scratch. Library versions, code sizes and results are
read from the environment, the source files and the pipeline outputs at build time.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import platform

import pandas as pd
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors

from ieee_layout import *  # noqa: F401,F403  (styles, layout helpers, paths)

PDF_PATH = ROOT / "report" / "Project_Understanding_Document.pdf"
TITLE = ("Project Understanding Document: Tools Used and Components Built From Scratch "
         "in the AI-Based Energy Optimization System")
AUTHOR_LINES = ["ENGR 295A Graduate Master's Project", "Vertex Digital Solutions"]


def ver(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "-"


def loc(*rel: str) -> int:
    """Lines in the given files / folders (Python files only)."""
    n = 0
    for r in rel:
        path = ROOT / r
        files = [path] if path.is_file() else sorted(path.rglob("*.py"))
        n += sum(len(f.read_text().splitlines()) for f in files)
    return n


# ---- facts read from the project itself -------------------------------------
runsum = json.load(open(OUT / "agentic_run_summary.json"))
card = json.load(open(ROOT / "models" / "model_card.json"))
dq = pd.read_csv(OUT / "metrics" / "data_quality_summary.csv").set_index("metric")["value"]
mt = pd.read_csv(OUT / "metrics" / "model_metrics.csv")
sm = pd.read_csv(OUT / "optimization" / "scenario_summary.csv")
att = pd.read_csv(OUT / "optimization" / "binding_attribution_all_days.csv").set_index("constraint")
att_day = pd.read_csv(OUT / "optimization" / "binding_constraint_attribution.csv").set_index("constraint")
acct = pd.read_csv(OUT / "optimization" / "carbon_accounting_summary.csv").iloc[0]
cons = pd.read_csv(OUT / "optimization" / "constraint_report.csv")
audit = pd.read_csv(OUT / "audit_logs" / "audit_log.csv")
ds = pd.read_csv(ROOT / "data" / "processed" / "final_energy_process_dataset.csv", nrows=1).iloc[0]
xg = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
lr = mt[(mt.role == "primary") & (mt.model == "linear_regression")].iloc[0]
nv = mt[mt.model == "naive_same_hour_yesterday"].iloc[0]
act = sm[sm.baseline_type == "actual"].set_index("scenario")
bal, neu, rule = act.loc["balanced"], act.loc["balanced_energy_neutral"], act.loc["rule_based_peak_shaving"]
NDAYS = int(bal["days"])
DEMO = runsum["demo_date"]

L_AGENTS = loc("src", "run_pipeline.py")
L_DASH = loc("dashboard")
L_TESTS = loc("tests")
L_SCRIPTS = loc("scripts")
L_TOTAL = L_AGENTS + L_DASH + L_TESTS          # the system itself, without the PDF generators


def layers():
    """Four-layer picture: people, custom components, ready-made tools, data."""
    W = 496
    d = Drawing(W, 262)

    def band(y, h, label):
        d.add(Rect(0, y, W, h, fillColor=colors.HexColor("#f6f6f6"), strokeColor=colors.HexColor("#999999"), strokeWidth=0.6))
        d.add(String(6, y + h - 11, label, fontName="Times-Bold", fontSize=8, fillColor=BLACK))

    def boxes(y, h, items, fill):
        n = len(items)
        gap = 5
        w = (W - 12 - gap * (n - 1)) / n
        for i, lines in enumerate(items):
            x = 6 + i * (w + gap)
            d.add(Rect(x, y, w, h, fillColor=fill, strokeColor=BLACK, strokeWidth=0.8))
            for j, t in enumerate(lines):
                d.add(String(x + w / 2, y + h - 11 - 9 * j, t, fontName="Times-Bold" if j == 0 else "Times-Roman",
                             fontSize=7 if j == 0 else 6.4, fillColor=BLACK, textAnchor="middle"))

    band(214, 44, "PEOPLE")
    boxes(219, 24, [["Reviewer / plant engineer", "reads the dashboard, runs a plan, approves or rejects it"]], colors.white)
    band(140, 68, "BUILT FROM SCRATCH FOR THIS PROJECT  (the nine agents, the orchestrator, the tests)")
    boxes(146, 46, [["1 Data", "clean,", "simulate"], ["2 Features", "inputs", ">= 24 h old"], ["3 Forecast", "protocol,", "baselines"],
                    ["4 Optimize", "LP model,", "attribution"], ["5 Carbon", "cost / CO2", "split"], ["6 Safety", "7 checks", "PASS / FAIL"],
                    ["7 Audit", "one row", "per run"], ["8 Dashboard", "8 pages", "design"], ["9 Report", "figures,", "summary"]],
          colors.white)
    band(66, 68, "READY-MADE OPEN-SOURCE TOOLS  (general purpose; know nothing about energy)")
    boxes(72, 46, [["Tables, numbers", "pandas", "NumPy"], ["Learning", "scikit-learn", "XGBoost"], ["Optimization", "CVXPY", "Clarabel"],
                   ["Web pages", "Streamlit", "Plotly"], ["Charts, PDF", "Matplotlib", "ReportLab"], ["Support", "joblib, pytest", "Python std. lib."]],
          colors.HexColor("#e4e4e4"))
    band(0, 60, "DATA")
    boxes(6, 38, [["Real, public", "UCI household power dataset", "(one house, minute readings, 4 years)"],
                  ["Simulated by the project", "electricity price, grid carbon intensity,", "temperature, production mode, operating limits"]],
          colors.white)
    return d


# =========================================================================== #
title_block(TITLE, AUTHOR_LINES)
abstract(
    "This document is written for a reader who wants to understand the project in depth without reading the "
    "code. It answers two questions for every part of the system: is this a ready-made, publicly available "
    "tool, or was it designed and written specifically for this project? The system forecasts the hourly "
    "electricity load of a chemical facility one day ahead and recommends a 24-hour schedule that lowers cost "
    "and carbon emissions inside seven operating limits. It uses a small set of open-source Python libraries "
    "and one public dataset as building blocks. Everything that makes it an energy optimization system "
    f"(about {round(L_TOTAL, -2):,} lines of Python: the data preparation, the simulated price and carbon "
    "signals, the forecasting protocol, the optimization model, the constraint attribution, the safety check, "
    "the carbon accounting, the audit log, the dashboard and the tests) was written from scratch. For each "
    "tool the document states what it is, exactly which of its functions the project calls, and what the "
    "project had to add on top. For each custom component it states what was designed, how it works step by "
    "step, and what it produces. A worked example follows one recommendation through the whole system. "
    "No paid software, cloud service, database or language model is used.",
    "Project documentation, open-source software, load forecasting, linear programming, decision support, "
    "carbon accounting.")

# =========================================================================== #
h1("Purpose of this document")
p("The project contains two kinds of things that are easy to confuse. Some of it is software that already "
  "existed, was written by other people, and is free for anyone to use. The rest was thought out and "
  "written for this project. A reader who wants to judge the work needs to know which is which. This "
  "document separates the two, carefully and in detail.")
p("It is organised as follows. Section II explains the problem the system solves, with a small example. "
  "Section III shows the system as four layers. Section IV goes through every ready-made tool. Section V "
  "covers the data. Section VI goes through every component that was built from scratch. Section VII lists "
  "the design decisions the project made. Section VIII puts tool and custom work side by side. Section IX "
  "follows one real recommendation through the system. Sections X to XIII cover what is not in the "
  "project, the results, what would change for a real plant, and the known limits. A glossary is at the end.")

# =========================================================================== #
h1("The problem, in plain words")
p("A plant buys electricity every hour. Two things about that electricity change through the day:")
bl(["<b>Its price.</b> In this project's tariff a kWh costs about $0.065 at night and about $0.185 in the "
    "early evening, almost three times as much.",
    "<b>How much CO2 it causes.</b> When the sun is out the grid is cleaner; in the early evening, when "
    "demand is high and solar is gone, it is dirtier. This is called the grid's carbon intensity and is "
    "measured in grams of CO2 per kWh."])
h3("A small example")
p("Suppose the plant can run 100 kWh of work at 03:00 instead of 19:00, and it makes no difference to "
  "production when that work is done. At 19:00 it would cost 100 x $0.185 = $18.50. At 03:00 it costs "
  "100 x $0.065 = $6.50. The plant saves <b>$12.00</b> and has produced exactly the same. If the evening "
  "grid emits about 95 g more CO2 per kWh than the night grid, it also avoids about 9.5 kg of CO2.")
h3("Why it is not that simple")
p("A real plant cannot move load freely. It has rules:")
bl(["it may not run below a minimum load or above what the equipment can take;",
    "it may not exceed the peak demand agreed with the electricity supplier;",
    "it may not change load too quickly from one hour to the next;",
    "only part of the load in any hour is flexible;",
    "over the whole day it must still use roughly the same total energy, because energy use follows production."])
p("Finding the best 24 hourly values that respect all of these at once, and that balance cost against "
  "carbon, is a mathematical optimization problem. And because the plan is made the day before, the "
  "plant's load for tomorrow first has to be predicted. That is the whole project: <b>predict tomorrow's "
  "load, then compute the best legal schedule, then check it, cost it, record it and show it to a person.</b>")

# =========================================================================== #
h1("The system as four layers")
p("Fig. 1 shows the system as layers. The person at the top only sees the dashboard. Under it are the nine "
  "steps the project calls <b>agents</b>; these were written for this project. Each agent is an ordinary "
  "Python program with one job. The agents run one after another and each saves files that the next one "
  "reads. They are not chatbots, and no artificial-intelligence language model is involved. Under the "
  "agents are the ready-made tools they call. At the bottom is the data.")
figure(layers(), "The four layers of the system. White boxes in the second band were written for this project; "
                 "grey boxes are ready-made open-source tools.")
tc("The nine agents: job, input and output")
tbl(["#", "Agent", "Its job", "Takes in", "Hands over"], [
    ["1", "Data", "Clean the raw energy data and attach price, carbon and operating limits.", "The raw UCI text file", "One clean hourly table"],
    ["2", "Feature engineering", "Prepare the inputs the forecasting model learns from.", "The clean table", "A table of 25 input columns"],
    ["3", "Forecasting", "Predict tomorrow's load for each hour.", "The input columns", "Trained models and predictions"],
    ["4", "Optimization", "Find the cheapest and cleanest 24-hour schedule inside the limits, and explain which limits held it back.", "One day of load, price, carbon and limits", "A 24-hour schedule and an attribution table"],
    ["5", "Carbon accounting", "Convert the schedule into dollars and kilograms of CO2.", "A schedule", "Savings, split by source"],
    ["6", "Constraint safety", "Re-check the schedule against all seven limits.", "A schedule", "PASS or FAIL for each limit"],
    ["7", "Audit log", "Record every recommendation.", "The details of a run", "One new row in the log"],
    ["8", "Dashboard", "Show everything on eight web pages for review.", "All the files above", "Screens for a person"],
    ["9", "Report", "Write the figures and the results summary.", "All the result files", "Charts and a summary text"],
], [0.25, 1.1, 2.7, 1.5, 1.5])
h2("Three groups")
p("From here on, every part of the project is placed in one of three groups:")
bl(["<b>Ready-made tools.</b> Open-source software libraries written by other people and used here as "
    "building blocks, in the same way a builder uses bought bricks and cement.",
    "<b>Public data.</b> One real dataset downloaded from a public research repository.",
    "<b>Built from scratch.</b> Code, formulas, rules and screens designed and written for this project."])

# =========================================================================== #
h1("Ready-made tools, one by one")
p("All tools are free and open source. None of them knows anything about energy, chemical plants or carbon; "
  "each provides a general capability. Table II is the overview. The subsections that follow describe each "
  "tool: what it is, exactly what the project uses it for, and what the project had to add because the "
  "tool does not do it.")
tc("Ready-made software used in the project")
tbl(["Tool", "Version", "What kind of tool it is", "Used by", "Licence"], [
    ["Python", platform.python_version(), "Programming language", "everything", "PSF"],
    ["pandas", ver("pandas"), "Table handling", "all agents, dashboard", "BSD"],
    ["NumPy", ver("numpy"), "Numerical arithmetic", "all agents", "BSD"],
    ["scikit-learn", ver("scikit-learn"), "Machine-learning toolkit", "Forecasting Agent", "BSD"],
    ["XGBoost", ver("xgboost"), "Machine-learning algorithm", "Forecasting Agent", "Apache 2.0"],
    ["CVXPY", ver("cvxpy"), "Optimization modelling language", "Optimization Agent, extra studies", "Apache 2.0"],
    ["Clarabel", ver("clarabel"), "Mathematical solver (default)", "Optimization Agent", "Apache 2.0"],
    ["HiGHS / OSQP / SCS", f"{ver('highspy')} / {ver('osqp')} / {ver('scs')}", "Other mathematical solvers", "solver comparison; fallback", "MIT / Apache 2.0"],
    ["Streamlit", ver("streamlit"), "Web-page framework", "Dashboard", "Apache 2.0"],
    ["Plotly", ver("plotly"), "Interactive charts", "Dashboard", "MIT"],
    ["Matplotlib", ver("matplotlib"), "Static charts", "Forecasting and Report Agents", "PSF-based"],
    ["joblib", ver("joblib"), "Saving objects to disk", "Forecasting Agent", "BSD"],
    ["pytest", ver("pytest"), "Test runner", "Automated tests", "MIT"],
    ["ReportLab", ver("reportlab"), "PDF writer", "Report generators", "BSD"],
    ["Python standard library", "-", "Built into Python", "Audit Agent and others", "PSF"],
], [1.4, 1.2, 1.9, 1.9, 0.9])

h2("Python")
p("<b>What it is.</b> A general-purpose programming language, widely used for data and scientific work. "
  "<b>Use here.</b> Every file in the project is written in it. <b>What the project adds.</b> Everything: "
  "the language is only the material the system is written in.")

h2("pandas")
p("<b>What it is.</b> A library for working with tables of data, similar to a spreadsheet that is driven by "
  "code. It is the standard tool for this kind of work.")
p("<b>Use here.</b> Reading the 127 MB raw text file; combining date and time into a timestamp; averaging "
  "the 60 one-minute readings of each hour into one hourly value (<i>resample</i>); filling gaps "
  "(<i>ffill</i>, <i>interpolate</i>); looking back in time to build inputs such as 'load 24 hours ago' "
  "(<i>shift</i>) and 'average of the last week' (<i>rolling</i>); joining the forecast to the dataset "
  "(<i>merge</i>); averaging results over all test days (<i>groupby</i>); and reading and writing every "
  "CSV file that passes between agents.")
p("<b>What the project adds.</b> pandas performs an operation when asked. It does not decide that gaps of "
  "up to six hours should be filled forward, that outliers should be capped at four standard deviations, "
  "or that a look-back must be at least 24 hours. Those rules are the project's.")

h2("NumPy")
p("<b>What it is.</b> The basic library for fast arithmetic on lists of numbers in Python.")
p("<b>Use here.</b> Its random number generator, started from a fixed seed (42) so every run gives the "
  "same result, produces the randomness in the simulated price, carbon, temperature and production mode. "
  "Its percentile function gives the operating limits (for example the 98th percentile of load). Sine and "
  "exponential functions shape the daily and yearly curves. All the per-hour arithmetic in the safety "
  "check and the accounting uses it.")
p("<b>What the project adds.</b> The formulas themselves: which curve, which percentile, how much noise.")

h2("scikit-learn")
p("<b>What it is.</b> A general machine-learning toolkit [3] with many standard models and helper functions.")
p("<b>Use here.</b> Three things only: the <i>LinearRegression</i> model, used as a simple reference; the "
  "<i>StandardScaler</i>, which puts all inputs on the same scale before linear regression; and three "
  "error measures (mean absolute error, mean squared error, R2).")
p("<b>What the project adds.</b> scikit-learn offers a ready-made random train/test split, but the project "
  "does not use it, because shuffling time-ordered data would let the model see the future. The "
  "time-ordered split and the walk-forward rounds were written by hand. The percentage error (MAPE) is "
  "also computed by the project's own formula.")

h2("XGBoost")
p("<b>What it is.</b> A machine-learning algorithm [2] that builds many small decision trees, each one "
  "correcting the errors of the ones before. It is one of the most widely used methods for prediction "
  "from tables of numbers.")
p("<b>Use here.</b> It is the main forecasting model. The project calls <i>XGBRegressor</i>, fits it on "
  "the training data, asks it for predictions on the test data, and asks it which inputs it found most "
  "useful ('gain' importance).")
p("<b>What the project adds.</b> XGBoost supplies the learning algorithm and nothing else. The project "
  "decides what the model is allowed to see (25 inputs, none newer than 24 hours), how it is configured "
  "(400 trees, depth 5, learning rate 0.05 and five further settings), how it is tested (Section VI-D), "
  "and what it is compared against.")

h2("CVXPY")
p("<b>What it is.</b> A language for writing down optimization problems in Python [4]. The user states "
  "the unknowns, the goal and the rules in a form close to the mathematics; CVXPY translates that into "
  "the format a solver needs and brings back the answer.")
p("<b>Use here.</b> The scheduling problem is written with it: 24 unknowns (one load value per hour), one "
  "goal, and seven families of rules. After solving, the project also reads the <i>dual value</i> of each "
  "rule from CVXPY; these are the 'shadow prices' used to explain the plan.")
p("<b>What the project adds.</b> The entire content of the problem. CVXPY is like a blank form: it does "
  "not know what to minimise, which limits a plant has, or what the numbers mean afterwards.")

h2("Clarabel, and the other solvers")
p("<b>What they are.</b> A solver is the program that does the actual calculation and finds the best "
  "values. <i>Clarabel</i> [5] is the solver CVXPY chooses by default for this problem. <i>HiGHS</i>, "
  "<i>OSQP</i> and <i>SCS</i> are alternatives.")
p("<b>Use here.</b> Clarabel solves every schedule in the project, in about 4 milliseconds each. SCS is "
  "named in the code as a fallback if the default solver fails; that has not happened. HiGHS and OSQP "
  "appear only in a side study that compares solver speed.")
p("<b>What the project adds.</b> Nothing inside the solver. The project's work is in what is given to it "
  "and in what is done with the result.")

h2("Streamlit")
p("<b>What it is.</b> A framework that turns a Python script into a web page, with ready-made controls "
  "such as sliders, drop-down lists, buttons and tables.")
p("<b>Use here.</b> It runs the dashboard: the sidebar navigation between eight pages, the date pickers "
  "and filters, the cost-weight and carbon-weight sliders, the 'Run optimization' button, the data "
  "tables, the CSV download, and the caching that keeps pages fast.")
p("<b>What the project adds.</b> All eight pages: what each shows, in what order, with what wording; the "
  "visual style (colours, fonts, the 'readout' strip, the PASS/FAIL banner); and the behaviour when a "
  "result file does not exist yet.")

h2("Plotly and Matplotlib")
p("<b>What they are.</b> Two charting libraries. Plotly draws interactive charts for web pages; "
  "Matplotlib draws image files.")
p("<b>Use here.</b> Plotly draws every chart on the dashboard (lines, bars, a scatter plot, and the "
  "price and carbon colour strips). Matplotlib draws the twelve PNG images in outputs/figures that go "
  "into the written reports.")
p("<b>What the project adds.</b> Which charts exist and what they show. The main schedule chart, which "
  "places baseline and optimized load above a price strip and a carbon strip so the reader can see why "
  "load moved, was designed for this project.")

h2("joblib, pytest and ReportLab")
p("<b>joblib</b> saves the six trained model files to disk. <b>pytest</b> finds and runs the 15 automated "
  "checks and reports pass or fail; the checks themselves were written for the project. <b>ReportLab</b> "
  "writes PDF files; the page layout and all text of the PDF reports were written for the project.")

h2("Python standard library")
p("These modules come with Python and need no installation. <i>hashlib</i> computes the SHA-256 "
  "fingerprint stored with each audit record. <i>uuid</i> supplies the random part of each run "
  "identifier. <i>datetime</i> reads the real clock in UTC. <i>json</i> and <i>pathlib</i> read and write "
  "small settings files and build file paths.")

# =========================================================================== #
h1("Data: what is real and what is simulated")
p("The project uses one public dataset and no private data.")
h2("The real part")
p("The base electricity load comes from the <b>UCI Individual Household Electric Power Consumption</b> "
  "dataset [1], a well-known public research dataset: one house, measured every minute for almost four "
  "years (December 2006 to November 2010). The project converts it into "
  f"{int(dq['rows']):,} hourly values and multiplies it so that it has the size of a plant "
  f"(about {float(dq['avg_energy_load_kwh']):,.0f} kWh per hour on average). It is real measured "
  "electricity use, but of a house, not of a factory.")
h2("The simulated part")
p("Everything that makes the table look like a plant was created by formulas written for this project:")
tc("Origin of every kind of data in the project")
tbl(["Data", "Origin", "How it is produced"], [
    ["Base electricity load", "Public dataset (real)", "UCI household readings, averaged to hours, cleaned and rescaled by the project."],
    ["'Continuous' and 'batch' load", "Built from scratch", "The steady part is 65% of a 24-hour moving average of the load; the pulsed part is whatever is above it."],
    ["Electricity price", "Built from scratch (simulated)", "Five price bands through the day ($0.065 night, $0.095 morning, $0.110 daytime, $0.185 evening peak, $0.090 late evening); +25% on summer afternoons; -12% at weekends; random variation of about 6% per day and 2% per hour."],
    ["Grid carbon intensity", "Built from scratch (simulated)", "A base of 470 g/kWh, a dip of up to 190 g around midday that is deeper in summer (solar), a bump of up to 95 g around 19:00, and random day-to-day variation (wind)."],
    ["Ambient temperature", "Built from scratch (simulated)", "Warm in summer and cold in winter, warmer in the afternoon than at night, plus slow random drift."],
    ["Production mode", "Built from scratch (simulated)", "One of normal, high demand or start-up, drawn at random for each day (weekends always normal)."],
    ["Seven operating limits", "Built from scratch", f"Rules applied to the load data: minimum = 0.9 x the 1st percentile ({ds['min_load_kwh']:,.0f} kWh); peak cap = the 98th percentile ({ds['peak_cap_kwh']:,.0f} kWh); maximum = 1.15 x peak cap ({ds['max_load_kwh']:,.0f} kWh); ramp limit = 1.05 x the largest hourly change seen; shiftable share = 20%; daily energy within plus or minus 2%."],
], [1.5, 1.5, 4.0])
note("no real chemical-plant data is used anywhere. The load is a household rescaled to plant size, and "
     "price, carbon and limits are simulated. The results therefore show that the method works; they are "
     "not a savings forecast for a specific site. The project states this on its dashboard and in its "
     "reports.", "Important")

# =========================================================================== #
h1("Built from scratch, component by component")
p(f"The system's own code is about <b>{round(L_TOTAL, -2):,} lines of Python</b>: {L_AGENTS:,} lines for "
  f"the agents and the pipeline, {L_DASH:,} for the dashboard and {L_TESTS:,} for the tests. A further "
  f"{L_SCRIPTS:,} lines generate the PDF documents. Table IV is the overview; each component is then "
  "described in its own subsection: what was designed, how it works, and what it produces.")
tc("Components designed and written for this project")
tbl(["Component", "File", "Lines", "Tools it relies on"], [
    ["Settings", "src/utils/config.py", loc("src/utils/config.py"), "none"],
    ["Data Agent", "src/agents/data_agent.py", loc("src/agents/data_agent.py"), "pandas, NumPy"],
    ["Feature Agent", "src/agents/feature_agent.py", loc("src/agents/feature_agent.py"), "pandas, NumPy"],
    ["Forecasting Agent", "src/agents/forecasting_agent.py", loc("src/agents/forecasting_agent.py"), "XGBoost, scikit-learn, Matplotlib, joblib"],
    ["Optimization Agent", "src/agents/optimization_agent.py", loc("src/agents/optimization_agent.py"), "CVXPY, Clarabel"],
    ["Multi-day study", "src/agents/experiments.py", loc("src/agents/experiments.py"), "pandas"],
    ["Extra studies", "src/agents/conference_experiments.py", loc("src/agents/conference_experiments.py"), "CVXPY, solvers, Matplotlib"],
    ["Constraint Safety Agent", "src/agents/constraint_agent.py", loc("src/agents/constraint_agent.py"), "NumPy, pandas"],
    ["Carbon Accounting Agent", "src/agents/carbon_agent.py", loc("src/agents/carbon_agent.py"), "pandas"],
    ["Audit Agent", "src/agents/audit_agent.py", loc("src/agents/audit_agent.py"), "Python standard library, pandas"],
    ["Orchestrator", "src/agents/orchestrator.py", loc("src/agents/orchestrator.py"), "none"],
    ["Report Agent", "src/agents/report_agent.py", loc("src/agents/report_agent.py"), "Matplotlib, pandas"],
    ["Pipeline runner", "run_pipeline.py", loc("run_pipeline.py"), "none"],
    ["Dashboard", "dashboard/ (app, common, 8 pages)", L_DASH, "Streamlit, Plotly"],
    ["Automated tests", "tests/test_pipeline.py", L_TESTS, "pytest"],
    ["Report generators", "scripts/", L_SCRIPTS, "ReportLab"],
], [1.7, 2.6, 0.6, 2.4])

h2("Settings file")
p("One file holds every file path and every number that controls the project: the random seed, the "
  "plant size, the 80/20 split, the number of validation rounds, the forecast horizon, the default "
  "weights, the 20% shift limit, the 2% energy band, the five weighting scenarios and the names of the "
  "seven constraint families. Every other file reads from it, so a value is changed in one place only.")

h2("Data Agent")
p("<b>Designed:</b> the recipe that turns a raw household file into a plant-like dataset.")
steps(["Read date, time and power from the raw file; unreadable or duplicate timestamps are removed.",
       "Average the minute readings into hourly values.",
       "Fill short gaps (up to 6 hours) with the last known value and longer ones with a straight line.",
       "Cap extreme values at the average plus four standard deviations.",
       "Rescale so the average is plant-sized.",
       "Generate temperature and production mode.",
       "Split the load into a steady 'continuous' part and a pulsed 'batch' part.",
       "Generate the hourly electricity price and carbon intensity.",
       "Compute the operating limits from the load.",
       "Save the table, and write a data-quality report and a data dictionary that labels every column as real, simulated or derived."])
p(f"<b>Produces:</b> one table of {int(dq['rows']):,} rows and 19 columns with no missing values and no "
  "duplicate timestamps. The simulators in steps 6 to 9 are the largest piece of original work here.")

h2("Feature Engineering Agent")
p("<b>Designed:</b> the 25 input columns and the rule that governs them. Because the plan is made a day "
  "ahead, nothing the model looks at may be newer than 24 hours. The agent builds:")
bl(["<b>calendar inputs</b>: hour of day, day of week and month, each written as a point on a circle so "
    "that 23:00 and 00:00 are neighbours, plus a weekend flag;",
    "<b>known-in-advance inputs</b>: temperature and the planned production mode;",
    "<b>history inputs</b>: the load at the same hour 1, 2 and 7 days earlier, and the average of the last "
    "day and the last week;",
    "<b>process-aware inputs</b>: the same kind of history, but separately for the steady part and the "
    "pulsed part of the load."])
p("These are grouped into two competing recipes, 'uniform' (16 inputs) and 'process-aware' (20 inputs), "
  "so that the idea of treating the two parts of the load separately can be tested fairly.")

h2("Forecasting Agent")
p("<b>Designed:</b> not the learning algorithm (that is XGBoost) but the <b>protocol</b>: the procedure "
  "that makes the accuracy figures trustworthy.")
steps([f"<b>Split by time.</b> The first 80% of the timeline ({card['train_rows']:,} hours) is for learning, "
       f"the last 20% ({card['test_rows']:,} hours) is for testing. Nothing is shuffled.",
       "<b>Validate inside the learning part.</b> Five rounds; in each, the model learns from the past and "
       "is scored on the next block of about 86 days.",
       "<b>Choose the input recipe</b> from those five rounds only, without looking at the test data.",
       "<b>Train the final models</b> (XGBoost and linear regression, each with both recipes).",
       "<b>Score once</b> on the test data, alongside two naive baselines ('same as yesterday', 'same as last week').",
       "<b>Save</b> the models, the predictions, the scores, a 'model card' describing how the model was made, and five diagnostic charts."])
p(f"<b>Produces today:</b> XGBoost has an average percentage error of {xg['MAPE_pct']:.1f}% and R2 of "
  f"{xg['R2']:.2f}; linear regression {lr['MAPE_pct']:.1f}% and {lr['R2']:.2f}; 'same as yesterday' "
  f"{nv['MAPE_pct']:.1f}% and {nv['R2']:.2f}. XGBoost is the best of these, but the accuracy is modest "
  "because a single household is very irregular. The two input recipes score almost the same.")

h2("Optimization Agent")
p("<b>Designed:</b> the mathematical model of the scheduling problem. This is the centre of the project.")
h3("The unknowns")
p("24 numbers: the planned load in each hour of the day.")
h3("The goal")
code("""
minimise   (cost weight)   x  cost of the plan   / cost of the unchanged day
         + (carbon weight) x  carbon of the plan / carbon of the unchanged day
""")
p("Dividing each term by its value for the unchanged day turns dollars and grams into fractions, so they "
  "can be added. The two weights are rescaled to add up to 1. With weights 0.5 and 0.5 the plan is "
  "'balanced'; with 1 and 0 it looks only at cost; with 0 and 1 only at carbon.")
h3("The seven rules")
tc("The seven constraint families of the optimization model")
tbl(["#", "Rule", "Kind", "In words"], [
    ["1", "Minimum operating load", "physical", "Never run below the minimum load."],
    ["2", "Maximum operating load", "physical", "Never exceed what the equipment can take."],
    ["3", "Peak cap", "contractual", "Never exceed the peak demand agreed with the supplier."],
    ["4", "Ramp limit", "physical", "Do not change load too fast from one hour to the next."],
    ["5", "Shiftable load", "operational", "Each hour may move at most 20% above or below its original value."],
    ["6", "Daily energy budget", "policy", "The day may not use more than 2% extra energy."],
    ["7", "Production preservation", "policy", "The day may not use more than 2% less energy."],
], [0.3, 1.8, 1.0, 3.9])
h3("Binding-constraint attribution")
p("An ordinary optimizer returns a schedule and stops. This agent also answers the question a manager "
  "would ask next: <b>what stopped us from saving more?</b> It does so in two ways. First, it reads the "
  "solver's shadow price for each rule; a shadow price above zero means that rule is holding the plan "
  "back. Second, it solves the same day seven more times, each time loosening one rule (for example "
  "raising the peak cap by 10%), and records how much more would have been saved. The project presents "
  "this as its original contribution.")
h3("Comparator and safety net")
p("The agent also contains a simple rule of thumb ('move 20% of the 17:00 to 21:00 load into the night') "
  "so the optimizer can be compared with what an operator might do by hand, and a safety net: if no "
  "solution is found, the unchanged day is returned.")

h2("Multi-day study and extra studies")
p(f"<b>Designed:</b> the experiments that turn one example into evidence. The multi-day study solves "
  f"every one of the {NDAYS} test days, for two kinds of baseline (the actual load and the forecast), "
  f"with seven kinds of plan each: {NDAYS * 14:,} schedules in total. Every one is costed and "
  "safety-checked. The extra studies measure how savings grow when the shiftable share is varied from 5% "
  "to 30%, and compare the speed of three solvers.")

h2("Constraint Safety Agent")
p("<b>Designed:</b> a second opinion. It takes a finished schedule and recalculates all seven limits "
  "from the numbers in it, without asking the optimizer whether it succeeded. For each limit it reports "
  "the margin (how much room is left), PASS or FAIL, and whether the plan is pressed against that limit "
  "(within 1%). One FAIL rejects the whole plan. A test in the project deliberately breaks a schedule to "
  "confirm that this agent catches it.")

h2("Carbon Accounting Agent")
p("<b>Designed:</b> the accounting rules. Cost is load times price, hour by hour; CO2 is load times "
  "carbon intensity. The original part is the <b>split</b>: because a plan may use up to 2% less energy, "
  "part of any saving comes simply from using less. The agent values the unused energy at the day's "
  "average price and average carbon intensity, calls that 'saving from using less energy', and calls "
  "the remainder 'saving from moving load in time'. Only the second is a genuine scheduling gain, and "
  "the two are always reported separately.")

h2("Audit Logging Agent")
p("<b>Designed:</b> what is recorded about each recommendation and how it can be traced. Each run gets "
  "an identifier built from the real date and time; a fingerprint of its inputs, so that two runs with "
  "identical inputs can be recognised; the version of the forecasting model; and 32 fields in total, "
  "covering settings, costs, CO2, the safety verdict and the name of the saved schedule file. Each run "
  f"adds one row to the log; existing rows are not edited. The log currently holds {len(audit)} runs.")

h2("Orchestrator")
p("<b>Designed:</b> the order of work for one recommendation, used both by the pipeline and by the "
  "dashboard button: optimize; safety-check; if the check fails, reduce the shiftable share by a fifth "
  "and try again, up to three attempts; account; save the schedule, the check report and the "
  "attribution; write the audit row.")

h2("Report Agent and pipeline runner")
p("The Report Agent draws six charts of the data and writes a results summary in which every number is "
  "read from an output file and every target is marked 'met' or 'not met' by a comparison in the code, "
  "so the summary cannot drift from the results. The pipeline runner executes all steps in order with "
  "one command and chooses the demonstration day automatically as the day with the <b>median</b> saving, "
  f"so the example shown is typical and not the best case. A full run takes {runsum['total_seconds']:.0f} seconds.")

h2("Dashboard")
p("<b>Designed:</b> eight pages, their content and their appearance.")
tc("The eight dashboard pages")
tbl(["Page", "What it shows", "What the user can do"], [
    ["1. Project overview", "Status of the last run, data source, the pipeline steps, which output files are ready.", "Read."],
    ["2. Dataset overview", "Size and date range of the data, load over time, load by hour and weekday, price and carbon by hour, which columns are real or simulated.", "Filter by date and production mode."],
    ["3. Forecasting results", "Accuracy figures, actual against predicted, errors, which inputs matter, all models compared.", "Choose model and dates."],
    ["4. Optimization recommendation", "The recommended schedule against the original, savings, PASS/FAIL, hour-by-hour table, which limits held savings back.", "Choose a day, set cost and carbon weights, press Run optimization."],
    ["5. Carbon accounting", "Cost and CO2 before and after, by hour, and the split between moving load and using less energy.", "Choose any logged run."],
    ["6. Constraint safety", "The seven checks with margins, and the plan drawn against its limits.", "Choose any logged run."],
    ["7. Audit log", "Every run ever made, with all recorded fields.", "Filter; download as CSV."],
    ["8. Final summary", "Accuracy, savings and safety in one place; each proposal target marked met or not met.", "Read."],
], [1.6, 3.7, 1.7])

h2("Automated tests")
p("<b>Designed:</b> 15 checks that guard the claims the project makes. They confirm that the data is "
  "clean; that the tested inputs use no information newer than 24 hours; that the test period comes "
  "after the training period; that XGBoost beats the baselines; that the optimizer respects all seven "
  "limits for every kind of plan; that an energy-neutral plan really uses the same energy; that the two "
  "parts of a saving add up to the total; that a deliberately broken schedule is rejected; that weights "
  "are rescaled correctly; that shadow prices agree with the 'what if' re-solves; and that the audit log "
  "only grows. All 15 pass.")

h2("The four main original ideas")
steps([
    "<b>Binding-constraint attribution.</b> Every plan comes with an explanation of which limits stopped it "
    "from saving more, and by how much.",
    "<b>Honest savings accounting.</b> Savings from moving load in time are reported separately from "
    "savings that come simply from using less energy.",
    "<b>A day-ahead forecasting protocol with no look-ahead by design.</b> Inputs are restricted to "
    "information at least 24 hours old, and model choices are made without touching the test data.",
    "<b>A separate safety check and an audit record for every recommendation.</b> The plan is re-checked "
    "by different code from the code that produced it, and every run is logged with a fingerprint of its inputs.",
])

# =========================================================================== #
h1("Design decisions made by the project")
p("A useful way to see what is custom is to list the choices no tool made. Each value below was chosen "
  "for this project and is set in one place (the settings file or the agent named).")
tc("Project-specific design choices")
tbl(["Decision", "Value chosen", "Where", "Effect"], [
    ["Plant size", "average of 900 kWh per hour before the load split", "Settings", "Scales the household data to a plant."],
    ["Gap filling", "forward-fill up to 6 hours, then straight line", "Data Agent", "No missing values remain."],
    ["Outlier cap", "average + 4 standard deviations", "Data Agent", "Removes extreme spikes."],
    ["Steady share of load", "65% of a 24-hour moving average", "Data Agent", "Defines 'continuous' and 'batch' load."],
    ["Price bands", "$0.065 / 0.095 / 0.110 / 0.185 / 0.090 per kWh", "Data Agent", "Creates the incentive to shift load out of the evening."],
    ["Carbon curve", "470 g base, midday dip, evening bump", "Data Agent", "Creates the incentive to shift load towards midday."],
    ["Peak cap", "98th percentile of load", "Data Agent", "The contractual limit."],
    ["Forecast horizon", "24 hours", "Settings", "No input may be newer than a day."],
    ["Train / test split", "first 80% / last 20%, in time order", "Settings", "The model is scored on data it never saw."],
    ["Validation", "5 walk-forward rounds", "Settings", "Chooses the input recipe fairly."],
    ["XGBoost settings", "400 trees, depth 5, learning rate 0.05", "Forecasting Agent", "Size and caution of the model."],
    ["Default weights", "cost 0.5, carbon 0.5", "Settings", "The 'balanced' plan."],
    ["Shiftable share", "20% of each hour's load", "Settings", "The main limit on savings."],
    ["Energy band", "plus or minus 2% per day", "Settings", "Keeps production essentially unchanged."],
    ["'What if' relaxation", "10% (1% of daily energy for the two energy rules)", "Settings", "Size of the loosening tested in the attribution."],
    ["'Binding' threshold", "within 1% of a limit", "Settings", "When the safety agent flags a limit as reached."],
    ["Retry rule", "shift share x 0.8, at most 3 attempts", "Orchestrator", "What happens if a safety check fails."],
    ["Demonstration day", "the median-savings day", "Pipeline runner", "The example is typical, not the best."],
    ["Random seed", "42", "Settings", "Every run reproduces the same numbers."],
], [1.5, 2.3, 1.2, 2.0])

# =========================================================================== #
h1("Side by side: tool and custom work in each agent")
tc("For each agent: what the ready-made tool provides and what the project adds")
tbl(["Agent", "Ready-made part", "Custom part"], [
    ["1 Data", "pandas reads the file and does the table operations; the UCI dataset supplies the raw load.",
     "Every decision about how to clean, rescale and split the load, and all simulated signals and limits."],
    ["2 Features", "pandas shift and rolling-average functions.", "Which features exist, the 24-hour rule, the two recipes."],
    ["3 Forecasting", "XGBoost and scikit-learn fit the models and compute error measures.",
     "The split, the validation rounds, the selection rule, the baselines, the settings, the charts."],
    ["4 Optimization", "CVXPY expresses the problem; Clarabel solves it and returns shadow prices.",
     "The goal, the seven rules, the attribution method, the comparator, the multi-day study."],
    ["5 Carbon accounting", "pandas arithmetic.", "The accounting formulas and the shifting / less-energy split."],
    ["6 Constraint safety", "NumPy arithmetic.", "All seven checks, the tolerance, the verdict."],
    ["7 Audit log", "Python's hashlib, uuid and datetime.", "What is recorded and how runs are identified."],
    ["8 Dashboard", "Streamlit serves the pages; Plotly draws the charts.", "All eight pages, their content, wording and design."],
    ["9 Report", "Matplotlib draws charts.", "The summary text and the automatic met / not-met verdicts."],
], [1.2, 2.7, 3.1])

# =========================================================================== #
h1("One recommendation, followed through the system")
p(f"To make the division concrete, this section follows the pipeline's demonstration day, <b>{DEMO}</b>, "
  "from start to finish, and says at each step what was a tool and what was the project's own work.")
tc("The demonstration day, step by step")
tbl(["Step", "What happens", "Tool at work", "Project's own work at this step"], [
    ["1", "The day's 24 hourly loads, prices, carbon intensities and limits are picked out of the dataset.", "pandas", "The dataset itself and its limits (Data Agent)."],
    ["2", f"The scheduling problem is written down with balanced weights and solved. Status: optimal. Objective {json.load(open(OUT / 'optimization' / 'optimization_summary.json'))['objective']:.4f} (1.0 would mean no change).", "CVXPY, Clarabel", "The goal and the seven rules."],
    ["3", "Load is raised by the full 20% in the cheap night hours and the cleaner morning and midday hours, and cut by the full 20% through the late afternoon and evening (15:00 to 23:00).", "-", "This behaviour follows from the model the project wrote."],
    ["4", f"Seven 'what if' re-solves. Result: only two rules held the plan back. Loosening the shiftable share would save a further ${att_day.loc['shiftable_load', 'extra_cost_saving_usd']:.2f}; lowering the production floor a further ${att_day.loc['production_preservation', 'extra_cost_saving_usd']:.2f}.", "CVXPY, Clarabel", "The attribution method."],
    ["5", f"The safety agent recalculates the seven limits: {int((cons['status'] == 'PASS').sum())} of 7 pass. The shift limit is reached in {int(cons.set_index('constraint').loc['shiftable_load', 'hours_binding'])} of 24 hours.", "NumPy", "The seven checks."],
    ["6", f"Accounting: cost falls from ${acct['baseline_cost_usd']:,.2f} to ${acct['optimized_cost_usd']:,.2f}, a saving of ${acct['cost_savings_usd']:.2f} ({acct['cost_savings_pct']:.1f}%). CO2 falls from {acct['baseline_co2_kg']:,.0f} to {acct['optimized_co2_kg']:,.0f} kg, {acct['co2_avoided_kg']:.0f} kg avoided ({acct['co2_reduction_pct']:.1f}%).", "pandas", "The accounting rules."],
    ["7", f"The split: ${acct['cost_savings_from_shifting_usd']:.2f} of the cost saving and {acct['co2_avoided_from_shifting_kg']:.0f} kg of the CO2 come from moving load in time; ${acct['cost_savings_from_less_energy_usd']:.2f} and {acct['co2_avoided_from_less_energy_kg']:.0f} kg come from using 2% less energy.", "-", "The split is the project's own idea."],
    ["8", f"The run is saved as three files and one audit row, identified as {runsum['latest_run_id']}.", "hashlib, uuid, datetime", "The audit record."],
    ["9", "The plan appears on dashboard page 4 with a green 'All safety checks passed' banner, for a person to review.", "Streamlit, Plotly", "The page and its design."],
], [0.35, 3.5, 1.1, 2.05])
p("The whole sequence takes well under a second. The tools did the table handling, the solving and the "
  "drawing. What to solve, how to check it, how to cost it and how to explain it came from the project.")

# =========================================================================== #
h1("What is not in the project")
bl(["<b>No language model or chatbot</b> is used when the system runs. "
    "The word 'agent' means a program with one job.",
    "<b>No paid or licensed software.</b> Every tool is free and open source.",
    "<b>No cloud service and no internet connection</b> is needed to run it; it runs on one computer.",
    "<b>No database.</b> All data and results are ordinary files (CSV, JSON, PNG).",
    "<b>No connection to plant equipment.</b> The system produces a recommendation for a person to review.",
    "<b>No real plant data</b> and no real tariff or grid-emissions feed."])

# =========================================================================== #
h1("What it achieves today")
tc("Current results of the system")
tbl(["Measure", "Result"], [
    ["Data processed", f"{int(dq['rows']):,} hourly records, {dq['start'][:10]} to {dq['end'][:10]}"],
    ["Days used to test the scheduler", f"{NDAYS}"],
    ["Forecast accuracy (XGBoost)", f"Average percentage error {xg['MAPE_pct']:.1f}%, R2 {xg['R2']:.2f}. Better than simple baselines; below the proposal target (9.7%, 0.91) because household data is very irregular."],
    ["Average saving, balanced plan", f"{bal['cost_savings_pct_mean']:.1f}% of cost and {bal['co2_reduction_pct_mean']:.1f}% of CO2"],
    ["Average saving with no change in total energy", f"{neu['cost_savings_pct_mean']:.1f}% of cost and {neu['co2_reduction_pct_mean']:.1f}% of CO2 (${neu['cost_savings_usd_per_day']:.0f} and {neu['co2_avoided_kg_per_day']:.0f} kg CO2 per day)"],
    ["Largest average cost saving (cost-only plan)", f"{act.loc['cost_only', 'cost_savings_pct_mean']:.1f}%; proposal target of 12 to 18% not met"],
    ["Simple rule of thumb, for comparison", f"{rule['cost_savings_pct_mean']:.1f}% of cost, and it breaks a limit on {100 - rule['days_all_constraints_pass']:.0f}% of days"],
    ["Operating limits respected by the optimizer", f"On {bal['days_all_constraints_pass']:.0f}% of test days"],
    ["Which limits hold savings back", f"The shiftable share and the production floor, on {att.loc['shiftable_load', 'days_binding_pct']:.0f}% of days; the peak cap on {att.loc['peak_cap', 'days_binding_pct']:.0f}%; the others never"],
    ["Time to compute one day's plan", "About 4 thousandths of a second"],
    ["Time to run the whole pipeline", f"{runsum['total_seconds']:.0f} seconds"],
    ["Automated checks", "15 of 15 pass"],
], [2.6, 4.4])

# =========================================================================== #
h1("What would change for a real plant")
p("Because the custom work is separated into agents, it is possible to say which parts would have to be "
  "replaced to use the system at a real site and which would stay as they are.")
tc("Parts to replace and parts to keep for a real site")
tbl(["Part", "Today", "For a real plant"], [
    ["Load history", "Household data rescaled", "Replace with the plant's own metered hourly load."],
    ["Price", "Simulated tariff", "Replace with the plant's actual tariff or day-ahead market prices."],
    ["Carbon intensity", "Simulated curve", "Replace with a grid-operator or commercial emissions feed."],
    ["Temperature, production mode", "Simulated", "Replace with a weather forecast and the real production plan."],
    ["Operating limits", "Derived from percentiles of the load", "Replace with engineering values supplied by the plant."],
    ["Shiftable share", "A flat 20% in every hour", "Replace with what the plant's processes can actually move, hour by hour."],
    ["Forecasting protocol", "Custom", "Keep; retrain on the real data."],
    ["Optimization model and attribution", "Custom", "Keep; the rules may need extending for specific equipment."],
    ["Safety check, accounting, audit, dashboard", "Custom", "Keep."],
], [2.0, 2.0, 3.0])
p("In short, the simulated inputs are stand-ins. The method, which is the part built from scratch, does "
  "not depend on them.")

# =========================================================================== #
h1("Known limits")
p("The project's own reports list its limits, and a close reading of the code adds several more. The "
  "main ones are:")
bl(["The data is a household, not a plant, and price, carbon and limits are simulated, so the size of the "
    "savings is illustrative.",
    "The forecast is not accurate enough to meet the proposal targets on this data.",
    "The headline savings assume tomorrow's load is known exactly. Plans built on the forecast are "
    "measured against the forecast, not against what really happened, so the cost of forecast error has "
    "not yet been measured.",
    "The steady / pulsed split of the load uses a moving average centred on the current hour, so the "
    "'process-aware' inputs contain some information that is only about 13 hours old instead of 24. The "
    "effect on accuracy appears small, but it should be corrected.",
    "The safety check recalculates the limits but reads the limit values from the schedule the optimizer "
    "produced, so it is not fully independent.",
    "With the present limit values, only the shiftable share, the production floor and occasionally the "
    "peak cap ever restrict the plan."])
p("These are described fully, with suggested fixes, in the companion document <i>Complete Technical "
  "Guide</i> (report/Project_Complete_Guide.pdf), which also explains every formula and every result.")

# =========================================================================== #
h1("Summary")
p("The project stands on well-known open-source tools for the general tasks: handling tables, fitting a "
  "model, solving an optimization problem, drawing charts and serving web pages. Everything specific to "
  "energy scheduling was designed and written for this project: how the data is prepared and simulated, "
  "what the forecast may use and how it is tested, what the optimizer is asked to minimise and under "
  "which rules, how the result is explained, checked, costed and recorded, and how it is shown to the "
  "person who approves it.")

h1("Appendix A. Glossary")
tc("Terms used in this document")
tbl(["Term", "Meaning"], [
    ["Agent", "In this project: a Python program with one job. Not a chatbot."],
    ["Baseline", "The load the plant would have had with no changes. Savings are measured against it."],
    ["Binding", "A limit the plan is pressed right up against; it is what stops further savings."],
    ["Carbon intensity", "Grams of CO2 emitted per kWh of grid electricity in a given hour."],
    ["Constraint", "A rule the schedule must obey."],
    ["Day-ahead", "The plan for tomorrow is made today, using only what is known today."],
    ["Feature", "An input column the forecasting model looks at."],
    ["kWh", "Kilowatt-hour, a unit of energy. Here, one row is one hour, so 'load in kWh' is the energy used in that hour."],
    ["Linear program", "An optimization problem in which the goal and all rules are straight-line formulas. It can be solved exactly and very fast."],
    ["MAPE", "Mean absolute percentage error: the forecast's average miss, as a percentage."],
    ["Open source", "Software whose code is public and free to use."],
    ["R2", "Share of the variation in the data that the model explains: 1 is perfect, 0 is no better than guessing the average."],
    ["Shadow price (dual value)", "A number from the solver for each rule: how much the goal would improve if that rule were loosened slightly."],
    ["Solver", "The program that calculates the best values for an optimization problem."],
    ["Walk-forward validation", "Repeated rounds of learning from the past and testing on the next block of time."],
], [1.8, 5.2])

references([
    'G. Hebrail and A. Berard, "Individual household electric power consumption," UCI Machine Learning Repository, 2012, doi: 10.24432/C58K54.',
    'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in <i>Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining</i>, 2016, pp. 785-794.',
    'F. Pedregosa <i>et al.</i>, "Scikit-learn: Machine learning in Python," <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825-2830, 2011.',
    'S. Diamond and S. Boyd, "CVXPY: A Python-embedded modeling language for convex optimization," <i>J. Mach. Learn. Res.</i>, vol. 17, no. 83, pp. 1-5, 2016.',
    'P. J. Goulart and Y. Chen, "Clarabel: An interior-point solver for conic programs with quadratic objectives," arXiv:2405.12762, 2024.',
])

build(PDF_PATH, TITLE, AUTHOR_LINES[0])

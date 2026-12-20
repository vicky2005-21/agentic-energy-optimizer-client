import importlib.metadata as md
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.utils import config as C

D.header("Tools and code",
         "Which parts are ready-made open-source tools, which parts were written from scratch for this project, "
         "and the code itself.")

card = D.load_json(C.MODEL_CARD_FILE)
trained = {"xgboost": card.get("versions", {}).get("xgboost"), "scikit-learn": card.get("versions", {}).get("sklearn")}


def ver(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return f"{trained[pkg]} (used to train)" if trained.get(pkg) else "used offline"


def lines(rel: str) -> int:
    p = C.ROOT / rel
    files = [p] if p.is_file() else sorted(p.rglob("*.py")) if p.exists() else []
    return sum(len(f.read_text().splitlines()) for f in files)


# ---- ready-made -------------------------------------------------------------------------
st.subheader("Ready-made tools (open source, free)")
st.markdown("None of these knows anything about energy, plants or carbon. Each provides a general capability; "
            "the project decides what to compute with it.")
tools = pd.DataFrame([
    ("Python", platform.python_version(), "Programming language", "Everything is written in it.", "PSF"),
    ("pandas", ver("pandas"), "Table handling", "Reading files, turning 15-minute readings into hours, building lagged inputs, averaging results.", "BSD"),
    ("NumPy", ver("numpy"), "Numerical arithmetic", "Percentiles for the limits, per-hour arithmetic in the checks and accounting.", "BSD"),
    ("scikit-learn", ver("scikit-learn"), "Machine-learning toolkit", "Linear regression, input scaling, error measures.", "BSD"),
    ("XGBoost", ver("xgboost"), "Machine-learning algorithm", "The main forecasting model (gradient-boosted trees).", "Apache 2.0"),
    ("CVXPY", ver("cvxpy"), "Optimization modelling language", "Writing the scheduling problem and reading the shadow prices.", "Apache 2.0"),
    ("Clarabel", ver("clarabel"), "Mathematical solver", "Solving each day's schedule (CVXPY's default here).", "Apache 2.0"),
    ("Streamlit", ver("streamlit"), "Web-page framework", "This website: navigation, controls, tables.", "Apache 2.0"),
    ("Plotly", ver("plotly"), "Interactive charts", "Every chart on this website.", "MIT"),
    ("Matplotlib", ver("matplotlib"), "Static charts", "The image files used in the written reports.", "PSF-based"),
    ("joblib", ver("joblib"), "Saving objects", "Saving the trained models.", "BSD"),
    ("pytest", ver("pytest"), "Test runner", "Running the automated checks.", "MIT"),
    ("Python standard library", "-", "Built in", "hashlib (fingerprints), uuid (run ids), datetime (UTC clock), urllib (downloads).", "PSF"),
], columns=["Tool", "Version", "Kind of tool", "Used for", "Licence"])
st.dataframe(tools, hide_index=True, width="stretch")
st.caption("'used offline' means the tool runs when the pipeline, tests or reports are run on a computer; this website "
           "only needs the tools that display results and solve schedules.")

st.subheader("Data used (public)")
st.dataframe(pd.DataFrame([
    ("UCI dataset 851, Steel Industry Energy Consumption", "Steel-plant load, South Korea, 2018", "CC BY 4.0"),
    ("Energy-Charts API (Fraunhofer ISE), from Bundesnetzagentur SMARD", "German day-ahead price and generation mix, 2018", "CC BY 4.0"),
    ("IPCC AR5 WGIII, Annex III", "Life-cycle emission factor per fuel", "published values"),
    ("Ten South Korean factories, 2019 (Kim et al., Scientific Data 2022; figshare 10.6084/m9.figshare.14822256)",
     "Sample datasets on the 'Try it' page: cement, forging, metal, paper, steel", "CC BY 4.0"),
    ("UCI Individual Household Electric Power Consumption", "Earlier household-based version of the study", "CC BY 4.0"),
], columns=["Source", "Used for", "Licence"]), hide_index=True, width="stretch")

# ---- built from scratch ----------------------------------------------------------------------
st.subheader("Built from scratch for this project")
own = pd.DataFrame([
    ("Settings", "src/utils/config.py", "Every path and parameter in one place: split, weights, shift share, energy band, emission factors."),
    ("Source descriptions", "src/utils/sources.py", "Plain-language description of each data source, used by the website and report."),
    ("Real-data loaders", "src/agents/real_data.py", "Steel readings to hourly kWh; German prices and generation downloaded, cached, aligned, converted to carbon intensity."),
    ("Other plants' data", "src/agents/custom_data.py", "Runs every agent in memory on an uploaded or sample dataset: cleaning, forecast, plan, real-day replay, checks."),
    ("Sample builder", "scripts/build_samples.py", "Turns the ten factories' one-minute readings into hourly sample files."),
    ("Data Agent", "src/agents/data_agent.py", "Builds the clean hourly table, the continuous/batch split, the operating limits, quality report and data dictionary."),
    ("Feature Agent", "src/agents/feature_agent.py", "Calendar, operating-mode and history inputs, all at least 24 hours old; two competing recipes."),
    ("Forecasting Agent", "src/agents/forecasting_agent.py", "Time-ordered split, walk-forward validation, recipe choice, baselines, model card, charts."),
    ("Optimization Agent", "src/agents/optimization_agent.py", "The scheduling model, binding-constraint attribution, rule-of-thumb comparator."),
    ("Multi-day study", "src/agents/experiments.py", "Seven kinds of plan on every test day, for two baselines; summaries."),
    ("Extra studies", "src/agents/conference_experiments.py", "Flexibility sensitivity (5% to 30%) and solver speed comparison."),
    ("Constraint Safety Agent", "src/agents/constraint_agent.py", "Independent recalculation of the seven limits; margins and verdict."),
    ("Carbon Accounting Agent", "src/agents/carbon_agent.py", "Cost and CO2 arithmetic and the 'moved load' versus 'used less energy' split."),
    ("Audit Agent", "src/agents/audit_agent.py", "Run ids, input fingerprints, model versions; one row per recommendation."),
    ("Orchestrator", "src/agents/orchestrator.py", "Optimize, check, retry, account, save, log."),
    ("Report Agent", "src/agents/report_agent.py", "Charts and a results summary written from the output files."),
    ("Pipeline runner", "run_pipeline.py", "Runs every step in order; picks the median day as the demonstration."),
    ("Website", "dashboard/", "These pages, their design and the live 'Run optimization' control."),
    ("Automated tests", "tests/test_pipeline.py", "30 checks (tests/test_pipeline.py and tests/test_product.py) that guard the project's claims."),
], columns=["Component", "File", "What was written"])
own.insert(2, "Lines", [f"{n:,}" if (n := lines(f)) else "not online" for f in own["File"]])
st.dataframe(own, hide_index=True, width="stretch", height=460)
D.readout([
    ("Agents and pipeline", f"{lines('src') + lines('run_pipeline.py'):,} lines", "Python, src/ and run_pipeline.py"),
    ("Website", f"{lines('dashboard'):,} lines", "Python, dashboard/"),
    ("Tests", "30 checks", "tests/test_pipeline.py"),
])

st.subheader("The main original ideas")
st.markdown("""
1. **Binding-constraint attribution.** Every plan comes with an explanation of which limits stopped it from saving more, and by how much.
2. **Honest savings accounting.** Savings from moving load in time are reported apart from savings from simply using less energy.
3. **Day-ahead forecasting with no look-ahead.** Inputs are at least 24 hours old; model choices never touch the test data.
4. **A separate safety check and an audit record for every recommendation.**
5. **Predict, then measure.** Plans made on the forecast are replayed on the real day to measure what they really save.
""")

st.subheader("What is not used")
st.markdown("No language model or chatbot, no paid software, no cloud database: results are ordinary files (CSV, JSON, PNG). "
            "No connection to plant equipment: the system recommends and a person decides.")

# ---- code browser -------------------------------------------------------------------------
st.subheader("Read the code")
files = sorted(str(p.relative_to(C.ROOT)) for d in ("src", "dashboard", "tests") if (C.ROOT / d).exists()
               for p in (C.ROOT / d).rglob("*.py") if "__pycache__" not in p.parts and p.stat().st_size > 0)
files = (["run_pipeline.py"] if (C.ROOT / "run_pipeline.py").exists() else []) + files
default = files.index("src/agents/optimization_agent.py") if "src/agents/optimization_agent.py" in files else 0
pick = st.selectbox("File", files, index=default)
text = (C.ROOT / pick).read_text()
st.caption(f"{pick}: {len(text.splitlines())} lines")
st.code(text, language="python", line_numbers=True)

# ---- run it ------------------------------------------------------------------------------
st.subheader("How to run it on a computer")
st.code("""python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest

pytest -q                                    # the 30 automated checks
python run_pipeline.py                       # every step, about 75 seconds
python -m src.agents.conference_experiments  # optional extra studies
streamlit run dashboard/app.py               # this website at http://localhost:8501""", language="bash")
st.markdown("""
**Project layout**
* `src/agents/`: the nine agents, the real-data loaders, the orchestrator and the studies
* `src/utils/`: settings and data-source descriptions
* `dashboard/`: this website (`app.py`, shared styling in `common.py`, one file per page in `views/`)
* `data/raw/`: original downloaded files; `data/processed/`: the clean table and forecasting inputs
* `models/`: trained models and the model card; `outputs/`: every result file, chart and the audit log
* `tests/`: the automated checks; `report/`: written reports; `deploy/`, `render.yaml`: hosting files
""")
D.source(C.MODEL_CARD_FILE)

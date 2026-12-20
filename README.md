# AI-Based Energy Optimization System (ENGR 295A)

An AI-powered industrial energy decision-support product that forecasts a facility's hourly energy load a day ahead (test case: a real steel plant, plus ten more real factories), then recommends an optimal 24-hour schedule that cuts electricity costs and Scope 2 carbon emissions while strictly respecting seven physical, contractual, and policy limits.

Delivered by **Vertex Digital Solutions** for **Avinash** as an academic master's project (ENGR 295A).

---

## The product: Energy Scheduling Assistant

`streamlit run dashboard/app.py` opens eight product pages for the full input-to-recommendation workflow:

| Page | What it does |
|---|---|
| Overview | Facility status, recent runs, KPIs, quick start |
| New analysis | Upload a CSV or pick a sample, automatic data validation (PASS/WARN/FAIL), facility configuration: flexible share, operating limits, batch reactor, equipment availability, objective |
| Agent execution | Live status of all nine agents with start/finish times, inputs, outputs, errors, dependency graph, re-run and fault-injection test |
| AI forecasting | 24-hour forecast with 80% interval, benchmark against persistence, linear regression and random forest (MAE, RMSE, MAPE, WAPE, R², peak demand error), TreeSHAP explanations |
| Optimization studio | Live re-solve (cost / carbon / balanced, flexibility, energy band), what-if scenarios, sensitivity analysis, the mathematics |
| Safety and validation | Independent constraint checks, failure demonstration (blocked recommendation), six engineering experiments, proposal targets |
| Recommendations | Approve / reject / request revision with notes; persistent audit history (SQLite) |
| Reports and documentation | PDF, CSV and JSON for every run, tagged with its run id; the research documentation |

Every run is stored in SQLite (`data/app/energy_assistant.db`, or the path in `ENERGY_APP_DB`). Code: `src/product/`.

## Key Features

- **Leakage-Free Forecasting**: Day-ahead forecasting using XGBoost and Linear Regression, strictly enforcing that all features are at least 24 hours old.
- **Multi-Objective Linear Programming**: Optimizes an hour-by-hour schedule minimizing a normalized weighted objective of electricity cost ($\alpha$) and carbon emissions ($\beta$).
- **Binding-Constraint Attribution (Original Research Contribution)**: Automatically calculates dual shadow prices and counterfactual relaxations to explain which limits restrict further savings.
- **Independent Constraint Safety**: A dedicated safety verification agent independently checks every generated plan against 7 operating limits before approval.
- **Honest Energy Accounting**: Separates savings derived from temporal load-shifting from savings derived from total energy reduction.
- **Immutable Audit Trail**: Append-only log recording real-clock UTC run IDs, cryptographic input hashes, and model versions for complete regulatory compliance.
- **Predict, Then Measure**: Plans made on the day-ahead forecast are replayed on the real day, with a minimal on-the-day correction, to measure the saving actually achieved and check every limit.
- **Runs on Any Plant's Data**: Upload a CSV or pick one of ten real South Korean factories (cement, forging, metal, paper, steel); the full chain runs live.
- **Project documentation**: the research study's results over 71 unseen test days and pages explaining how it works, data, methods, tools and limitations, under the product pages.

---

## Pipeline Architecture

```
[ Raw / Scaled UCI Signal ]
            │
            ▼
   (1) Data Agent          ──► Builds clean dataset (34,589 hours)
            │
            ▼
   (2) Feature Agent       ──► Builds lag/rolling features (>= 24 h; zero leakage)
            │
            ▼
   (3) Forecasting Agent   ──► Walk-forward cross-validation; trains XGBoost & LR
            │
            ▼
   (4) Optimization Agent  ──► Solves 24-h LP; computes duals & counterfactual relaxations
            │
            ▼
   (5) Constraint Safety   ──► Independent re-verification of all 7 operating limits
            │                      └─── [FAIL: Retry with reduced shift fraction (<= 3)]
            ▼
   (6) Carbon Accounting   ──► Decomposes shifting savings vs. energy reduction savings
            │
            ▼
   (7) Audit Log Agent     ──► Immutable append-only log with cryptographic input hash
            │
            ▼
   (8) Dashboard Agent     ──► Interactive 8-page Streamlit review interface
            │
            ▼
   (9) Report Agent        ──► Automated generation of results, figures, and summaries
```

---

## Quickstart

### 1. Prerequisites
- Python 3.10+ (macOS, Linux, or Windows)
- On macOS Apple Silicon (ARM64), ensure OpenMP is installed:
  ```bash
  brew install libomp
  ```

### 2. Setup Environment
```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt pytest
```

### 3. Run Pipeline & Tests
```bash
# Run automated test suite (30 checks)
pytest -q

# Run the full 9-agent pipeline end-to-end
python run_pipeline.py
```

### 4. Launch the Interactive Dashboard
```bash
streamlit run dashboard/app.py
```
Open **http://localhost:8501** in your browser.

---

## Project Structure

```
├── dashboard/                 # Streamlit multi-page web application
│   ├── app.py                 # Main entrypoint and navigation
│   ├── common.py              # Shared charts, styling, and formatting
│   └── views/                 # 13 dashboard pages (8 results, 5 explanation)
├── data/
│   ├── raw/                   # Raw data files (household_power_consumption.txt)
│   ├── processed/             # Cleaned feature and model datasets
│   └── simulated/             # Simulated process and market signals
├── models/                    # Trained model weights and model_card.json
├── outputs/
│   ├── audit_logs/            # Immutable audit_log.csv
│   ├── figures/               # EDA, error, residual, and importance plots
│   ├── metrics/               # Evaluation metrics, walk-forward, ablation
│   └── optimization/          # Optimized schedules, attribution, multi-day results
├── report/
│   ├── academic_report.md     # Full academic paper for ENGR 295A
│   ├── demo_script.md         # 5-minute presentation script for defense
│   └── results_summary.md     # Auto-generated findings summary
├── src/
│   ├── agents/                # 9 pipeline stage modules
│   └── utils/                 # Global configuration and constants (config.py)
├── tests/                     # Automated test suite (test_pipeline.py)
├── requirements.txt           # Project dependencies
└── run_pipeline.py            # End-to-end orchestrator script
```

---

## Operating Constraints

The optimizer and independent safety agent enforce seven operational limits:

| Constraint | Type | Definition |
| :--- | :--- | :--- |
| **Minimum Operating Load** | Physical | Hourly load $\ge$ minimum continuous plant threshold |
| **Maximum Operating Load** | Physical | Hourly load $\le 1.15 \times P_{98}$ electrical feeder limit |
| **Peak Cap** | Contractual | Hourly load $\le P_{98}$ utility demand threshold |
| **Ramp Rate Limit** | Physical | Hourly load delta $\le 1.05 \times$ max historical ramp rate |
| **Shiftable Load Share** | Operational | Load shift $\le 20\%$ of baseline load in any hour |
| **Daily Energy Budget** | Policy | Total daily energy $\le +2\%$ of baseline |
| **Production Preservation** | Policy | Total daily energy $\ge -2\%$ of baseline |

---

## Results Summary (Over 285 Test Days)

- **Solver Speed**: 5 ms median runtime (Target $< 100$ ms: **Met**).
- **Constraint Violations**: 100% clean across all 285 test days (Target: **Met**).
- **Carbon Abatement**: 134 kg $CO_2$/day under pure energy-neutral shifting (Target $\ge 85$ kg/day: **Met**).
- **Cost Reduction**: 7.5% maximum (5.1% under energy-neutral shifting).
- **Rule Comparator**: Mathematical optimization beats rule-based peak-shaving (3.5% cost reduction, 7.4% limit violation rate).

"""Single source of truth for paths and project-wide parameters.

Every agent and every dashboard page imports from here; nothing else in the
project hardcodes a file path.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# ---- folders ---------------------------------------------------------------
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SIM = ROOT / "data" / "simulated"
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
METRICS_DIR = OUT_DIR / "metrics"
PRED_DIR = OUT_DIR / "predictions"
OPT_DIR = OUT_DIR / "optimization"
RUNS_DIR = OPT_DIR / "runs"
AUDIT_DIR = OUT_DIR / "audit_logs"
REPORT_DIR = ROOT / "report"

# ---- files -----------------------------------------------------------------
RAW_UCI_FILE = DATA_RAW / "household_power_consumption.txt"
SIMULATED_SIGNALS_FILE = DATA_SIM / "simulated_signals.csv"
FINAL_DATASET = DATA_PROCESSED / "final_energy_process_dataset.csv"
MODEL_FEATURES_FILE = DATA_PROCESSED / "model_features.csv"
FEATURE_COLUMNS_JSON = DATA_PROCESSED / "feature_columns.json"

DATA_QUALITY_FILE = METRICS_DIR / "data_quality_summary.csv"
DATA_DICTIONARY_FILE = METRICS_DIR / "data_dictionary.csv"
MODEL_METRICS_FILE = METRICS_DIR / "model_metrics.csv"
WALK_FORWARD_FILE = METRICS_DIR / "walk_forward_metrics.csv"
ABLATION_FILE = METRICS_DIR / "feature_set_ablation.csv"
FEATURE_IMPORTANCE_FILE = METRICS_DIR / "xgboost_feature_importance.csv"
MODEL_SELECTION_FILE = METRICS_DIR / "model_selection.csv"
FORECAST_ERROR_BREAKDOWN_FILE = METRICS_DIR / "forecast_error_breakdown.csv"
FORECAST_LEVELS_FILE = METRICS_DIR / "forecast_accuracy_levels.csv"
MODEL_CARD_FILE = MODELS_DIR / "model_card.json"
TEST_PREDICTIONS_FILE = PRED_DIR / "test_predictions.csv"

OPTIMIZED_SCHEDULE_FILE = OPT_DIR / "optimized_schedule.csv"
OPT_SUMMARY_FILE = OPT_DIR / "optimization_summary.json"
REALISED_DAYS_FILE = OPT_DIR / "realised_savings_by_day.csv"
REALISED_SUMMARY_FILE = OPT_DIR / "realised_savings_summary.csv"
BINDING_DAY_FILE = OPT_DIR / "binding_constraint_attribution.csv"
BINDING_ALL_DAYS_FILE = OPT_DIR / "binding_attribution_all_days.csv"
BINDING_BY_DAY_FILE = OPT_DIR / "binding_attribution_by_day.csv"
MULTI_DAY_FILE = OPT_DIR / "multi_day_results.csv"
SCENARIO_SUMMARY_FILE = OPT_DIR / "scenario_summary.csv"
CARBON_SUMMARY_FILE = OPT_DIR / "carbon_accounting_summary.csv"
CONSTRAINT_REPORT_FILE = OPT_DIR / "constraint_report.csv"
AUDIT_LOG_FILE = AUDIT_DIR / "audit_log.csv"
RUN_SUMMARY_FILE = OUT_DIR / "agentic_run_summary.json"
RESULTS_SUMMARY_MD = REPORT_DIR / "results_summary.md"

# ---- data source -------------------------------------------------------------
# "steel_germany_2018": real steel-plant load (UCI dataset 851, South Korea, 2018) priced and
#     carbon-weighted with real German 2018 hourly day-ahead prices and generation mix
#     (Energy-Charts / Fraunhofer ISE, from Bundesnetzagentur SMARD, CC BY 4.0)
# "uci_household": UCI household load rescaled to plant size, simulated price and carbon
# (if the chosen raw file is missing, a generated base load is used instead)
DATA_SOURCE = "steel_germany_2018"

STEEL_FILE = DATA_RAW / "steel" / "Steel_industry_data.csv"
GERMANY_DIR = DATA_RAW / "germany_2018"          # cached Energy-Charts downloads
ENERGY_CHARTS_API = "https://api.energy-charts.info"
REAL_YEAR = 2018
EUR_TO_USD = 1.181              # ECB average reference rate for 2018
EUR_TO_USD_BY_YEAR = {2018: 1.181, 2019: 1.1195}   # ECB annual average reference rates
MARKET_SIGNAL_YEARS = (2018, 2019)               # years kept for pricing uploaded data
MARKET_SIGNALS_FILE = DATA_PROCESSED / "market_signals_germany.csv"
SAMPLES_DIR = ROOT / "data" / "samples"

# Life-cycle emission factors, g CO2-eq per kWh generated: IPCC AR5 WGIII Annex III medians
# (coal 820, gas combined cycle 490, biomass 230, geothermal 38, hydro 24, nuclear 12,
# wind 11/12, solar 48). Assumptions where AR5 gives no figure: lignite and coal-derived gas
# take the coal value, oil 650, waste and 'others' 700. Pumped-storage output is excluded
# (it is stored energy, already counted when it was generated).
EMISSION_FACTORS = {
    "Fossil brown coal / lignite": 820, "Fossil hard coal": 820, "Fossil coal-derived gas": 820,
    "Fossil gas": 490, "Fossil oil": 650, "Waste": 700, "Others": 700, "Biomass": 230,
    "Geothermal": 38, "Hydro Run-of-River": 24, "Hydro water reservoir": 24, "Nuclear": 12,
    "Wind onshore": 11, "Wind offshore": 12, "Solar": 48,
}

# ---- global parameters -----------------------------------------------------
RANDOM_SEED = 42
TARGET_COL = "energy_load_kwh"
PLANT_MEAN_KWH = 900.0          # scale of the simulated facility (kWh per hour); UCI path only

# data window used when the raw UCI file is NOT available
GENERATED_START = "2025-01-01 00:00:00"
GENERATED_HOURS = 24 * 365

# production calendar: a plant knows a day ahead whether tomorrow is a working day. The steel
# plant's own calendar is not published, so it is reconstructed: a day other than Sunday whose
# total energy is below SHUTDOWN_THRESHOLD x the median weekday energy counts as a planned shutdown.
SHUTDOWN_THRESHOLD = 0.40

# forecasting
TRAIN_FRACTION = 0.80           # chronological split, no shuffling
WALK_FORWARD_FOLDS = 5
WALK_FORWARD_START_FRACTION = 0.50   # folds live inside the training region only
# XGBoost candidates; the feature set, the candidate and whether to learn log(load) are all
# chosen by mean walk-forward RMSE inside the training region (the test set is never used)
XGB_BASE = dict(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=3, reg_lambda=1.0, random_state=RANDOM_SEED, n_jobs=2, tree_method="hist")
XGB_CANDIDATES = {
    "standard": XGB_BASE,
    "deeper": {**XGB_BASE, "max_depth": 7, "n_estimators": 600, "learning_rate": 0.03},
    "shallow": {**XGB_BASE, "max_depth": 3, "n_estimators": 800},
}
FORECAST_HORIZON_H = 24         # day-ahead: every lag feature is >= 24 h old

# optimization defaults
ALPHA_COST = 0.5
BETA_CARBON = 0.5
SHIFT_FRACTION = 0.20           # max share of an hour's load that may move
ENERGY_TOLERANCE = 0.02         # daily energy must stay within +/-2 % of baseline
RELAX_STEP = 0.10               # counterfactual relaxation used for attribution
BINDING_THRESHOLD = 0.01        # "binding" = within 1 % of the limit
SCENARIOS = {                   # name -> (alpha, beta)
    "cost_only": (1.0, 0.0),
    "cost_heavy": (0.75, 0.25),
    "balanced": (0.5, 0.5),
    "carbon_heavy": (0.25, 0.75),
    "carbon_only": (0.0, 1.0),
}

CONSTRAINT_FAMILIES = [
    "min_operating_load",
    "max_operating_load",
    "peak_cap",
    "daily_energy_budget",
    "ramp_limit",
    "shiftable_load",
    "production_preservation",
]


def ensure_dirs() -> None:
    for d in (DATA_RAW, DATA_PROCESSED, DATA_SIM, MODELS_DIR, FIG_DIR, METRICS_DIR,
              PRED_DIR, OPT_DIR, RUNS_DIR, AUDIT_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)

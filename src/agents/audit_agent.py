"""Audit Logging Agent - append-only record of every optimization run.

Each run gets a unique ID built from the real UTC clock, an input hash (so the
exact inputs can be matched later), the random seed, and the model version.
Rows are only ever appended; nothing is overwritten.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.utils import config as C

COLUMNS = [
    "run_id", "timestamp_utc", "trigger", "date_optimized", "baseline_type",
    "alpha_cost", "beta_carbon", "shift_fraction", "energy_tolerance", "solver_status",
    "objective_value", "baseline_cost_usd", "optimized_cost_usd", "cost_savings_usd",
    "cost_savings_pct", "baseline_co2_kg", "optimized_co2_kg", "co2_avoided_kg",
    "co2_reduction_pct", "energy_change_pct", "cost_savings_from_shifting_usd",
    "co2_avoided_from_shifting_kg", "constraint_status", "n_constraints_checked",
    "n_violations", "binding_constraints", "safety_attempts", "input_hash",
    "random_seed", "model_version", "data_source", "schedule_file",
]


def new_run_id() -> str:
    return "RUN-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


def input_hash(sched: pd.DataFrame, params: dict) -> str:
    h = hashlib.sha256()
    for col in ("baseline_kwh", "price_usd_kwh", "carbon_gco2_kwh"):
        h.update(np.asarray(sched[col].values, dtype="float64").tobytes())
    h.update(json.dumps(params, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def model_version() -> str:
    mf = C.MODELS_DIR / "xgboost_model.pkl"
    if not mf.exists():
        return "none"
    card = json.load(open(C.MODEL_CARD_FILE)) if C.MODEL_CARD_FILE.exists() else {}
    digest = hashlib.sha256(mf.read_bytes()).hexdigest()[:8]
    return f"xgboost-{card.get('versions', {}).get('xgboost', '?')}-{card.get('primary_feature_set', '?')}-{digest}"


def data_source() -> str:
    try:
        return str(pd.read_csv(C.FINAL_DATASET, usecols=["data_source"], nrows=1)["data_source"].iloc[0])
    except Exception:
        return "unknown"


def log_run(row: dict) -> None:
    C.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if C.AUDIT_LOG_FILE.exists():
        old = pd.read_csv(C.AUDIT_LOG_FILE)
        cols = list(old.columns) + [c for c in new.columns if c not in old.columns]
        out = pd.concat([old, new], ignore_index=True).reindex(columns=cols)
    else:
        out = new.reindex(columns=COLUMNS)
    out.to_csv(C.AUDIT_LOG_FILE, index=False)


def read_log() -> pd.DataFrame:
    if not C.AUDIT_LOG_FILE.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(C.AUDIT_LOG_FILE)

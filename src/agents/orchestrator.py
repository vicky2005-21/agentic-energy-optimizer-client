"""Orchestrator - one recommendation run, end to end.

optimize -> verify -> (if a hard constraint fails: reduce shiftable share, retry)
-> carbon accounting -> persist run files -> audit log.

Used by the pipeline and by the dashboard's "Run optimization" button, so every
recommendation - from either place - ends up in the audit log.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.agents import audit_agent as AU
from src.agents import carbon_agent as CA
from src.agents import constraint_agent as CK
from src.agents import optimization_agent as O
from src.utils import config as C

MAX_ATTEMPTS = 3


def recommend(day: pd.DataFrame, *, baseline_type: str = "actual",
              alpha: float = C.ALPHA_COST, beta: float = C.BETA_CARBON,
              shift_frac: float = C.SHIFT_FRACTION, tol: float = C.ENERGY_TOLERANCE,
              trigger: str = "pipeline", write_latest: bool = False, log: bool = True) -> dict:
    C.ensure_dirs()
    attempts, sf = 0, shift_frac
    while True:
        attempts += 1
        res = O.optimize_day(day, alpha, beta, sf, tol, attribution=True)
        report = CK.check(res["schedule"], tol)
        verdict = CK.overall(report)
        if verdict["constraint_status"] == "PASS" or attempts >= MAX_ATTEMPTS:
            break
        sf *= 0.8          # safety agent rejects the plan -> less aggressive shifting, re-run

    sched = res["schedule"]
    acct = CA.account(sched)
    run_id = AU.new_run_id()
    date = str(pd.Timestamp(day["timestamp"].iloc[0]).date())

    hourly = CA.hourly_table(sched).merge(
        sched[["timestamp", "shift_kwh", "production_mode", "lim_min", "lim_max", "lim_peak"]],
        on="timestamp")
    sched_file = C.RUNS_DIR / f"{run_id}_schedule.csv"
    hourly.to_csv(sched_file, index=False)
    report.to_csv(C.RUNS_DIR / f"{run_id}_constraints.csv", index=False)
    if res["attribution"] is not None:
        res["attribution"].to_csv(C.RUNS_DIR / f"{run_id}_attribution.csv", index=False)

    params = {"alpha": alpha, "beta": beta, "shift_frac": sf, "tol": tol, "baseline": baseline_type,
              "seed": C.RANDOM_SEED}
    row = {
        "run_id": run_id, "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trigger": trigger, "date_optimized": date, "baseline_type": baseline_type,
        "alpha_cost": res["alpha"], "beta_carbon": res["beta"], "shift_fraction": sf,
        "energy_tolerance": tol, "solver_status": res["status"], "objective_value": res["objective"],
        **{k: acct[k] for k in ("baseline_cost_usd", "optimized_cost_usd", "cost_savings_usd",
                                "cost_savings_pct", "baseline_co2_kg", "optimized_co2_kg",
                                "co2_avoided_kg", "co2_reduction_pct", "energy_change_pct",
                                "cost_savings_from_shifting_usd", "co2_avoided_from_shifting_kg")},
        **verdict, "safety_attempts": attempts, "input_hash": AU.input_hash(sched, params),
        "random_seed": C.RANDOM_SEED, "model_version": AU.model_version(),
        "data_source": AU.data_source(), "schedule_file": sched_file.name,
    }
    if log:
        AU.log_run(row)

    if write_latest:
        out = sched.copy()
        out.to_csv(C.OPTIMIZED_SCHEDULE_FILE, index=False)
        report.to_csv(C.CONSTRAINT_REPORT_FILE, index=False)
        CA.write_latest(acct, run_id)
        if res["attribution"] is not None:
            res["attribution"].to_csv(C.BINDING_DAY_FILE, index=False)
        _write_summary(run_id, date, baseline_type, res, sf, attempts)

    return {"run_id": run_id, "schedule": sched, "hourly": hourly, "accounting": acct,
            "constraints": report, "verdict": verdict, "attribution": res["attribution"],
            "status": res["status"], "objective": res["objective"], "duals": res["duals"],
            "alpha": res["alpha"], "beta": res["beta"], "attempts": attempts, "log_row": row}


def _write_summary(run_id, date, baseline_type, res, sf, attempts):
    import json
    with open(C.OPT_SUMMARY_FILE, "w") as fh:
        json.dump({"run_id": run_id, "date": date, "baseline_type": baseline_type,
                   "alpha_cost": res["alpha"], "beta_carbon": res["beta"],
                   "solver_status": res["status"], "objective": res["objective"],
                   "shift_fraction_used": sf, "safety_attempts": attempts,
                   "dual_values": res["duals"]}, fh, indent=2)

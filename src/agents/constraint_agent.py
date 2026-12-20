"""Constraint Safety Agent - independent verification of a schedule.

The optimizer proposes; this agent re-checks every hard limit from the schedule
itself (it does not trust solver status). A constraint is flagged `binding` when
its margin is within BINDING_THRESHOLD (1 %) of the limit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import config as C

ABS_TOL_KWH = 1e-3   # numerical slack for interior-point solver output

DESCRIPTIONS = {
    "min_operating_load": "Load never drops below the minimum operating load",
    "max_operating_load": "Load never exceeds equipment maximum",
    "peak_cap": "Load never exceeds the peak demand cap",
    "daily_energy_budget": "Total daily energy stays within the upper energy band",
    "ramp_limit": "Hour-to-hour change never exceeds the ramp limit",
    "shiftable_load": "Hourly change from baseline stays within the shiftable share",
    "production_preservation": "Total daily energy stays above the production floor",
}


def check(sched: pd.DataFrame, tol: float = C.ENERGY_TOLERANCE) -> pd.DataFrame:
    x, b = sched["optimized_kwh"].values, sched["baseline_kwh"].values
    S, X = b.sum(), x.sum()
    thr = C.BINDING_THRESHOLD
    rows = []

    def hourly(name, margin, limit, observed):
        w = int(np.argmin(margin))
        binding = margin <= thr * np.abs(limit)
        rows.append({"constraint": name, "limit": float(limit[w]), "observed": float(observed[w]),
                     "margin": float(margin[w]), "binding": bool(binding.any()),
                     "hours_binding": int(binding.sum()),
                     "status": "PASS" if margin[w] >= -ABS_TOL_KWH else "FAIL"})

    def scalar(name, margin, limit, observed):
        rows.append({"constraint": name, "limit": float(limit), "observed": float(observed),
                     "margin": float(margin), "binding": bool(margin <= thr * abs(limit)),
                     "hours_binding": int(margin <= thr * abs(limit)),
                     "status": "PASS" if margin >= -ABS_TOL_KWH else "FAIL"})

    hourly("min_operating_load", x - sched["lim_min"].values, sched["lim_min"].values, x)
    hourly("max_operating_load", sched["lim_max"].values - x, sched["lim_max"].values, x)
    hourly("peak_cap", sched["lim_peak"].values - x, sched["lim_peak"].values, x)
    scalar("daily_energy_budget", (1 + tol) * S - X, (1 + tol) * S, X)
    R = float(sched["ramp_limit_kwh"].iloc[0])
    d = np.abs(np.diff(x))
    hourly("ramp_limit", R - d, np.full_like(d, R), d)
    sl = sched["shift_limit_kwh"].values
    hourly("shiftable_load", sl - np.abs(x - b), sl, np.abs(x - b))
    scalar("production_preservation", X - (1 - tol) * S, (1 - tol) * S, X)

    rep = pd.DataFrame(rows)
    rep["description"] = rep["constraint"].map(DESCRIPTIONS)
    return rep[["constraint", "description", "limit", "observed", "margin", "status", "binding", "hours_binding"]]


def overall(report: pd.DataFrame) -> dict:
    fails = int((report["status"] == "FAIL").sum())
    return {"constraint_status": "PASS" if fails == 0 else "FAIL",
            "n_constraints_checked": len(report), "n_violations": fails,
            "binding_constraints": ";".join(report.loc[report["binding"], "constraint"])}

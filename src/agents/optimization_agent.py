"""Optimization Agent - 24-hour cost- and carbon-aware load scheduling (CVXPY LP).

    minimize   a * cost(x)/|cost(b)|  +  c * carbon(x)/carbon(b)      (a + c = 1)
    s.t.       min load <= x_t <= max load,   x_t <= peak cap
               |x_t - x_(t-1)| <= ramp limit
               |x_t - b_t| <= shift_fraction * b_t
               (1 - tol) * sum(b) <= sum(x) <= (1 + tol) * sum(b)

b is the baseline schedule (actual load, or the day-ahead forecast).

Original contribution - binding-constraint attribution. For each of the seven
constraint families the agent reports
    * the optimizer's dual value (shadow price), and
    * a counterfactual: re-solve with that family relaxed by RELAX_STEP and report
      the extra cost / CO2 saving.
"""
from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from src.utils import config as C

FAMILIES = C.CONSTRAINT_FAMILIES


# --------------------------------------------------------------------------- #
# inputs                                                                       #
# --------------------------------------------------------------------------- #
def load_test_frame() -> pd.DataFrame:
    """Dataset rows for the test period, joined with out-of-sample forecasts."""
    ds = pd.read_csv(C.FINAL_DATASET, parse_dates=["timestamp"])
    pr = pd.read_csv(C.TEST_PREDICTIONS_FILE, parse_dates=["timestamp"])[["timestamp", "pred_xgboost"]]
    return ds.merge(pr, on="timestamp", how="inner").sort_values("timestamp").reset_index(drop=True)


def available_days(frame: pd.DataFrame) -> list:
    g = frame.groupby(frame["timestamp"].dt.date).size()
    return [d for d, n in g.items() if n == 24]


def day_inputs(frame: pd.DataFrame, date, baseline: str = "actual") -> pd.DataFrame:
    d = frame[frame["timestamp"].dt.date == pd.Timestamp(date).date()].copy()
    if len(d) != 24:
        raise ValueError(f"{date}: need 24 hourly rows, found {len(d)}")
    d["baseline_kwh"] = d[C.TARGET_COL] if baseline == "actual" else d["pred_xgboost"]
    d["actual_kwh"] = d[C.TARGET_COL]
    d["price_usd_kwh"] = d["electricity_price_usd_kwh"]
    d["carbon_gco2_kwh"] = d["carbon_intensity_gco2_kwh"]
    return d.reset_index(drop=True)


def compute_limits(day: pd.DataFrame, shift_frac: float) -> dict:
    """Hourly limits. Limits are widened pointwise only if the baseline itself
    could not satisfy them (never happens with the default plant parameters)."""
    b = day["baseline_kwh"].values
    return {
        "lo": np.minimum(day["min_load_kwh"].values, (1 + shift_frac) * b),
        "hi": np.maximum(day["max_load_kwh"].values, (1 - shift_frac) * b),
        "pk": np.maximum(day["peak_cap_kwh"].values, (1 - shift_frac) * b),
        "ramp": float(day["ramp_limit_kwh"].iloc[0]),
        "shift": shift_frac * b,
    }


def norm_weights(alpha: float, beta: float) -> tuple[float, float]:
    s = alpha + beta
    return (0.5, 0.5) if s <= 0 else (alpha / s, beta / s)


# --------------------------------------------------------------------------- #
# solver                                                                       #
# --------------------------------------------------------------------------- #
def solve(day: pd.DataFrame, alpha: float, beta: float, shift_frac: float = C.SHIFT_FRACTION,
          tol: float = C.ENERGY_TOLERANCE, relax: str | None = None) -> dict:
    b = day["baseline_kwh"].values.astype(float)
    p = day["price_usd_kwh"].values.astype(float)
    c = day["carbon_gco2_kwh"].values.astype(float)
    n, S = len(b), b.sum()
    L = compute_limits(day, shift_frac)
    R = C.RELAX_STEP
    lo = L["lo"] * (1 - R) if relax == "min_operating_load" else L["lo"]
    hi = L["hi"] * (1 + R) if relax == "max_operating_load" else L["hi"]
    pk = L["pk"] * (1 + R) if relax == "peak_cap" else L["pk"]
    ramp = L["ramp"] * (1 + R) if relax == "ramp_limit" else L["ramp"]
    s = shift_frac * (1 + R) if relax == "shiftable_load" else shift_frac
    up = (1 + tol) * S + (0.01 * S if relax == "daily_energy_budget" else 0.0)
    dn = (1 - tol) * S - (0.01 * S if relax == "production_preservation" else 0.0)

    x = cp.Variable(n)
    cons = {
        "min_operating_load": [x >= lo],
        "max_operating_load": [x <= hi],
        "peak_cap": [x <= pk],
        "daily_energy_budget": [cp.sum(x) <= up],
        "ramp_limit": [x[1:] - x[:-1] <= ramp, x[:-1] - x[1:] <= ramp],
        "shiftable_load": [x <= (1 + s) * b, x >= (1 - s) * b],
        "production_preservation": [cp.sum(x) >= dn],
    }
    a, w = norm_weights(alpha, beta)
    # divide by the size of the baseline cost: real prices can make a day's cost zero or negative
    obj = a * (p @ x) / max(abs(p @ b), 1e-9) + w * (c @ x) / (c @ b)
    prob = cp.Problem(cp.Minimize(obj), [k for v in cons.values() for k in v])
    try:
        prob.solve()
    except cp.error.SolverError:
        prob.solve(solver=cp.SCS)

    ok = prob.status in ("optimal", "optimal_inaccurate") and x.value is not None
    duals = {}
    if ok:
        for fam, cl in cons.items():
            vals = [np.abs(np.asarray(k.dual_value)).sum() for k in cl if k.dual_value is not None]
            duals[fam] = float(sum(vals))
    return {"status": prob.status, "ok": ok, "x": np.asarray(x.value, float) if ok else None,
            "objective": float(prob.value) if ok else None, "duals": duals,
            "alpha": a, "beta": w, "cost": float(p @ x.value) if ok else None,
            "carbon_kg": float(c @ x.value / 1000) if ok else None}


def optimize_day(day: pd.DataFrame, alpha: float = C.ALPHA_COST, beta: float = C.BETA_CARBON,
                 shift_frac: float = C.SHIFT_FRACTION, tol: float = C.ENERGY_TOLERANCE,
                 attribution: bool = False) -> dict:
    """Solve one day. Falls back to the baseline schedule if the LP is infeasible."""
    res = solve(day, alpha, beta, shift_frac, tol)
    b = day["baseline_kwh"].values
    status = res["status"]
    x = res["x"] if res["ok"] else b.copy()
    if not res["ok"]:
        status = f"{status}_fallback_to_baseline"
    L = compute_limits(day, shift_frac)

    sched = _schedule_frame(day, b, x, L)
    out = {"schedule": sched, "status": status, "objective": res["objective"],
           "duals": res["duals"], "alpha": res["alpha"], "beta": res["beta"],
           "shift_frac": shift_frac, "tol": tol, "attribution": None}
    if attribution and res["ok"]:
        out["attribution"] = attribute(day, res, alpha, beta, shift_frac, tol)
    return out


def attribute(day, base_res, alpha, beta, shift_frac, tol) -> pd.DataFrame:
    """Dual values + counterfactual relaxation for every constraint family."""
    relax_text = {
        "min_operating_load": f"lower bound -{C.RELAX_STEP:.0%}",
        "max_operating_load": f"upper bound +{C.RELAX_STEP:.0%}",
        "peak_cap": f"peak cap +{C.RELAX_STEP:.0%}",
        "daily_energy_budget": "daily energy budget +1% of baseline energy",
        "ramp_limit": f"ramp limit +{C.RELAX_STEP:.0%}",
        "shiftable_load": f"shiftable share +{C.RELAX_STEP:.0%}",
        "production_preservation": "production floor -1% of baseline energy",
    }
    rows = []
    for fam in FAMILIES:
        r = solve(day, alpha, beta, shift_frac, tol, relax=fam)
        if r["ok"]:
            d_cost = base_res["cost"] - r["cost"]
            d_co2 = base_res["carbon_kg"] - r["carbon_kg"]
            d_obj = base_res["objective"] - r["objective"]
        else:
            d_cost = d_co2 = d_obj = np.nan
        dual = base_res["duals"].get(fam, 0.0)
        # If the constraint is not binding (zero dual) or if relaxing does not improve
        # the objective above solver numerical tolerance, report exactly zero.
        if dual <= 1e-6 or (d_obj == d_obj and d_obj < 1e-4):
            d_cost = d_co2 = d_obj = 0.0
        clean = lambda v, eps: 0.0 if (v == v and abs(v) < eps) else v   # drop solver noise
        rows.append({"constraint": fam, "limit_type": LIMIT_TYPE[fam],
                     "dual_value": clean(dual, 1e-7), "binding": dual > 1e-7,
                     "relaxation_applied": relax_text[fam],
                     "extra_cost_saving_usd": clean(d_cost, 1e-2),
                     "extra_co2_saving_kg": clean(d_co2, 1e-2),
                     "objective_improvement": clean(d_obj, 1e-6)})
    return pd.DataFrame(rows)


# physical / contractual limits vs. policy limits (relaxing a policy limit means
# producing a different amount of energy, which is not a legitimate "saving")
LIMIT_TYPE = {"min_operating_load": "physical", "max_operating_load": "physical",
              "peak_cap": "contractual", "ramp_limit": "physical",
              "shiftable_load": "operational flexibility",
              "daily_energy_budget": "policy (energy band)",
              "production_preservation": "policy (energy band)"}


# --------------------------------------------------------------------------- #
# comparator: simple rule-based peak shaving                                    #
# --------------------------------------------------------------------------- #
def heuristic_schedule(day: pd.DataFrame, shift_frac: float = C.SHIFT_FRACTION) -> pd.DataFrame:
    """Rule of thumb: move shift_frac of the 17-21 h load into 0-5 h, energy-neutral.
    Used only as a comparator for the optimizer (it knows nothing about ramp limits)."""
    b = day["baseline_kwh"].values
    h = pd.to_datetime(day["timestamp"]).dt.hour.values
    peak, night = np.where((h >= 17) & (h <= 21))[0], np.where(h <= 5)[0]
    L = compute_limits(day, shift_frac)
    x = b.copy()
    remove = shift_frac * b[peak]
    cap = np.minimum(np.minimum(L["hi"], L["pk"])[night], (1 + shift_frac) * b[night])
    headroom = np.clip(cap - b[night], 0, None)
    scale = min(1.0, headroom.sum() / remove.sum()) if remove.sum() > 0 else 0.0
    x[peak] = b[peak] - remove * scale
    x[night] = b[night] + headroom * (remove.sum() * scale / headroom.sum() if headroom.sum() > 0 else 0)
    return _schedule_frame(day, b, x, L)


# --------------------------------------------------------------------------- #
# predict, then measure: a plan made on the forecast, applied to the real day   #
# --------------------------------------------------------------------------- #
def realised_schedule(plan: pd.DataFrame, actual_day: pd.DataFrame, cap: bool = False,
                      shift_frac: float = C.SHIFT_FRACTION, tol: float = C.ENERGY_TOLERANCE) -> pd.DataFrame:
    """Apply a plan made on the day-ahead forecast to what actually happened.

    The plan is followed as kWh moved: in each hour the plant adds or removes the planned
    amount (planned - forecast) to whatever it really runs.

    cap=True adds the on-the-day correction: the planned moves are changed as little as
    possible (smallest total kWh of change) so that all seven limits hold on the real load,
    with the day's energy kept inside the +/- tol band. It is a small linear program, solved in
    milliseconds; it assumes the operator knows the day's real load when correcting.
    The result is measured against the real load and its limits (actual_day comes from
    day_inputs(..., "actual"))."""
    a = actual_day["baseline_kwh"].values.astype(float)
    planned = plan["optimized_kwh"].values - plan["baseline_kwh"].values
    L = compute_limits(actual_day, shift_frac)
    if not cap:
        return _schedule_frame(actual_day, a, np.clip(a + planned, 0, None), L)

    x = cp.Variable(len(a))
    S = a.sum()
    cons = [x >= L["lo"], x <= L["hi"], x <= L["pk"],
            x[1:] - x[:-1] <= L["ramp"], x[:-1] - x[1:] <= L["ramp"],
            x <= (1 + shift_frac) * a, x >= (1 - shift_frac) * a,
            cp.sum(x) <= (1 + tol) * S, cp.sum(x) >= (1 - tol) * S]
    prob = cp.Problem(cp.Minimize(cp.norm1(x - a - planned)), cons)
    try:
        prob.solve()
    except cp.error.SolverError:
        prob.solve(solver=cp.SCS)
    real = np.asarray(x.value, float) if prob.status in ("optimal", "optimal_inaccurate") and x.value is not None else a
    return _schedule_frame(actual_day, a, real, L)


def _schedule_frame(day: pd.DataFrame, b, x, L: dict) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": day["timestamp"].values, "baseline_kwh": b, "optimized_kwh": x, "shift_kwh": x - b,
        "price_usd_kwh": day["price_usd_kwh"].values, "carbon_gco2_kwh": day["carbon_gco2_kwh"].values,
        "production_mode": day["production_mode"].values,
        "lim_min": L["lo"], "lim_max": L["hi"], "lim_peak": L["pk"],
        "ramp_limit_kwh": L["ramp"], "shift_limit_kwh": L["shift"]})

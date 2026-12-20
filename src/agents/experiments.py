"""Multi-day evaluation of the optimizer over EVERY full day of the test period.

Produces
  multi_day_results.csv           one row per (day, baseline, scenario)
  scenario_summary.csv            mean / median / spread per scenario
  binding_attribution_by_day.csv  dual + relaxation counterfactual per day & constraint
  binding_attribution_all_days.csv  aggregated: how often each constraint limits the result

Scenarios: five cost/carbon weightings, a shift-only variant (energy-neutral,
tolerance 0) and a rule-based peak-shaving comparator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.agents import carbon_agent as CA
from src.agents import constraint_agent as CK
from src.agents import optimization_agent as O
from src.utils import config as C

KEEP = ["cost_savings_usd", "cost_savings_pct", "co2_avoided_kg", "co2_reduction_pct",
        "energy_change_pct", "cost_savings_from_shifting_usd", "co2_avoided_from_shifting_kg"]


def _row(date, baseline, scenario, alpha, beta, sched, status, tol):
    acct = CA.account(sched)
    verdict = CK.overall(CK.check(sched, tol))
    shift_pct = acct["cost_savings_from_shifting_usd"] / abs(acct["baseline_cost_usd"]) * 100
    co2_shift_pct = acct["co2_avoided_from_shifting_kg"] / acct["baseline_co2_kg"] * 100
    return {"date": date, "baseline_type": baseline, "scenario": scenario, "alpha": alpha, "beta": beta,
            "solver_status": status, **{k: acct[k] for k in KEEP},
            "shift_only_cost_savings_pct": shift_pct, "shift_only_co2_reduction_pct": co2_shift_pct,
            "baseline_cost_usd": acct["baseline_cost_usd"], "baseline_co2_kg": acct["baseline_co2_kg"],
            "constraint_status": verdict["constraint_status"], "n_violations": verdict["n_violations"]}


def run_all(verbose: bool = True) -> dict:
    C.ensure_dirs()
    frame = O.load_test_frame()
    days = O.available_days(frame)
    rows, attr_rows, real_rows = [], [], []

    for baseline in ("actual", "forecast"):
        for date in days:
            day = O.day_inputs(frame, date, baseline)
            for name, (a, b) in C.SCENARIOS.items():
                r = O.optimize_day(day, a, b)
                rows.append(_row(str(date), baseline, name, a, b, r["schedule"], r["status"], C.ENERGY_TOLERANCE))
            # energy-neutral shifting (tolerance 0): savings come ONLY from moving load in time
            r0 = O.optimize_day(day, C.ALPHA_COST, C.BETA_CARBON, tol=0.0)
            rows.append(_row(str(date), baseline, "balanced_energy_neutral", C.ALPHA_COST, C.BETA_CARBON,
                             r0["schedule"], r0["status"], 0.0))
            rows.append(_row(str(date), baseline, "rule_based_peak_shaving", np.nan, np.nan,
                             O.heuristic_schedule(day), "rule", 0.0))
            if baseline == "forecast":        # predict, then measure on the real day
                actual_day = O.day_inputs(frame, date, "actual")
                f_err = (day["baseline_kwh"].sum() - actual_day["baseline_kwh"].sum()) / actual_day["baseline_kwh"].sum() * 100
                for name, tol in (("balanced", C.ENERGY_TOLERANCE), ("balanced_energy_neutral", 0.0)):
                    plan = O.optimize_day(day, C.ALPHA_COST, C.BETA_CARBON, tol=tol)["schedule"]
                    for mode, cap in (("plan followed exactly", False), ("plan with on-the-day correction", True)):
                        real = O.realised_schedule(plan, actual_day, cap=cap, tol=tol)
                        acct = CA.account(real)
                        rep = CK.check(real, tol)
                        real_rows.append({
                            "date": str(date), "scenario": name, "execution": mode, "forecast_error_pct": f_err,
                            "realised_cost_savings_usd": acct["cost_savings_usd"],
                            "realised_cost_savings_pct": acct["cost_savings_pct"],
                            "realised_co2_avoided_kg": acct["co2_avoided_kg"],
                            "realised_co2_reduction_pct": acct["co2_reduction_pct"],
                            "realised_energy_change_pct": acct["energy_change_pct"],
                            "realised_constraint_status": CK.overall(rep)["constraint_status"],
                            "realised_failed_checks": ";".join(rep.loc[rep["status"] == "FAIL", "constraint"])})
            if baseline == "actual":
                r = O.optimize_day(day, C.ALPHA_COST, C.BETA_CARBON, attribution=True)
                if r["attribution"] is not None:
                    a_df = r["attribution"].copy()
                    a_df.insert(0, "date", str(date))
                    attr_rows.append(a_df)
        if verbose:
            print(f"  {baseline}: {len(days)} days done")

    res = pd.DataFrame(rows)
    res.to_csv(C.MULTI_DAY_FILE, index=False)

    # --- scenario summary --------------------------------------------------------
    g = res.groupby(["baseline_type", "scenario"])
    summ = g.agg(days=("date", "nunique"),
                 cost_savings_pct_mean=("cost_savings_pct", "mean"),
                 cost_savings_pct_median=("cost_savings_pct", "median"),
                 cost_savings_pct_std=("cost_savings_pct", "std"),
                 co2_reduction_pct_mean=("co2_reduction_pct", "mean"),
                 co2_reduction_pct_std=("co2_reduction_pct", "std"),
                 co2_avoided_kg_per_day=("co2_avoided_kg", "mean"),
                 cost_savings_usd_per_day=("cost_savings_usd", "mean"),
                 energy_change_pct_mean=("energy_change_pct", "mean"),
                 shift_only_cost_savings_pct_mean=("shift_only_cost_savings_pct", "mean"),
                 shift_only_co2_reduction_pct_mean=("shift_only_co2_reduction_pct", "mean"),
                 days_with_cost_saving=("cost_savings_usd", lambda s: float((s > 1e-6).mean() * 100)),
                 days_all_constraints_pass=("constraint_status", lambda s: float((s == "PASS").mean() * 100)),
                 ).reset_index()
    summ.to_csv(C.SCENARIO_SUMMARY_FILE, index=False)

    # --- attribution across days -----------------------------------------------------
    by_day = pd.concat(attr_rows, ignore_index=True)
    by_day.to_csv(C.BINDING_BY_DAY_FILE, index=False)
    agg = by_day.groupby(["constraint", "limit_type"]).agg(
        days_binding_pct=("binding", lambda s: float(s.mean() * 100)),
        mean_dual_value=("dual_value", "mean"),
        mean_extra_cost_saving_usd=("extra_cost_saving_usd", "mean"),
        mean_extra_co2_saving_kg=("extra_co2_saving_kg", "mean"),
        relaxation_applied=("relaxation_applied", "first")).reset_index()
    agg["constraint"] = pd.Categorical(agg["constraint"], C.CONSTRAINT_FAMILIES, ordered=True)
    agg = agg.sort_values("mean_extra_cost_saving_usd", ascending=False)
    agg.to_csv(C.BINDING_ALL_DAYS_FILE, index=False)
    realised = _realised_summary(res, pd.DataFrame(real_rows))
    return {"results": res, "summary": summ, "attribution": agg, "days": days, "realised": realised}


def _realised_summary(res: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """Compare, per day: what the forecast-based plan promised (against the forecast), what it
    really saved (applied to the actual day), and the best possible plan (made on the actual day)."""
    key = ["date", "scenario"]
    promised = res[res.baseline_type == "forecast"].set_index(key)
    perfect = res[res.baseline_type == "actual"].set_index(key)
    d = real.set_index(key)
    promised, perfect = promised.reindex(d.index), perfect.reindex(d.index)
    d["promised_cost_savings_usd"] = promised["cost_savings_usd"]
    d["promised_cost_savings_pct"] = promised["cost_savings_pct"]
    d["promised_co2_avoided_kg"] = promised["co2_avoided_kg"]
    d["perfect_cost_savings_usd"] = perfect["cost_savings_usd"]
    d["perfect_cost_savings_pct"] = perfect["cost_savings_pct"]
    d["perfect_co2_avoided_kg"] = perfect["co2_avoided_kg"]
    d = d.reset_index()
    d.to_csv(C.REALISED_DAYS_FILE, index=False)

    out = []
    for (name, mode), g in d.groupby(["scenario", "execution"]):
        out.append({"scenario": name, "execution": mode, "days": len(g),
                    "promised_cost_savings_pct": g["promised_cost_savings_pct"].mean(),
                    "realised_cost_savings_pct": g["realised_cost_savings_pct"].mean(),
                    "perfect_cost_savings_pct": g["perfect_cost_savings_pct"].mean(),
                    "promised_cost_savings_usd_per_day": g["promised_cost_savings_usd"].mean(),
                    "realised_cost_savings_usd_per_day": g["realised_cost_savings_usd"].mean(),
                    "perfect_cost_savings_usd_per_day": g["perfect_cost_savings_usd"].mean(),
                    "realised_co2_avoided_kg_per_day": g["realised_co2_avoided_kg"].mean(),
                    "perfect_co2_avoided_kg_per_day": g["perfect_co2_avoided_kg"].mean(),
                    "share_of_perfect_saving_captured_pct": g["realised_cost_savings_usd"].sum()
                    / g["perfect_cost_savings_usd"].sum() * 100,
                    "days_with_real_saving_pct": (g["realised_cost_savings_usd"] > 0).mean() * 100,
                    "days_all_limits_held_pct": (g["realised_constraint_status"] == "PASS").mean() * 100,
                    "mean_abs_daily_forecast_error_pct": g["forecast_error_pct"].abs().mean()})
    s = pd.DataFrame(out)
    s.to_csv(C.REALISED_SUMMARY_FILE, index=False)
    return s


if __name__ == "__main__":
    import time
    t = time.time()
    out = run_all()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    s = out["summary"]
    print(s[s.baseline_type == "actual"][["scenario", "cost_savings_pct_mean", "co2_reduction_pct_mean",
          "shift_only_cost_savings_pct_mean", "shift_only_co2_reduction_pct_mean", "energy_change_pct_mean",
          "days_all_constraints_pass"]].round(2).to_string(index=False))
    print(out["attribution"].round(3).to_string(index=False))
    print("seconds:", round(time.time() - t, 1))

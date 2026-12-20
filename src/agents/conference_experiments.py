"""Conference Phase Experimental Extensions.

1. Shiftable Share Sensitivity Study (f_shift in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]).
2. Multi-Solver Benchmark (Clarabel vs. HiGHS vs. OSQP).
3. Tariff Peak-to-Trough Spread Sensitivity.
"""
from __future__ import annotations

import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cvxpy as cp

from src.agents import carbon_agent as CA
from src.agents import constraint_agent as CK
from src.agents import optimization_agent as O
from src.utils import config as C

FIG_DIR = C.FIG_DIR
OPT_DIR = C.OPT_DIR


def solve_with_solver(day: pd.DataFrame, alpha: float, beta: float,
                      shift_frac: float = C.SHIFT_FRACTION,
                      tol: float = C.ENERGY_TOLERANCE,
                      solver_name: str = "CLARABEL") -> dict:
    """Solve the 24-h schedule with an explicit CVXPY solver choice and benchmark timing."""
    b = day["baseline_kwh"].values.astype(float)
    p = day["price_usd_kwh"].values.astype(float)
    c = day["carbon_gco2_kwh"].values.astype(float)
    n, S = len(b), b.sum()
    L = O.compute_limits(day, shift_frac)
    lo, hi, pk, ramp = L["lo"], L["hi"], L["pk"], L["ramp"]
    s = shift_frac
    up = (1 + tol) * S
    dn = (1 - tol) * S

    x = cp.Variable(n)
    cons = [
        x >= lo,
        x <= hi,
        x <= pk,
        cp.sum(x) <= up,
        x[1:] - x[:-1] <= ramp,
        x[:-1] - x[1:] <= ramp,
        x <= (1 + s) * b,
        x >= (1 - s) * b,
        cp.sum(x) >= dn,
    ]
    a, w = O.norm_weights(alpha, beta)
    # divide by the size of the baseline cost: real prices can make a day's cost zero or negative
    obj = a * (p @ x) / max(abs(p @ b), 1e-9) + w * (c @ x) / (c @ b)
    prob = cp.Problem(cp.Minimize(obj), cons)

    solver_map = {
        "CLARABEL": cp.CLARABEL,
        "HIGHS": cp.HIGHS,
        "OSQP": cp.OSQP,
        "SCS": cp.SCS,
    }
    target_solver = solver_map.get(solver_name.upper(), cp.CLARABEL)

    t0 = time.perf_counter()
    try:
        prob.solve(solver=target_solver)
    except Exception:
        prob.solve(solver=cp.SCS)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    ok = prob.status in ("optimal", "optimal_inaccurate") and x.value is not None
    x_val = np.asarray(x.value, float) if ok else b.copy()
    cost = float(p @ x_val) if ok else None
    carbon = float(c @ x_val / 1000) if ok else None

    return {
        "solver": solver_name,
        "status": prob.status,
        "ok": ok,
        "solve_ms": solve_ms,
        "objective": float(prob.value) if ok else None,
        "x": x_val,
        "cost": cost,
        "carbon_kg": carbon,
    }


def run_shiftable_sensitivity(frame: pd.DataFrame,
                              shares: list[float] | None = None) -> pd.DataFrame:
    """Evaluate how cost and carbon savings scale as flexible capacity varies from 5% to 30%."""
    if shares is None:
        shares = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    days = O.available_days(frame)
    rows = []

    for s in shares:
        cost_savs = []
        co2_savs = []
        cost_shift_only = []
        co2_shift_only = []
        pass_clean = 0
        runtimes = []

        for date in days:
            day = O.day_inputs(frame, date, baseline="actual")
            t0 = time.perf_counter()
            r = O.optimize_day(day, C.ALPHA_COST, C.BETA_CARBON, shift_frac=s, tol=C.ENERGY_TOLERANCE)
            runtimes.append((time.perf_counter() - t0) * 1000)
            sched = r["schedule"]
            acct = CA.account(sched)
            rep = CK.check(sched, C.ENERGY_TOLERANCE)
            if (rep["status"] == "PASS").all():
                pass_clean += 1

            cost_savs.append(acct["cost_savings_pct"])
            co2_savs.append(acct["co2_reduction_pct"])
            cost_shift_only.append(acct["cost_savings_from_shifting_usd"] / abs(acct["baseline_cost_usd"]) * 100)
            co2_shift_only.append(acct["co2_avoided_from_shifting_kg"] / acct["baseline_co2_kg"] * 100)

        rows.append({
            "shiftable_share_pct": round(s * 100, 1),
            "shift_fraction": s,
            "cost_saving_pct_mean": round(float(np.mean(cost_savs)), 2),
            "co2_reduction_pct_mean": round(float(np.mean(co2_savs)), 2),
            "cost_saving_shift_only_mean": round(float(np.mean(cost_shift_only)), 2),
            "co2_saving_shift_only_mean": round(float(np.mean(co2_shift_only)), 2),
            "constraint_pass_rate_pct": round(pass_clean / len(days) * 100, 1),
            "median_solve_ms": round(float(np.median(runtimes)), 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OPT_DIR / "shiftable_share_sensitivity.csv", index=False)
    _plot_shiftable_sensitivity(df)
    return df


def run_solver_benchmark(frame: pd.DataFrame,
                         solvers: list[str] | None = None) -> pd.DataFrame:
    """Benchmark Clarabel vs HiGHS vs OSQP for execution speed and objective agreement."""
    if solvers is None:
        solvers = ["CLARABEL", "HIGHS", "OSQP"]
    days = O.available_days(frame)
    rows = []

    for s_name in solvers:
        solve_times = []
        statuses = []
        objs = []

        for date in days:
            day = O.day_inputs(frame, date, baseline="actual")
            res = solve_with_solver(day, C.ALPHA_COST, C.BETA_CARBON, solver_name=s_name)
            solve_times.append(res["solve_ms"])
            statuses.append(res["status"])
            if res["objective"] is not None:
                objs.append(res["objective"])

        rows.append({
            "solver": s_name,
            "days_tested": len(days),
            "optimal_status_pct": round(sum(s == "optimal" for s in statuses) / len(statuses) * 100, 1),
            "mean_solve_ms": round(float(np.mean(solve_times)), 2),
            "median_solve_ms": round(float(np.median(solve_times)), 2),
            "p95_solve_ms": round(float(np.percentile(solve_times, 95)), 2),
            "mean_objective": round(float(np.mean(objs)), 6) if objs else None,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OPT_DIR / "solver_benchmark.csv", index=False)
    _plot_solver_benchmark(df)
    return df


def _plot_shiftable_sensitivity(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5), dpi=150)
    plt.plot(df["shiftable_share_pct"], df["cost_saving_pct_mean"], "o-", color="#1f77b4",
             label="Total Cost Saving %", linewidth=2)
    plt.plot(df["shiftable_share_pct"], df["cost_saving_shift_only_mean"], "s--", color="#3b82f6",
             label="Shifting-Only Cost Saving %", linewidth=2)
    plt.plot(df["shiftable_share_pct"], df["co2_reduction_pct_mean"], "^-", color="#10b981",
             label="Total CO2 Reduction %", linewidth=2)
    plt.plot(df["shiftable_share_pct"], df["co2_saving_shift_only_mean"], "d--", color="#059669",
             label="Shifting-Only CO2 Saving %", linewidth=2)

    plt.xlabel("Shiftable Load Share (%)", fontsize=11, fontweight="bold")
    plt.ylabel("Savings (% of Baseline)", fontsize=11, fontweight="bold")
    plt.title("Sensitivity of Cost & CO2 Savings to Shiftable Load Capacity", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True, facecolor="white", loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shiftable_share_sensitivity.png")
    plt.close()


def _plot_solver_benchmark(df: pd.DataFrame) -> None:
    plt.figure(figsize=(7, 4.5), dpi=150)
    x = np.arange(len(df))
    width = 0.35

    plt.bar(x - width/2, df["median_solve_ms"], width, label="Median Solve Time (ms)", color="#0f766e")
    plt.bar(x + width/2, df["p95_solve_ms"], width, label="95th-Percentile (ms)", color="#14b8a6")

    plt.xticks(x, df["solver"], fontweight="bold", fontsize=11)
    plt.ylabel("Execution Time (milliseconds)", fontsize=11, fontweight="bold")
    plt.title("Solver Latency Benchmark: Clarabel vs. HiGHS vs. OSQP", fontsize=12, fontweight="bold")
    plt.legend(frameon=True, facecolor="white")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "solver_benchmark.png")
    plt.close()


def run_all() -> dict:
    C.ensure_dirs()
    frame = O.load_test_frame()
    sens = run_shiftable_sensitivity(frame)
    bench = run_solver_benchmark(frame)
    return {"sensitivity": sens, "benchmark": bench}


if __name__ == "__main__":
    run_all()

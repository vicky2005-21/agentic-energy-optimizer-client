"""Carbon Accounting Agent - turns a solved schedule into dollars and kilograms.

Pure accounting: it never re-runs a model or the optimizer. It also separates
savings that come from SHIFTING load in time from savings that come from simply
using less energy (the daily energy band allows +/- tol), so the two are never
confused in the report.
"""
from __future__ import annotations

import pandas as pd

from src.utils import config as C


def account(sched: pd.DataFrame) -> dict:
    b, x = sched["baseline_kwh"].values, sched["optimized_kwh"].values
    p, c = sched["price_usd_kwh"].values, sched["carbon_gco2_kwh"].values

    b_cost, o_cost = float((b * p).sum()), float((x * p).sum())
    b_co2, o_co2 = float((b * c).sum() / 1000), float((x * c).sum() / 1000)
    b_e, o_e = float(b.sum()), float(x.sum())

    cost_sav, co2_sav = b_cost - o_cost, b_co2 - o_co2
    # savings explained purely by consuming less energy at baseline-average price / intensity
    cost_from_less_energy = (b_e - o_e) * (b_cost / b_e)
    co2_from_less_energy = (b_e - o_e) * (b_co2 / b_e)
    return {
        "baseline_energy_kwh": b_e, "optimized_energy_kwh": o_e,
        "energy_change_pct": (o_e - b_e) / b_e * 100,
        "baseline_cost_usd": b_cost, "optimized_cost_usd": o_cost,
        "cost_savings_usd": cost_sav, "cost_savings_pct": cost_sav / max(abs(b_cost), 1e-9) * 100,
        "baseline_co2_kg": b_co2, "optimized_co2_kg": o_co2,
        "co2_avoided_kg": co2_sav, "co2_reduction_pct": co2_sav / b_co2 * 100,
        "cost_savings_from_shifting_usd": cost_sav - cost_from_less_energy,
        "cost_savings_from_less_energy_usd": cost_from_less_energy,
        "co2_avoided_from_shifting_kg": co2_sav - co2_from_less_energy,
        "co2_avoided_from_less_energy_kg": co2_from_less_energy,
    }


def hourly_table(sched: pd.DataFrame) -> pd.DataFrame:
    t = sched[["timestamp", "baseline_kwh", "optimized_kwh", "price_usd_kwh", "carbon_gco2_kwh"]].copy()
    t["baseline_cost_usd"] = t["baseline_kwh"] * t["price_usd_kwh"]
    t["optimized_cost_usd"] = t["optimized_kwh"] * t["price_usd_kwh"]
    t["baseline_co2_kg"] = t["baseline_kwh"] * t["carbon_gco2_kwh"] / 1000
    t["optimized_co2_kg"] = t["optimized_kwh"] * t["carbon_gco2_kwh"] / 1000
    return t


def write_latest(summary: dict, run_id: str) -> None:
    row = {"run_id": run_id, **summary}
    pd.DataFrame([row]).to_csv(C.CARBON_SUMMARY_FILE, index=False)

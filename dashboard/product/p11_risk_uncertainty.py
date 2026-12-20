"""Risk & Uncertainty page — scenario fan, nominal vs robust plan, price of robustness (UI-4, Sec 7.2, C3)."""
from __future__ import annotations

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import product_ui as U
from src.agents_core.agents.market_signal_agent import evaluate_signal_saving_loss, forecast_market_day
from src.agents_core.agents.risk_agent import (
    RISK_LEVELS,
    generate_scenarios,
    price_of_robustness_curve,
    solve_robust,
)
from src.agents_core.agents.safety_agent import SafetyAgent, extract_risk_features
from src.product import pipeline as P
from src.product import scheduler as S
from src.product import store

U.page(
    "11",
    "Risk & uncertainty",
    "Risk & uncertainty-aware scheduling",
    "Propagate the Forecasting Agent's calibrated prediction intervals into 20 load/price/carbon scenarios, "
    "compare the nominal schedule against a scenario-robust schedule (including lower-tail batch-move protection), "
    "and quantify the exact price of robustness.",
)

run = U.pick_run("risk_run", only=("COMPLETED", "BLOCKED"))
p = run["payload"]
if "day" not in p or "forecast" not in p:
    st.warning("This run has no forecast day available for uncertainty analysis. Pick another run.")
    st.stop()

d = P.day_inputs(run)
fc = d["forecast"]
cfg = S.FacilityConfig.from_dict(p["config"])
lo80 = fc["lower_kwh"].values.astype(float)
hi80 = fc["upper_kwh"].values.astype(float)
lo95 = fc["lower_95_kwh"].values.astype(float) if "lower_95_kwh" in fc else None
hi95 = fc["upper_95_kwh"].values.astype(float) if "upper_95_kwh" in fc else None

c1, c2 = st.columns([1, 1])
rho = c1.slider("Risk-aversion level (ρ)", 0.0, 1.0, 0.50, 0.25, help="0.0 = nominal forecast plan; 1.0 = full 95% scenario envelope protection.")
n_sc = c2.slider("Conformal scenarios (S)", 10, 40, 20, 5)

scenarios = generate_scenarios(d["load"], lo80, hi80, d["price"], d["carbon"], lo95=lo95, hi95=hi95, n_scenarios=n_sc, seed=42)
s_nom = S.day_signals(cfg, d["load"], d["price"], d["carbon"])
res_nom = solve_robust(cfg, d["load"], d["price"], d["carbon"], scenarios, risk_level=0.0)
res_rob = solve_robust(cfg, d["load"], d["price"], d["carbon"], scenarios, risk_level=rho)
por_rows = price_of_robustness_curve(cfg, d["load"], d["price"], d["carbon"], scenarios, levels=RISK_LEVELS)

acc_nom = S.account(res_nom["x"], s_nom["X0"], s_nom["p"], s_nom["c"]) if res_nom["status"] == "OPTIMAL" else None
acc_rob = S.account(res_rob["x"], s_nom["X0"], s_nom["p"], s_nom["c"]) if res_rob["status"] == "OPTIMAL" else None

# Safety risk monitor advisory score (Sec 6.6)
rel_w = float((hi80 - lo80).mean() / max(float(d["load"].mean()), 1e-6))
ck_rob = S.safety_check(cfg, s_nom, res_rob) if res_rob["status"] == "OPTIMAL" else pd.DataFrame()
r_feats, near_misses = extract_risk_features(cfg, s_nom, res_rob, ck_rob, rel_interval_width=rel_w)
risk_lvl, stress_p = SafetyAgent().predict_risk_level(r_feats)

U.kpis(
    [
        (
            "Scenario compliance",
            f"{res_rob.get('scenario_pass_rate_pct', 0.0):.0f}%",
            f"Nominal (ρ=0): {res_nom.get('scenario_pass_rate_pct', 0.0):.0f}% across {n_sc} scenarios",
            "good" if res_rob.get("scenario_pass_rate_pct", 0.0) >= res_nom.get("scenario_pass_rate_pct", 0.0) else "warn",
        ),
        (
            "Robust promised saving",
            f"&#36;{acc_rob['cost_savings_usd']:,.2f}" if acc_rob else "Blocked",
            f"Nominal: &#36;{acc_nom['cost_savings_usd']:,.2f}" if acc_nom else "Infeasible",
        ),
        (
            "Lower-tail batch guard",
            "Locked" if res_rob.get("batch_locked_for_risk") else "Movable",
            "Prevents min-load starvation on low-load evenings" if res_rob.get("batch_locked_for_risk") else "Safe to shift within envelope",
            "warn" if res_rob.get("batch_locked_for_risk") else "good",
        ),
        (
            "Safety risk monitor",
            risk_lvl,
            f"Advisory stress prob {stress_p:.0%} · {len(near_misses)} near-miss(es) (GR-2 deterministic gate separate)",
            "good" if risk_lvl == "LOW" else ("warn" if risk_lvl == "MEDIUM" else "bad"),
        ),
    ]
)

# ---- 1 Scenario Fan Chart + Nominal vs Robust Schedule -----------------------------------------
st.subheader("1 · Conformal scenario fan & nominal vs. robust schedule")
hours = [f"{h:02d}:00" for h in range(24)]
fig_fan = go.Figure()
fig_fan.add_trace(
    go.Scatter(
        x=hours + hours[::-1],
        y=list(scenarios["p95_load"]) + list(scenarios["p05_load"][::-1]),
        fill="toself",
        fillcolor="rgba(37,99,235,0.08)",
        line=dict(width=0),
        name="Scenario 5%–95% fan",
    )
)
fig_fan.add_trace(
    go.Scatter(
        x=hours + hours[::-1],
        y=list(scenarios["p90_load"]) + list(scenarios["p10_load"][::-1]),
        fill="toself",
        fillcolor="rgba(37,99,235,0.16)",
        line=dict(width=0),
        name="Scenario 10%–90% fan",
    )
)
for i in range(min(8, n_sc)):
    fig_fan.add_trace(
        go.Scatter(
            x=hours,
            y=scenarios["load"][i],
            mode="lines",
            line=dict(color="rgba(100,116,139,0.25)", width=1),
            showlegend=(i == 0),
            name="Sample scenarios" if i == 0 else None,
        )
    )
if res_nom["status"] == "OPTIMAL":
    fig_fan.add_trace(go.Scatter(x=hours, y=res_nom["x"], name="Nominal plan (ρ=0)", line=dict(color=U.AMBER, width=2.4, dash="dash")))
if res_rob["status"] == "OPTIMAL":
    fig_fan.add_trace(go.Scatter(x=hours, y=res_rob["x"], name=f"Robust plan (ρ={rho:.2f})", line=dict(color=U.BLUE, width=3.0)))
if not np.isnan(d["actual"]).any():
    fig_fan.add_trace(go.Scatter(x=hours, y=d["actual"], name="Actual load", line=dict(color="#0f172a", width=2.2)))

fig_fan.update_layout(title=f"Load scenarios & schedules · {run['forecast_date']}", yaxis_title="kWh per hour")
st.plotly_chart(U.style(fig_fan, 400), width="stretch")

# ---- 2 Price-of-Robustness Curve ---------------------------------------------------------------
st.subheader("2 · Price-of-robustness curve (C3)")
por_df = pd.DataFrame(por_rows)
fig_por = go.Figure()
fig_por.add_trace(
    go.Scatter(
        x=por_df["risk_level"],
        y=por_df["promised_cost_saving_usd"],
        mode="lines+markers",
        name="Promised cost saving ($/day)",
        line=dict(color=U.AMBER, width=2.8),
    )
)
fig_por.add_trace(
    go.Scatter(
        x=por_df["risk_level"],
        y=por_df["scenario_pass_rate_pct"],
        mode="lines+markers",
        name="Scenario limit compliance (%)",
        yaxis="y2",
        line=dict(color=U.GREEN, width=2.8),
    )
)
fig_por.update_layout(
    title="Saving vs. scenario limit compliance across risk aversion ρ",
    xaxis_title="Risk aversion ρ",
    yaxis_title="Promised cost saving ($/day)",
    yaxis2=dict(overlaying="y", side="right", title="Scenario compliance (%)", range=[0, 105], showgrid=False),
)
st.plotly_chart(U.style(fig_por, 340), width="stretch")
st.dataframe(por_df, hide_index=True, width="stretch")

# ---- 3 Market Signal Forecast Impact (Sec 7.1) -------------------------------------------------
with st.expander("Market Signal Agent: forecast vs. perfect signals (Sec 7.1)", expanded=False):
    fc_sig = forecast_market_day(pd.Timestamp(run["forecast_date"]))
    loss = evaluate_signal_saving_loss(cfg, d["load"], fc_sig["price"], fc_sig["carbon"], d["price"], d["carbon"])
    st.markdown(
        f"Method: **{html.escape(fc_sig['method'])}** · Forecast-signal plan saving: **&#36;{loss['forecast_plan_saving_usd']:,.2f}** "
        f"vs. perfect-signal saving **&#36;{loss['perfect_signal_saving_usd']:,.2f}** "
        f"(saving lost to signal error: **&#36;{loss['saving_lost_usd']:,.2f}**, CO₂ lost: **{loss['co2_lost_kg']:,.1f} kg**)."
    )

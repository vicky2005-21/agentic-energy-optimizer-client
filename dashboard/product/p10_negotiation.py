"""Negotiation & Trade-offs page — Pareto front, Nash bargaining & Safety veto (UI-3, Sec 7.3, C2)."""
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
from src.agents_core.agents.diagnosis_agent import propose_minimal_fixes
from src.agents_core.agents.mediator_agent import compute_pareto_front, select_nash_bargaining_point
from src.product import pipeline as P
from src.product import scheduler as S

U.page(
    "10",
    "Negotiation & trade-offs",
    "Multi-objective trade-offs & Pareto ranking",
    "Instead of a single fixed 50/50 objective, Cost (finance), Carbon (sustainability), and Production (operations) "
    "points are computed on a verified Pareto front and selected via a weighted Nash-product ranking — while the "
    "deterministic Safety Agent retains an absolute veto (GR-2).",
)

run = U.pick_run("neg_run", only=("COMPLETED", "BLOCKED"))
p = run["payload"]
if "day" not in p:
    st.warning("This run stopped before day-ahead optimization inputs were generated. Pick another run.")
    st.stop()

d = P.day_inputs(run)
cfg = S.FacilityConfig.from_dict(p["config"])

if run["status"] == "BLOCKED":
    st.markdown(
        f'<div class="blocked"><div class="ph">Run {run["run_id"]} was blocked by Safety</div>'
        f'<p>{html.escape(run.get("status_detail") or "")}</p></div>',
        unsafe_allow_html=True,
    )
    st.subheader("Diagnosis Agent — minimal feasible relaxations (Sec 7.6)")
    fixes = p.get("diagnosis_fixes") or propose_minimal_fixes(cfg, d["load"], d["price"], d["carbon"])
    if fixes:
        fix_df = pd.DataFrame(
            [
                {
                    "Rank": i + 1,
                    "Fix type": f["fix_type"],
                    "Acceptability": f["acceptability"],
                    "Verified feasible": "PASS" if f["feasible"] else "FAIL",
                    "Suggested change": f["description"],
                }
                for i, f in enumerate(fixes)
            ]
        )
        st.dataframe(fix_df, hide_index=True, width="stretch")
    else:
        st.info("No single relaxation restored feasibility for this configuration.")
    st.stop()

# Interactive stakeholder weights (weighted Pareto ranking, live adjustable)
st.subheader("1 · Stakeholder ranking weights")
w1, w2, w3 = st.columns(3)
wc = w1.slider("Cost Agent weight (Finance)", 0.05, 0.90, 0.40, 0.05)
wcb = w2.slider("Carbon Agent weight (Sustainability)", 0.05, 0.90, 0.35, 0.05)
wp = w3.slider("Production Agent weight (Operations)", 0.05, 0.90, 0.25, 0.05)
tot_w = wc + wcb + wp
weights = {"cost": wc / tot_w, "carbon": wcb / tot_w, "production": wp / tot_w}

with st.spinner("Computing verified Pareto front and weighted Pareto ranking..."):
    front = compute_pareto_front(cfg, d["load"], d["price"], d["carbon"])

if not front:
    st.warning("No feasible Pareto schedules could be computed for this configuration.")
    st.stop()

agreed = select_nash_bargaining_point(front, weights)
ideal_cost = max(pt["cost_savings_usd"] for pt in front)
ideal_co2 = max(pt["co2_avoided_kg"] for pt in front)
cost_share = agreed["cost_savings_usd"] / max(ideal_cost, 1e-6) * 100.0 if ideal_cost > 1e-6 else 100.0
co2_share = agreed["co2_avoided_kg"] / max(ideal_co2, 1e-6) * 100.0 if ideal_co2 > 1e-6 else 100.0

U.kpis(
    [
        ("Top-ranked Pareto plan", agreed["label"], f"Pareto points: {len(front)} · Safety: ACCEPT", "good"),
        ("Cost saving", f"&#36;{agreed['cost_savings_usd']:,.2f}", f"{cost_share:.0f}% of Cost Agent ideal (&#36;{ideal_cost:,.2f})", "good"),
        ("CO₂ avoided", f"{agreed['co2_avoided_kg']:,.1f} kg", f"{co2_share:.0f}% of Carbon Agent ideal ({ideal_co2:,.1f} kg)", "good"),
        ("Production stability", f"{agreed['production_score']:.2f}", "1.00 = zero disruption & fixed batch"),
        ("Weighted ranking score", f"{agreed['nash_score']:.3f}", f"w=({weights['cost']:.2f}, {weights['carbon']:.2f}, {weights['production']:.2f})"),
    ]
)

# ---- 2 Pareto Front Chart (Cost vs CO2, Production as colour) ----------------------------------
st.subheader("2 · Verified Pareto front (Cost vs. CO₂, coloured by Production stability)")
pf_df = pd.DataFrame(
    [
        {
            "Label": pt["label"],
            "Cost saving ($)": pt["cost_savings_usd"],
            "CO2 avoided (kg)": pt["co2_avoided_kg"],
            "Production stability": pt["production_score"],
            "Weighted rank score": pt.get("nash_score", 0.0),
            "Selected": "Top-ranked (weighted)" if pt is agreed else "Pareto candidate",
        }
        for pt in front
    ]
)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=pf_df["Cost saving ($)"],
        y=pf_df["CO2 avoided (kg)"],
        mode="markers+text",
        text=pf_df["Label"],
        textposition="top center",
        marker=dict(
            size=13,
            color=pf_df["Production stability"],
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Production<br>stability"),
            line=dict(width=1, color="#1e293b"),
        ),
        name="Pareto frontier (all Safety PASS)",
    )
)
fig.add_trace(
    go.Scatter(
        x=[agreed["cost_savings_usd"]],
        y=[agreed["co2_avoided_kg"]],
        mode="markers",
        marker=dict(size=22, symbol="star", color=U.RED, line=dict(width=2, color="#ffffff")),
        name=f"Top-ranked Pareto point ({agreed['label']})",
    )
)
fig.update_layout(
    title="Pareto trade-off frontier (baseline = disagreement point at $0, 0 kg)",
    xaxis_title="Electricity cost saving ($/day)",
    yaxis_title="CO₂ emissions avoided (kg/day)",
)
st.plotly_chart(U.style(fig, 420), width="stretch")

st.dataframe(
    pf_df.style.format({"Cost saving ($)": "${:,.2f}", "CO2 avoided (kg)": "{:,.1f}", "Production stability": "{:.3f}", "Weighted rank score": "{:.4f}"}),
    hide_index=True,
    width="stretch",
)

# ---- 3 Ranking / Transcript & Safety veto status ----------------------------------------------
st.subheader("3 · Weighted Pareto ranking & Safety veto status")
stored_neg = p.get("negotiation")
if stored_neg and stored_neg.get("transcript"):
    for rd in stored_neg["transcript"]:
        with st.expander(f"Round {rd['round']} · Proposal: {rd['candidate_label']} (rank score {rd['nash_score']:.3f})", expanded=True):
            for ag, resp in rd["responses"].items():
                badge = U.pill("ACCEPT" if resp["accepted"] else "WARN", "ACCEPT" if resp["accepted"] else "CRITIQUE")
                st.markdown(f"**{ag}** {badge} — {html.escape(resp['detail'])}", unsafe_allow_html=True)
    veto_txt = "VETOED (blocked)" if stored_neg.get("vetoed") else "ACCEPTED (all deterministic limits passed)"
    st.caption(f"Final deterministic Safety Agent verdict: **{veto_txt}**.")
else:
    st.markdown(
        f'<div class="card"><div class="ph">Live Weighted Pareto Ranking Summary</div>'
        f'<p>Reference point: unoptimized baseline ($0 saving, 0 kg CO₂). '
        f'Top-ranked compromise: <b>{html.escape(agreed["label"])}</b> — retains <b>{cost_share:.0f}%</b> of ideal cost saving, '
        f'<b>{co2_share:.0f}%</b> of ideal CO₂ reduction, and <b>{agreed["production_score"]:.2f}</b> production stability.</p>'
        f'<p>Deterministic Safety Agent check: {U.pill("SUCCESS", "ACCEPT · All limits verified")}</p></div>',
        unsafe_allow_html=True,
    )

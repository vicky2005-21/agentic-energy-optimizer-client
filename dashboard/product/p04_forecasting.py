import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import product_ui as U
from src.product import store

U.page("04", "AI forecasting", "AI forecasting",
       "The next 24 hours of facility demand, how accurate the model is against simple methods, why it predicted what "
       "it did, and how certain the prediction is.")

run = U.pick_run("fc_run")
fcp = run["payload"].get("forecast")
if not fcp:
    st.warning("This run stopped before the forecast was made. Pick another run.")
    st.stop()
fc = store.frame(fcp["forecast"])
fc["timestamp"] = pd.to_datetime(fc["timestamp"])
bm = store.frame(fcp["benchmark"]).set_index("model")
x = bm.loc["XGBoost"]
simple = bm.loc[fcp["best_simple"]]
dm = fcp.get("day_metrics")

U.kpis([
    ("Forecast day", run["forecast_date"], "planned shutdown" if run["payload"].get("shutdown") else "working day"),
    ("Forecast energy", f"{fc['forecast_kwh'].sum():,.0f} kWh", f"peak {fc['forecast_kwh'].max():,.0f} kWh at {int(fc['forecast_kwh'].idxmax()):02d}:00"),
    ("Hourly error (WAPE)", f"{x['WAPE_pct']:.1f}%", f"14 held-out days · best simple rule {simple['WAPE_pct']:.1f}%",
     "good" if fcp["beats_baseline"] else "bad"),
    ("Better than simple rule", f"{(1 - x['WAPE_pct'] / simple['WAPE_pct']) * 100:.0f}%", f"vs {fcp['best_simple'].lower()}",
     "good" if fcp["beats_baseline"] else "bad"),
    ("This day's error", f"{dm['WAPE_pct']:.1f}%" if dm else "unknown", "WAPE against the real load" if dm else "true day-ahead forecast: no actual yet"),
])
if not fcp["beats_baseline"]:
    st.markdown('<div class="warnbox">On this dataset XGBoost does <b>not</b> beat the best simple forecasting rule. '
                'The recommendation still uses it, but the AI forecast adds no accuracy here.</div>', unsafe_allow_html=True)

# ---- forecast chart ----------------------------------------------------------------------------
labels = [f"{h:02d}:00" for h in range(24)]
fig = go.Figure()
fig.add_trace(go.Scatter(x=labels + labels[::-1], y=list(fc["upper_kwh"]) + list(fc["lower_kwh"][::-1]), fill="toself",
                         fillcolor="rgba(37,99,235,.12)", line=dict(width=0), name=f"80% interval", hoverinfo="skip"))
if fcp["actual_known"]:
    fig.add_trace(go.Scatter(x=labels, y=fc["actual_kwh"], name="Actual demand", line=dict(color="#0f172a", width=2.6)))
fig.add_trace(go.Scatter(x=labels, y=fc["forecast_kwh"], name="AI-predicted demand", line=dict(color=U.BLUE, width=2.6, dash="dot")))
fig.update_layout(title=f"Actual vs. AI-predicted energy demand · {run['forecast_date']}", yaxis_title="kWh per hour")
st.plotly_chart(U.style(fig, 400), width="stretch")
iv = fcp["interval"]
st.caption(f"Shaded: empirical 80% prediction interval from the forecast errors on the 14 held-out days "
           f"({iv['coverage_pct']:.0f}% of those hours fell inside it). Wider band = less certain hour.")

# ---- benchmark --------------------------------------------------------------------------------
st.subheader("Model comparison on 14 held-out days")
a, b = st.columns([1.25, 1])
with a:
    t = bm.reset_index()[["model", "MAE", "RMSE", "MAPE_pct", "WAPE_pct", "R2", "peak_error_pct", "peak_timing_error_h"]]
    t.columns = ["Model", "MAE (kWh)", "RMSE (kWh)", "MAPE %", "WAPE %", "R²", "Peak demand error %", "Peak timing error (h)"]
    st.dataframe(t.style.format({c: "{:.1f}" for c in t.columns[1:]} | {"R²": "{:.3f}"})
                 .highlight_min(subset=["MAE (kWh)", "RMSE (kWh)", "WAPE %"], color="#dcfce7"),
                 hide_index=True, width="stretch")
    st.markdown(f'<p class="muted">Trained only on data before {fcp["holdout"][0][:10]}, scored on {fcp["holdout"][0][:10]} to '
                f'{fcp["holdout"][1][:10]} (chronological, never shuffled). MAPE is computed only for hours above 10% of the '
                'average load, where it is meaningful. Peak demand error: miss on each day\'s highest hour.</p>', unsafe_allow_html=True)
with b:
    order = t.sort_values("WAPE %")
    fig = go.Figure(go.Bar(x=order["WAPE %"], y=order["Model"], orientation="h", text=order["WAPE %"].map("{:.1f}%".format),
                           textposition="outside", marker_color=[U.BLUE if m == "XGBoost" else "#cbd5e1" for m in order["Model"]]))
    fig.update_layout(title="Hourly error, WAPE (lower is better)", yaxis=dict(autorange="reversed"), xaxis_title="%",
                      xaxis_range=[0, order["WAPE %"].max() * 1.3])
    st.plotly_chart(U.style(fig, 300, legend=False), width="stretch")
bd = store.frame(fcp.get("by_daytype"))
if not bd.empty:
    st.markdown("**Weekdays and weekends (XGBoost, held-out days):** " + " · ".join(
        f"{r.day_type}: WAPE {r.WAPE_pct:.1f}%, MAE {r.MAE:.1f} kWh" for r in bd.itertuples()))

# ---- explainable AI ---------------------------------------------------------------------------------
st.subheader("Why did the AI predict this demand?")
imp = pd.Series(fcp["importance"]["data"], index=fcp["importance"]["index"]).sort_values()
contrib = store.frame(fcp["contrib"])
a, b = st.columns([1, 1.15], gap="large")
with a:
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#0f766e",
                           text=[f"{v:.0f}%" for v in imp.values], textposition="outside"))
    fig.update_layout(title="Share of the explanation, this forecast day", xaxis_title="% of total |SHAP contribution|",
                      xaxis_range=[0, imp.max() * 1.25])
    st.plotly_chart(U.style(fig, 360, legend=False), width="stretch")
    st.caption("Measured with exact TreeSHAP values from the XGBoost model (not illustrative).")
with b:
    hour = st.slider("Explain one hour", 0, 23, int(fc["forecast_kwh"].idxmax()), format="%d:00")
    c = contrib.iloc[hour]
    base = float(np.expm1(fcp["bias"]))
    eff = (np.exp(c) - 1) * 100
    eff = eff.reindex(eff.abs().sort_values().index)
    fig = go.Figure(go.Bar(x=eff.values, y=eff.index, orientation="h",
                           marker_color=[U.GREEN if v < 0 else U.RED for v in eff.values],
                           text=[f"{v:+.0f}%" for v in eff.values], textposition="outside"))
    span = max(abs(eff.min()), abs(eff.max()), 5) * 1.35
    fig.update_layout(title=f"{hour:02d}:00 · forecast {fc['forecast_kwh'][hour]:,.0f} kWh", xaxis_title="effect on the forecast (%)",
                      xaxis_range=[min(eff.min() * 1.35, -5), max(eff.max() * 1.35, 5)])
    st.plotly_chart(U.style(fig, 360, legend=False), width="stretch")
    top = eff.abs().sort_values(ascending=False).index[:2]
    st.markdown(f'<p class="muted">The model starts from a typical hour of about {base:,.0f} kWh. For {hour:02d}:00 the inputs '
                f'that matter most are <b>{top[0].lower()}</b> ({eff[top[0]]:+.0f}%) and <b>{top[1].lower()}</b> '
                f'({eff[top[1]]:+.0f}%). Effects multiply: the model learns the logarithm of the load.</p>', unsafe_allow_html=True)

# ---- reliability -----------------------------------------------------------------------------------
st.subheader("How reliable is this forecast?")
r1, r2 = st.columns(2)
with r1:
    width = ((fc["upper_kwh"] - fc["lower_kwh"]) / fc["forecast_kwh"].clip(lower=1e-9)).median() * 100
    st.markdown(f"""
<div class="card"><div class="ph">Uncertainty</div>
<p>The 80% interval is typically ±{width / 2:.0f}% around the forecast. It comes from the model's own errors on the
14 held-out days, so it reflects this plant's real predictability.</p>
<p>The effect of forecast error on the plan is tested in <b>Optimization studio → What-if</b> (forecast perturbation) and
measured on the real day in <b>Safety and validation</b>.</p></div>""", unsafe_allow_html=True)
with r2:
    st.markdown("""
<div class="card"><div class="ph">Scientific safeguards</div>
<p>✓ No leakage: every load input is at least 24 hours old at forecast time.</p>
<p>✓ Chronological training and testing; never a random split.</p>
<p>✓ Compared against previous-day and previous-week persistence, linear regression and random forest.</p>
<p>✓ Several unseen days (14), weekdays and weekends reported separately.</p>
<p>✓ Model retrained for every run on all data before the forecast day.</p></div>""", unsafe_allow_html=True)
st.caption(f"Model {run['model_version']} · trained on {fcp['train_hours']:,} hours · run {run['run_id']}")

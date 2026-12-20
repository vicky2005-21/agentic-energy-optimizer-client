"""System Health page — data/concept drift, solver health, agent failures & hash chain (UI-7, Sec 7.8)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import product_ui as U
from src.agents_core.agents.drift_monitor_agent import compute_psi, compute_system_health
from src.product import store
from src.utils import config as C

U.page(
    "14",
    "System health",
    "System health & drift monitor",
    "Monitor Population Stability Index (PSI) data drift, forecast residual drift, optimization solver health, "
    "per-agent failure rates, SHA-256 audit hash-chain integrity, and active policy versions (Sec 7.8).",
)
U.run_context_strip()

health = compute_system_health()

U.kpis(
    [
        ("Stored runs", f"{health['total_runs']}", f"{health['completed_runs']} completed · {health['blocked_runs']} blocked"),
        ("Failure rate", f"{health['failure_rate_pct']:.1f}%", f"{health['failed_runs']} failed runs",
         "good" if health["failure_rate_pct"] < 15.0 else "warn"),
        ("Solver latency", f"{health['median_solve_ms']:.1f} ms", f"median · max {health['max_solve_ms']:.1f} ms", "good"),
        ("Audit hash chain", "VALID" if health["hash_chain_ok"] else "BROKEN",
         f"{health['hash_chain_checked']} runs verified (SHA-256)", "good" if health["hash_chain_ok"] else "bad"),
    ]
)

# ---- 1 Per-Agent Failure & Latency Table -------------------------------------------------------
st.subheader("1 · Agent execution health")
if health["agent_table"]:
    ag_df = pd.DataFrame(health["agent_table"])
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        st.dataframe(
            ag_df.style.format({"failure_rate_pct": "{:.1f}%", "blocked_rate_pct": "{:.1f}%", "mean_seconds": "{:.3f} s"}),
            hide_index=True,
            width="stretch",
        )
    with c2:
        fig = go.Figure(
            go.Bar(
                x=ag_df["mean_seconds"],
                y=ag_df["agent"],
                orientation="h",
                marker_color=U.BLUE,
                text=[f"{v:.2f}s" for v in ag_df["mean_seconds"]],
                textposition="outside",
            )
        )
        fig.update_layout(title="Mean agent runtime (s)", xaxis_title="Seconds", yaxis=dict(autorange="reversed"))
        st.plotly_chart(U.style(fig, 340, legend=False), width="stretch")
else:
    st.info("No agent executions logged yet.")

# ---- 2 Data Drift (PSI) Check on Latest Dataset ------------------------------------------------
st.subheader("2 · Data drift check (Population Stability Index)")
runs = store.list_runs(50)
latest_hash = None
if not runs.empty:
    for r in runs.itertuples():
        full = store.get_run(r.run_id)
        if full and full.get("dataset_hash"):
            latest_hash = full["dataset_hash"]
            latest_name = full.get("dataset_name") or "dataset"
            break

if latest_hash:
    hourly = store.load_dataset(latest_hash)
    if hourly is not None and len(hourly) >= 24 * 14:
        vals = hourly[C.TARGET_COL].astype(float).values
        win = 24 * 7
        psi = compute_psi(vals[:-win], vals[-win:])
        status = "DRIFT ALERT (retrain recommended)" if psi >= 0.25 else ("MODERATE SHIFT" if psi >= 0.15 else "STABLE")
        tone = "bad" if psi >= 0.25 else ("warn" if psi >= 0.15 else "good")
        U.kpis(
            [
                ("Latest dataset", str(latest_name)[:32], f"hash {latest_hash}"),
                ("7-day PSI", f"{psi:.3f}", status, tone),
                ("Reference mean", f"{vals[:-win].mean():,.1f} kWh", f"prior {len(vals[:-win]) // 24} days"),
                ("Recent 7d mean", f"{vals[-win:].mean():,.1f} kWh", "trailing 7 days"),
            ]
        )
    else:
        st.info("Latest dataset has fewer than 14 days for a 7-day PSI comparison.")
else:
    st.info("Run an analysis to inspect live PSI data drift on its uploaded facility dataset.")

# ---- 3 Active Learned Policy Versions & Last Retrain -------------------------------------------
st.subheader("3 · Active agent policy versions (last learning update / retrain)")
if health["active_policies"]:
    pol_df = pd.DataFrame(health["active_policies"])
    pol_df["updated_utc"] = pol_df["updated_utc"].str.replace("T", " ").str[:19]
    pol_df.columns = ["Agent", "Active Version", "Last Updated (UTC)"]
    st.dataframe(pol_df, hide_index=True, width="stretch")
else:
    st.info("No agent policies seeded yet. Policies seed automatically on the first run.")

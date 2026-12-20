"""Agent Brain page — Agent Cards, Memory, Policy Versioning, Reward History & Rollback (UI-1, AG-1.3, AG-3.3)."""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import product_ui as U
from src.agents_core.agents import build_extended_registry
from src.agents_core.policy import PolicyStore
from src.product import store

U.page(
    "12",
    "Agent brain",
    "Agent brain: memory, policies & rewards",
    "Inspect what every agent remembers (episodic runs & semantic plant facts), its active policy version "
    "and parameters, its delayed reward history, and every policy learning update with evidence — with "
    "one-click rollback to any earlier policy version (AG-1.3).",
)
U.run_context_strip()

registry = build_extended_registry()
cards = registry.cards()
card_by_name = {c.name: c for c in cards}

# ---- 1 Agent Selector & Card -------------------------------------------------------------------
agent_name = st.selectbox("Inspect agent", [c.name for c in cards], index=3)
card = card_by_name[agent_name]
agent_obj = registry.get(agent_name)
pstore = PolicyStore()
active_pol = pstore.get_active(agent_name, default_params=agent_obj.default_policy_params())
history = pstore.history(agent_name)

eps_df = store.get_episodes(agent=agent_name, limit=100)
rew_df = store.get_rewards(agent=agent_name, limit=100)
facts_df = store.get_memory_facts(agent=agent_name)

has_selected = not eps_df.empty
has_fitted = (agent_name in ("Forecasting Agent", "Data Quality Agent")) and has_selected
has_updated = len(history) > 1 or active_pol.version != "v1"

learns_badge = U.pill("SUCCESS", "Learning-capable") if card.learns else U.pill("SKIPPED", "Rule / Static")
sel_badge = U.pill("REUSED", "Selected: Yes") if has_selected else U.pill("SKIPPED", "Selected: No")
fit_badge = U.pill("REUSED", "Fitted: Yes") if has_fitted else U.pill("SKIPPED", "Fitted: No")
upd_badge = U.pill("SUCCESS", f"Updated: Yes ({active_pol.version})") if has_updated else U.pill("WARN", "Updated: No (v1)")
safety_badge = U.pill("WARN", "Deterministic Safety Core (GR-2)") if card.safety_deterministic else ""

st.markdown(
    f'<div class="panel"><div class="ph">{html.escape(card.name)} '
    f'<span>{learns_badge} {sel_badge} {fit_badge} {upd_badge} {safety_badge}</span></div>'
    f'<div class="tx"><div><b>Role:</b> {html.escape(card.role)}<br>'
    f'<b>Inputs:</b> {html.escape(", ".join(card.inputs))}<br>'
    f'<b>Outputs:</b> {html.escape(", ".join(card.outputs))}<br>'
    f'<b>Reward definition:</b> {html.escape(card.reward_spec)}</div></div></div>',
    unsafe_allow_html=True,
)

U.kpis(
    [
        ("Active policy", active_pol.version, f"{len(history)} version(s) stored", "good"),
        ("Episodes logged", f"{len(eps_df)}", "in agent_episodes"),
        ("Rewarded episodes", f"{len(rew_df)}", f"mean reward {rew_df['reward'].mean():.3f}" if not rew_df.empty else "awaiting outcomes"),
        ("Semantic facts", f"{len(facts_df)}", "in agent_memory_facts"),
    ]
)

# ---- 2 Tabs: Policy & Rollback | Memory | Rewards ----------------------------------------------
t1, t2, t3 = st.tabs(["1 · Active policy & rollback", "2 · Memory (episodes & facts)", "3 · Reward history"])

with t1:
    c_l, c_r = st.columns([1.2, 1], gap="large")
    with c_l:
        st.markdown(f"**Active policy `{active_pol.version}` parameters**")
        st.json(active_pol.params)
        if active_pol.evidence:
            st.markdown("**Evidence for active version**")
            st.json(active_pol.evidence)
    with c_r:
        st.markdown("**Policy version history & rollback (AG-1.3)**")
        hist_df = pd.DataFrame(
            [
                {
                    "Version": p.version,
                    "Parent": p.parent_version or "-",
                    "Active": "ACTIVE" if p.active else "",
                    "Created (UTC)": p.created_utc.replace("T", " ")[:19],
                    "Evidence": json.dumps(p.evidence)[:120],
                }
                for p in history
            ]
        )
        st.dataframe(hist_df, hide_index=True, width="stretch")
        if len(history) > 1:
            target = st.selectbox("Rollback to version", [p.version for p in history], index=0, key="rb_ver")
            if st.button(f"↺ Rollback {agent_name} to {target}", width="stretch"):
                pstore.rollback(agent_name, target)
                st.success(f"Rolled back {agent_name} to policy {target}.")
                st.rerun()
        else:
            st.caption("Only initial version v1 exists so far. Run analyses or the Learning Lab to generate policy updates.")

with t2:
    st.markdown("**Semantic memory facts (`agent_memory_facts`)**")
    if facts_df.empty:
        st.info("No semantic facts recorded for this agent yet.")
    else:
        show_f = facts_df[["plant_key", "fact_key", "value_json", "confidence", "updated_utc"]].copy()
        show_f.columns = ["Plant", "Fact key", "Value", "Confidence", "Updated (UTC)"]
        st.dataframe(show_f, hide_index=True, width="stretch")

    st.markdown("**Recent episodic memory (`agent_episodes`)**")
    if eps_df.empty:
        st.info("No episodes recorded for this agent yet. Run an analysis on New analysis or Overview.")
    else:
        show_e = eps_df[["episode_id", "run_id", "policy_version", "confidence", "exploratory", "created_utc"]].head(25).copy()
        show_e["exploratory"] = show_e["exploratory"].map(lambda v: "Exploratory" if v else "Exploit")
        show_e.columns = ["Episode", "Run", "Policy", "Confidence", "Mode", "Created (UTC)"]
        st.dataframe(show_e, hide_index=True, width="stretch")

with t3:
    if rew_df.empty:
        st.info("No delayed rewards computed yet for this agent in the operational database. Rewards populate when actual outcomes arrive or in the Learning Lab.")
    else:
        r_plot = rew_df.sort_values("computed_utc")
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=r_plot["computed_utc"],
                y=r_plot["reward"],
                mode="lines+markers",
                name="Delayed reward",
                line=dict(color=U.BLUE, width=2.4),
            )
        )
        fig.update_layout(title=f"Delayed reward history · {agent_name}", yaxis_title="Reward")
        st.plotly_chart(U.style(fig, 320), width="stretch")
        st.dataframe(r_plot[["run_id", "policy_version", "reward", "outcome_source", "computed_utc"]], hide_index=True, width="stretch")

"""For the professor: how the agents think — loop diagram, live agent cards, and live agent code."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard import product_ui as U  # noqa: E402
from src.agents_core.agents import build_extended_registry  # noqa: E402
from src.product import store  # noqa: E402

U.page(
    "16",
    "How the agents think",
    "How the agents think: perceive → decide → act → reward → learn",
    "The registry contains 20 roles. For the selected run, this page shows which acted, which used a learned policy, "
    "and which actually updated.",
)

registry = build_extended_registry()
cards = registry.cards()
n_learn = sum(1 for c in cards if c.learns)

runs_all = store.list_runs(200)
selected_run = U.pick_run("think_run") if not runs_all.empty else None
acted_agents: set[str] = set()
selected_rule_agents: set[str] = set()
fitted_agents: set[str] = set()
updated_agents: set[str] = set()

if selected_run is not None:
    rid = selected_run["run_id"]
    steps_df = store.get_steps(rid)
    eps_df = store.get_episodes(run_id=rid, limit=200)
    pol_df = store.get_policies()

    if not steps_df.empty:
        for s_row in steps_df.itertuples():
            if s_row.status in ("SUCCESS", "REUSED", "BLOCKED"):
                acted_agents.add(str(s_row.agent).split(" (P")[0])
    if not eps_df.empty:
        for e_row in eps_df.itertuples():
            acted_agents.add(str(e_row.agent))
            selected_rule_agents.add(str(e_row.agent))
    # Fitted (model trained in this run): Forecasting trains fresh on live runs (not REUSED);
    # Data Quality fits Isolation Forest if it ran.
    if not steps_df.empty:
        fc_rows = steps_df[steps_df["agent"].str.startswith("Forecasting Agent")]
        if not fc_rows.empty and (fc_rows["status"] == "SUCCESS").any():
            fitted_agents.add("Forecasting Agent")
        dq_rows = steps_df[steps_df["agent"].isin(["Data Agent", "Data Quality Agent"])]
        if not dq_rows.empty and (dq_rows["status"] == "SUCCESS").any():
            fitted_agents.add("Data Quality Agent")
    # Updated (policy version changed beyond initial v1 in PolicyStore)
    if not pol_df.empty:
        for ag_nm, grp in pol_df.groupby("agent"):
            if len(grp) > 1 or any(str(v) != "v1" for v in grp["version"]):
                updated_agents.add(str(ag_nm))

def _acted(c) -> bool:
    return c.name in acted_agents or c.legacy_name in acted_agents

U.kpis([
    ("Registered roles", str(len(cards)), "in src/agents_core/agents"),
    ("Acted in this run", str(sum(1 for c in cards if _acted(c))), selected_run["run_id"] if selected_run else "no run"),
    ("Fitted (trained model)", str(sum(1 for c in cards if c.name in fitted_agents)), "trained on history < D in this run"),
    ("Updated (policy > v1)", str(sum(1 for c in cards if c.name in updated_agents)), f"of {n_learn} learning-capable roles"),
])

tab_loop, tab_agents, tab_code = st.tabs(
    ["1 · The agent loop", "2 · All agents (live)", "3 · See an agent's real code"]
)

with tab_loop:
    st.subheader("Before vs now")
    c1, c2 = st.columns(2)
    c1.markdown(
        "**Before (pipeline)**\n\n"
        "Data → Forecast → Optimize → Check → Report\n\n"
        "- Same calculation every day\n- No memory\n- No reward\n- Never improves"
    )
    c2.markdown(
        "**Now (learning agents)**\n\n"
        "Each agent: perceive → decide → act → reward → learn\n\n"
        "- Memory of past days and plant facts\n- Chooses between options with a reason\n"
        "- Rewarded on the **real** next-day outcome\n- Updates a versioned policy (can be rolled back)"
    )
    st.subheader("One agent's cycle (every agent follows this contract — `src/agents_core/base.py`)")
    st.graphviz_chart(
        """
        digraph G {
          layout=circo; bgcolor="transparent"; mindist=0.6;
          node [shape=box, style="rounded,filled", fillcolor="#eef2ff", color="#2563eb", fontname="Helvetica", fontsize=16];
          mem [label="Memory\\n(past days + plant facts,\\nno future data)", fillcolor="#f0fdf4", color="#15803d"];
          pol [label="Policy vN\\n(versioned,\\nrollback)", fillcolor="#f0fdf4", color="#15803d"];
          perceive [label="1. Perceive\\nmessages + data + memory"];
          decide [label="2. Decide\\npick an option\\n+ confidence + reason"];
          act [label="3. Act\\nupdate plan,\\nsend messages"];
          day [label="Real day happens", shape=ellipse, fillcolor="#fff7ed", color="#b45309"];
          reward [label="4. Reward\\nfrom REAL outcome"];
          learn [label="5. Learn\\nnew policy version"];
          mem -> perceive; pol -> decide;
          perceive -> decide -> act -> day -> reward -> learn;
          learn -> pol [style=dashed]; reward -> mem [style=dashed, label="store episode"];
        }
        """
    )
    st.subheader("How the agents work together in one run")
    st.graphviz_chart(
        """
        digraph G {
          rankdir=TB; bgcolor="transparent"; nodesep=0.5;
          node [shape=box, style="rounded,filled", fillcolor="#eef2ff", color="#2563eb", fontname="Helvetica", fontsize=16];
          data [label="Data Quality\\nFeature\\nMarket Signal"];
          fc [label="Forecasting\\n(5-model Hedge ensemble\\n+ conformal intervals)"];
          risk [label="Risk & Uncertainty\\n(safety buffer)"];
          pref [label="Preference\\n(LinUCB bandit)"];
          neg [label="Cost · Carbon · Production\\n+ Mediator\\n(negotiation, ≤3 rounds)"];
          opt [label="Optimization / RL\\n(LP + RL with QP projection)"];
          safe [label="Safety\\nVETO", fillcolor="#fef2f2", color="#b91c1c"];
          eng [label="Engineer\\napprove / reject", shape=ellipse, fillcolor="#fff7ed", color="#b45309"];
          acc [label="Accountability\\n(promise vs real)"];
          data -> fc -> risk -> opt; pref -> opt; neg -> opt; opt -> safe -> eng;
          safe -> neg [label="reject → renegotiate", style=dashed, color="#b91c1c"];
          eng -> acc; eng -> pref [label="feedback = reward", style=dashed];
          acc -> fc [label="reward", style=dashed];
        }
        """
    )
    st.caption("Dashed arrows = rewards and feedback that drive learning. All messages are stored and shown on "
               "the Agent communication page.")

with tab_agents:
    st.subheader("Registered roles vs. what actually happened in the selected run")
    st.caption(
        "**Selected (rule chose)** = recorded an explicit decision episode in this run · "
        "**Fitted (model trained)** = fitted a statistical/ML model during this run · "
        "**Updated (policy version changed)** = persisted a new policy version (> v1) from delayed outcomes/feedback."
    )
    df = pd.DataFrame([
        {
            "Agent": c.name,
            "Registered": "Yes",
            "Acted in this run": "Yes" if _acted(c) else "No",
            "Selected (rule chose)": "Yes" if (c.name in selected_rule_agents) else "No",
            "Fitted (model trained)": "Yes" if (c.name in fitted_agents) else "No",
            "Updated (policy version changed)": "Yes" if (c.name in updated_agents) else "No",
            "Safety-deterministic": "Yes" if c.safety_deterministic else "",
            "Role": c.role,
        }
        for c in cards
    ])
    st.dataframe(df, width="stretch", hide_index=True, height=620)

with tab_code:
    st.subheader("Pick an agent and see the actual code it runs")
    agents = {type(a).__name__: a for a in registry.all()} if callable(getattr(registry, "all", None)) else {}
    if not agents:
        st.info("No agents found in the registry.")
    else:
        names = sorted(agents)
        default = names.index("PreferenceLearningAgent") if "PreferenceLearningAgent" in names else 0
        pick = st.selectbox("Agent", names, index=default)
        cls = type(agents[pick])
        try:
            st.caption(f"File: `{Path(inspect.getsourcefile(cls)).relative_to(ROOT)}`")
        except Exception:
            pass
        for meth, label in [("decide", "2 · decide() — how it chooses"),
                            ("reward", "4 · reward() — how it is scored on the real outcome"),
                            ("learn", "5 · learn() — how it updates its policy")]:
            fn = getattr(cls, meth, None)
            if fn is None:
                continue
            with st.expander(label, expanded=(meth == "decide")):
                try:
                    st.code(inspect.getsource(fn), language="python")
                except (OSError, TypeError):
                    st.write("Source not available.")

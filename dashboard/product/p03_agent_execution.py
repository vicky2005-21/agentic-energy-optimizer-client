import html
import json as _json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import product_ui as U
from src.agents_core.agents import build_extended_registry
from src.product import pipeline as P
from src.product import store
from src.utils import config as C

U.page("03", "Agent execution", "Agent execution",
       "What each agent did in a run: status, start and finish time, duration, inputs, outputs and errors. The "
       "orchestrator runs an agent only when everything it depends on succeeded.")

run = U.pick_run("exec_run")
steps = store.get_steps(run["run_id"])
st.markdown(U.monitor_html(steps.to_dict("records"), "Pipeline execution", run["run_id"]), unsafe_allow_html=True)

k = steps["status"].value_counts()
total = steps["seconds"].fillna(0).sum()
n_steps = max(len(steps), 1)
U.kpis([("Run status", run["status"].title(), run["status_detail"][:90] if run["status_detail"] else "",
         "good" if run["status"] == "COMPLETED" else ("warn" if run["status"] == "HOLD" else "bad")),
        ("Agents succeeded", f"{int(k.get('SUCCESS', 0) + k.get('REUSED', 0))}/{n_steps}", f"{int(k.get('SKIPPED', 0))} skipped · "
                                                                              f"{int(k.get('FAILED', 0))} failed · {int(k.get('BLOCKED', 0))} blocked"),
        ("Execution time", f"{total:.2f} s", "sum of agent durations"),
        ("Created", run["created_utc"].replace("T", " ")[:19], "UTC"),
        ("Source", run["source"], f"parent {run['parent_run_id']}" if run["parent_run_id"] else "new analysis")])

# ---- Plan history (Task 2 #2 — built strictly from stored candidates & events) -----------------
p_run = run.get("payload") or {}
cands = p_run.get("candidates") or []
if cands:
    st.subheader("Plan history (challenge → revise → recheck)")
    outcome_lbl = p_run.get("revision_outcome") or run["status"]
    rev_cfg = p_run.get("revision_config") or {}
    st.caption(
        f"Mode: agent_assisted · Criterion: ≥ {float(rev_cfg.get('min_scenario_pass_rate', 0.80)):.0%} stress scenarios pass · "
        f"Max rounds: {rev_cfg.get('max_rounds', 3)} · Candidates produced: {len(cands)} · Outcome: **{outcome_lbl}**"
    )
    if p_run.get("hold_reason"):
        st.markdown(
            f'<div class="warnbox"><b>HOLD — stopped without releasing for approval:</b> {html.escape(str(p_run["hold_reason"]))}</div>',
            unsafe_allow_html=True,
        )

    # KPI strip comparing P1 -> P2 (and P3 if present)
    kpi_items = []
    for c_item in cands:
        cid = c_item["candidate_id"]
        acc_c = c_item.get("accounting") or {}
        rv_c = c_item.get("risk_verdict") or {}
        sc_txt = f"{rv_c.get('passed_scenarios', 0)}/{rv_c.get('n_scenarios', 0)} scenarios" if rv_c else "no stress test"
        sav_txt = f"&#36;{acc_c['cost_savings_usd']:,.2f} ({acc_c['cost_savings_pct']:.1f}%)" if acc_c else "blocked"
        tone = "good" if c_item.get("status") == "READY_FOR_REVIEW" else ("warn" if c_item.get("status") == "HOLD" else "")
        kpi_items.append(
            (
                f"{cid} · {c_item.get('status', '-')}",
                f"{float(c_item.get('energy_moved_kwh', 0.0)):,.1f} kWh moved",
                f"Saving {sav_txt} · {sc_txt}",
                tone,
            )
        )
    U.kpis(kpi_items)

    # One chart: baseline, P1, P2 (and P3 if present), with changed hours highlighted
    base_load = (p_run.get("day") or {}).get("load")
    if base_load and any(c_item.get("hourly_x") for c_item in cands):
        hrs = [f"{h:02d}:00" for h in range(24)]
        fig_ph = go.Figure()
        fig_ph.add_trace(go.Bar(x=hrs, y=base_load, name="Baseline (forecast)", marker_color="#cbd5e1"))
        palette = [U.AMBER, U.BLUE, U.GREEN]
        for idx_c, c_item in enumerate(cands):
            hx = c_item.get("hourly_x")
            if not hx:
                continue
            fig_ph.add_trace(
                go.Scatter(
                    x=hrs,
                    y=hx,
                    mode="lines+markers",
                    name=f"{c_item['candidate_id']} ({c_item.get('status', '')})",
                    line=dict(color=palette[idx_c % len(palette)], width=3 if idx_c == len(cands) - 1 else 2, shape="hvh"),
                    marker=dict(size=6),
                )
            )
        # Highlight hours where P2 (or final candidate) differs from P1
        if len(cands) >= 2 and cands[0].get("hourly_x") and cands[-1].get("hourly_x"):
            x1 = np.asarray(cands[0]["hourly_x"], float)
            xf = np.asarray(cands[-1]["hourly_x"], float)
            changed = [h for h in range(24) if abs(xf[h] - x1[h]) > 0.1]
            for h in changed:
                fig_ph.add_vrect(x0=h - 0.45, x1=h + 0.45, fillcolor="rgba(37, 99, 235, 0.12)", line_width=0)
            if changed:
                st.caption("Shaded hours where revised plan differs from P1: " + ", ".join(f"{h:02d}:00" for h in changed))
        fig_ph.update_layout(title="Candidate schedule comparison (Baseline vs P1 → revised)", yaxis_title="kWh per hour")
        fig_ph = U.style(fig_ph, 380)
        fig_ph.update_layout(
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
            margin=dict(l=10, r=10, t=44, b=72),
        )
        st.plotly_chart(fig_ph, width="stretch")

    # Decision timeline built strictly from stored events (Ground rule 5)
    timeline = p_run.get("decision_timeline") or []
    if timeline:
        st.markdown("**Decision timeline (stored events)**")
        for ev in timeline:
            badge_type = ev.get("msg_type") or "INFORM"
            pill_cls = "WARN" if badge_type == "CRITIQUE" else ("FAIL" if badge_type == "REJECT" else ("SUCCESS" if badge_type == "ACCEPT" else "REUSED"))
            opts_str = ", ".join(ev.get("options") or []) or "-"
            told_str = ", ".join(ev.get("told") or []) or "-"
            saw_str = _json.dumps(ev.get("saw") or {})[:220]
            st.markdown(
                f'<div class="card"><div class="ph">{html.escape(str(ev.get("candidate_id", "")))} · '
                f'{html.escape(str(ev.get("agent", "")))} {U.pill(pill_cls, badge_type or "STEP")}</div>'
                f'<p><b>Choice:</b> <code>{html.escape(str(ev.get("choice", "-")))}</code> '
                f'(options: {html.escape(opts_str)}) · <b>Policy:</b> {html.escape(str(ev.get("policy_version", "v1")))}</p>'
                f'<p><b>Reason:</b> {html.escape(str(ev.get("reason", "-")))}</p>'
                f'<p><b>What changed:</b> {html.escape(str(ev.get("what_changed", "-")))}</p>'
                f'<p class="muted"><b>Saw:</b> <code>{html.escape(saw_str)}</code> · '
                f'<b>Told:</b> {html.escape(told_str)}</p></div>',
                unsafe_allow_html=True,
            )

left, right = st.columns([1.5, 1], gap="large")
with left:
    st.subheader("Execution timeline")
    t = steps[["step", "agent", "depends_on", "status", "started_utc", "finished_utc", "seconds"]].copy()
    for c in ("started_utc", "finished_utc"):
        t[c] = t[c].fillna("").str.replace("T", " ").str[11:23]
    t.columns = ["#", "Agent", "Depends on", "Status", "Started (UTC)", "Finished (UTC)", "Seconds"]
    st.dataframe(t, hide_index=True, width="stretch")
with right:
    st.subheader("Dependencies & message flow")
    cards_all = build_extended_registry().cards()
    color = {"SUCCESS": "#bbf7d0", "REUSED": "#c7d2fe", "FAILED": "#fecaca", "BLOCKED": "#fecaca", "SKIPPED": "#e5e7eb"}
    ran_names = set(steps["agent"].tolist())
    # Match canonical names too so registered-but-unused agents are greyed cleanly (Task 2 #6)
    ran_canonical = set()
    for s_nm in ran_names:
        base_nm = s_nm.split(" (P")[0]
        ran_canonical.add(base_nm)
    nodes_list = [
        f'"{r.agent}" [style="rounded,filled", fillcolor="{color.get(r.status, "#e5e7eb")}", color="#334155"];'
        for r in steps.itertuples()
    ]
    for c_reg in cards_all:
        if c_reg.name not in ran_canonical and c_reg.legacy_name not in ran_canonical:
            nodes_list.append(
                f'"{c_reg.name}" [style="rounded,filled,dashed", fillcolor="#f1f5f9", color="#cbd5e1", fontcolor="#94a3b8"];'
            )
    nodes = "\n".join(nodes_list)
    edges = "\n".join(f'"{d.strip()}" -> "{r.agent}";' for r in steps.itertuples() for d in str(r.depends_on).split(",") if d.strip())
    msgs_g = store.get_messages(run["run_id"])
    msg_edges = ""
    if not msgs_g.empty:
        seen_e = set()
        lines_m = []
        for m in msgs_g.itertuples():
            recs = _json.loads(m.receivers) if isinstance(m.receivers, str) else []
            for rec in recs[:1]:
                if rec != "*" and (m.sender, rec, m.type, m.round) not in seen_e:
                    seen_e.add((m.sender, rec, m.type, m.round))
                    ec = "#b45309" if m.type == "CRITIQUE" else ("#b91c1c" if m.type == "REJECT" else "#2563eb")
                    lines_m.append(f'"{m.sender}" -> "{rec}" [style=dashed, color="{ec}", label="{m.type} (R{m.round})", fontsize=8];')
        msg_edges = "\n".join(lines_m[:22])
    st.graphviz_chart(f'digraph {{ rankdir=TB; node [shape=box, style=rounded, fontname="Helvetica", fontsize=10]; '
                      f'edge [color="#94a3b8"]; {nodes} {edges} {msg_edges} }}', width="stretch")
    st.caption("Solid nodes = agents that ran in this run; dashed grey nodes = registered in codebase but unused in this run. "
               "Dashed arrows = live MessageBus messages & rounds.")

st.subheader("Registered agents & learning status")
cards = build_extended_registry().cards()
card_df = pd.DataFrame(
    [
        {
            "Agent": c.name,
            "Legacy step": c.legacy_name,
            "Learns now?": "Yes" if c.learns else ("Deterministic gate" if c.safety_deterministic else "No (Phase 3/4)"),
            "Uses memory": "Yes" if c.uses_memory else "No",
            "Reward definition": c.reward_spec,
        }
        for c in cards
    ]
)
st.dataframe(card_df, hide_index=True, width="stretch")

eps = store.get_episodes(run_id=run["run_id"])
if not eps.empty:
    with st.expander(f"Recorded agent episodes for {run['run_id']} ({len(eps)} episodes)", expanded=False):
        st.dataframe(
            eps[["agent", "policy_version", "confidence", "exploratory", "created_utc"]],
            hide_index=True,
            width="stretch",
        )

st.subheader("Agent inputs and outputs")
purpose_map = {a: p for a, _, p in P.AGENTS} | {c.name: c.role for c in cards} | {c.legacy_name: c.role for c in cards}
for r in steps.itertuples():
    with st.expander(f"{r.step}. {r.agent} · {r.status}"):
        st.markdown(f"**Purpose:** {purpose_map.get(r.agent, '-')}")
        st.markdown(f"**Depends on:** {r.depends_on or 'nothing'}")
        st.markdown(f"**Input:** {r.inputs or '-'}")
        st.markdown(f"**Output:** {r.outputs or '-'}")
        if r.error:
            st.error(r.error)

st.subheader("Run it again, or test failure handling")
st.markdown('<p class="muted">Both re-run the stored dataset with the same configuration and create a new run id. The '
            'fault-injection test makes one agent fail on purpose to show that no dependent agent runs on missing or old '
            'results.</p>', unsafe_allow_html=True)
hourly = store.load_dataset(run["dataset_hash"]) if run.get("dataset_hash") else None
if hourly is None:
    st.info("This run has no stored dataset (it failed before the data was accepted). Start a new analysis instead.")
    st.stop()
raw = hourly.reset_index().rename(columns={C.TARGET_COL: "load_kwh"})
mapping = {"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh",
           "price_col": "price" if "price" in raw and raw["price"].notna().all() else None, "price_unit": "USD per kWh",
           "carbon_col": "carbon" if "carbon" in raw and raw["carbon"].notna().all() else None}
cfg = run["payload"].get("config")
a, b = st.columns(2)
with a:
    if st.button("▶  Re-run this analysis (fresh run)", width="stretch"):
        res = U.execute(P.Request(raw=raw, mapping=mapping, dataset_name=run["dataset_name"], forecast_day=run["forecast_date"],
                                  shutdown=run["payload"].get("shutdown"), config=cfg))
        U.outcome(res)
with b:
    agent = st.selectbox("Agent to fail on purpose", [a for a, _, _ in P.AGENTS][:6], index=2)
    if st.button("⚠  Run fault-injection test", width="stretch"):
        res = U.execute(P.Request(raw=raw, mapping=mapping, dataset_name=run["dataset_name"], forecast_day=run["forecast_date"],
                                  shutdown=run["payload"].get("shutdown"), config=cfg, fail_agent=agent, source="fault-test"),
                        title="Fault-injection test")
        U.outcome(res)

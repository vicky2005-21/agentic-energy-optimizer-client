"""Agent Communication page — typed message sequence timeline & negotiation rounds (UI-2, AG-2.3)."""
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
from src.product import store

U.page(
    "13",
    "Agent communication",
    "Agent communication timeline",
    "Inspect every typed message (REQUEST, PROPOSAL, CRITIQUE, ACCEPT, REJECT, WARN, INFORM) exchanged "
    "over the MessageBus during a run, with negotiation rounds and safety vetoes highlighted (AG-2.3).",
)

run = U.pick_run("comm_run")
msgs = store.get_messages(run["run_id"])

if msgs.empty:
    st.info(
        f"Run `{run['run_id']}` was created before Phase 1 message-bus logging (or had no bus messages). "
        "Run a new analysis on **Overview** or **New analysis** to inspect a live message sequence."
    )
    st.stop()

# Parse receiver lists and candidate/event metadata cleanly
msgs["receivers_list"] = msgs["receivers"].map(lambda s: json.loads(s) if isinstance(s, str) else [])
msgs["receivers_str"] = msgs["receivers_list"].map(lambda lst: ", ".join(lst))
msgs["payload_dict"] = msgs["payload_json"].map(lambda s: json.loads(s) if isinstance(s, str) else {})
msgs["candidate_id"] = msgs["payload_dict"].map(lambda d: str(d.get("candidate_id") or ""))
msgs["event_id"] = msgs["payload_dict"].map(lambda d: str(d.get("event_id") or ""))
msgs["parent_event_id"] = msgs["payload_dict"].map(lambda d: str(d.get("parent_event_id") or ""))
msgs["is_negotiation"] = (msgs["round"] > 1) | msgs["type"].isin(["PROPOSAL", "CRITIQUE", "REJECT"])

U.kpis(
    [
        ("Run status", run["status"].title(), run["run_id"], "good" if run["status"] == "COMPLETED" else "bad"),
        ("Messages logged", f"{len(msgs)}", f"across {int(msgs['round'].max())} round(s)"),
        ("Negotiation / critiques", f"{int(msgs['is_negotiation'].sum())}", "PROPOSAL, CRITIQUE, REJECT, or round > 1"),
        ("Warnings / vetoes", f"{int(msgs['type'].isin(['WARN', 'REJECT']).sum())}", "WARN or REJECT messages",
         "warn" if msgs["type"].isin(["WARN", "REJECT"]).any() else "good"),
    ]
)

# ---- Filters -----------------------------------------------------------------------------------
f1, f2, f3 = st.columns(3)
sel_types = f1.multiselect("Message type", sorted(msgs["type"].unique()), default=[])
sel_senders = f2.multiselect("Sender", sorted(msgs["sender"].unique()), default=[])
sel_rounds = f3.multiselect("Round", sorted(msgs["round"].unique().tolist()), default=[])

view = msgs.copy()
if sel_types:
    view = view[view["type"].isin(sel_types)]
if sel_senders:
    view = view[view["sender"].isin(sel_senders)]
if sel_rounds:
    view = view[view["round"].isin(sel_rounds)]

# ---- Sequence Diagram (Plotly) -----------------------------------------------------------------
st.subheader("1 · Message sequence diagram")
if view.empty:
    st.info("No messages match the current filters.")
else:
    participants: list[str] = []
    for r in view.itertuples():
        if r.sender not in participants:
            participants.append(r.sender)
        for rec in r.receivers_list:
            if rec != "*" and rec not in participants:
                participants.append(rec)
    x_pos = {name: idx for idx, name in enumerate(participants)}

    type_color = {
        "INFORM": U.BLUE,
        "PROPOSAL": "#7c3aed",
        "CRITIQUE": U.AMBER,
        "ACCEPT": U.GREEN,
        "REJECT": U.RED,
        "WARN": "#ea580c",
        "REQUEST": "#0f766e",
    }

    fig = go.Figure()
    # Lifelines
    max_seq = int(view["seq"].max()) + 1
    for name, xi in x_pos.items():
        fig.add_trace(
            go.Scatter(
                x=[xi, xi],
                y=[0, max_seq],
                mode="lines",
                line=dict(color="#e2e8f0", width=1.5, dash="dot"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Arrows per message
    shown_types: set[str] = set()
    for r in view.itertuples():
        xs = x_pos.get(r.sender, 0)
        targets = [t for t in r.receivers_list if t in x_pos] or [r.sender]
        col = type_color.get(r.type, U.BLUE)
        width = 3.2 if r.is_negotiation else 2.0
        for t in targets[:2]:
            xt = x_pos[t]
            show_leg = r.type not in shown_types
            shown_types.add(r.type)
            fig.add_trace(
                go.Scatter(
                    x=[xs, xt],
                    y=[r.seq, r.seq],
                    mode="lines+markers",
                    name=r.type,
                    legendgroup=r.type,
                    showlegend=show_leg,
                    line=dict(color=col, width=width),
                    marker=dict(size=[6, 10], symbol=["circle", "triangle-right" if xt >= xs else "triangle-left"]),
                    hovertemplate=(
                        f"<b>#{r.seq} [R{r.round}] {r.type}</b><br>"
                        f"{html.escape(r.sender)} -> {html.escape(t)}<br>"
                        f"{html.escape(str(r.payload_json)[:180])}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title=f"Message sequence · {run['run_id']}",
        xaxis=dict(tickmode="array", tickvals=list(x_pos.values()), ticktext=list(x_pos.keys()), tickangle=-25),
        yaxis=dict(title="Sequence #", autorange="reversed"),
    )
    st.plotly_chart(U.style(fig, max(360, 26 * len(view) + 120)), width="stretch")

# ---- Critique -> Response Linkage & Grouping by Candidate/Round (Task 2 #5) --------------------
critiques_df = view[view["type"] == "CRITIQUE"]
if not critiques_df.empty:
    st.subheader("2 · Critique → revision linkage")
    for cr in critiques_df.itertuples():
        ev_id = cr.event_id
        pd_cr = cr.payload_dict
        replies = msgs[msgs["parent_event_id"] == ev_id] if ev_id else pd.DataFrame()
        reply_html = ""
        if not replies.empty:
            for rep in replies.itertuples():
                rp_d = rep.payload_dict
                reply_html += (
                    f"<p><b>→ Reply ({html.escape(rep.type)} · {html.escape(rep.candidate_id or f'R{rep.round}')}) by "
                    f"{html.escape(rep.sender)}:</b> choice=<code>{html.escape(str(rp_d.get('receiver_response', '-')))}</code> · "
                    f"{html.escape(str(rp_d.get('evidence_summary', ''))[:240])}</p>"
                )
        else:
            reply_html = '<p class="muted">No revision reply (stopped at max rounds or HOLD).</p>'
        st.markdown(
            f'<div class="card"><div class="ph">CRITIQUE on {html.escape(cr.candidate_id or f"Round {cr.round}")} '
            f'by {html.escape(cr.sender)} {U.pill("WARN", f"Round {cr.round}")}</div>'
            f'<p>{html.escape(str(pd_cr.get("evidence_summary", "")))}</p>'
            f'<p class="muted">Suggested restriction: <code>{html.escape(json.dumps(pd_cr.get("suggested_restriction")))}</code> · '
            f'Event: <code>{html.escape(ev_id or cr.msg_id)}</code></p>{reply_html}</div>',
            unsafe_allow_html=True,
        )

has_cands = view["candidate_id"].astype(bool).any()
if has_cands:
    st.subheader("3 · Messages grouped by candidate & round")
    for (rd, cid), grp in view.groupby(["round", "candidate_id"], sort=True):
        lbl_cid = cid if cid else "Setup / Finalize"
        with st.expander(f"Round {rd} · {lbl_cid} ({len(grp)} message(s))", expanded=bool(cid)):
            gt = grp[["seq", "type", "sender", "receivers_str", "event_id", "parent_event_id", "payload_json"]].copy()
            gt.columns = ["#", "Type", "Sender", "Receivers", "Event ID", "Reply-to", "Payload"]
            st.dataframe(gt, hide_index=True, width="stretch")

# ---- Full Message Table & Payload Inspector ----------------------------------------------------
st.subheader("Full message log")
tbl = view[["seq", "round", "candidate_id", "type", "sender", "receivers_str", "payload_json", "created_utc"]].copy()
tbl["created_utc"] = tbl["created_utc"].str.replace("T", " ").str[11:23]
tbl.columns = ["#", "Round", "Candidate", "Type", "Sender", "Receivers", "Payload", "Time (UTC)"]
st.dataframe(tbl, hide_index=True, width="stretch", height=360)

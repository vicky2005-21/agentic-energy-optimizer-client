"""Shared look and building blocks for the eight product pages."""
from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.product import pipeline as P  # noqa: E402
from src.product import store  # noqa: E402
from src.utils import config as C  # noqa: E402

INK, MUTED, LINE, BG = "#13233a", "#5b6b80", "#dbe2ea", "#f5f7fa"
BLUE, GREEN, AMBER, RED, GREY = "#2563eb", "#15803d", "#b45309", "#b91c1c", "#94a3b8"
PANEL, PANEL2 = "#1d232b", "#262d36"

SAMPLES = {
    "Steel plant (South Korea, 2018) · main study": "steel_plant_2018.csv",
    "Cement plant 1 (South Korea, 2019)": "korea_factories_2019/Cement_1.csv",
    "Cement plant 2 (South Korea, 2019)": "korea_factories_2019/Cement_2.csv",
    "Forging plant 1 (South Korea, 2019)": "korea_factories_2019/Forge_1.csv",
    "Forging plant 2 (South Korea, 2019)": "korea_factories_2019/Forge_2.csv",
    "Metal plant 1 (South Korea, 2019)": "korea_factories_2019/Metal_1.csv",
    "Metal plant 2 (South Korea, 2019)": "korea_factories_2019/Metal_2.csv",
    "Metal plant 3 (South Korea, 2019)": "korea_factories_2019/Metal_3.csv",
    "Paper mill (South Korea, 2019)": "korea_factories_2019/Paper.csv",
    "Steel plant 1 (South Korea, 2019)": "korea_factories_2019/Steel_1.csv",
    "Steel plant 2 (South Korea, 2019)": "korea_factories_2019/Steel_2.csv",
}
SAMPLE_MAPPING = {"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp {{ font-family: Inter, system-ui, -apple-system, Segoe UI, sans-serif; background: {BG}; }}
h1, h2, h3, h4 {{ font-family: Inter, system-ui, sans-serif !important; color: {INK}; letter-spacing: -0.015em; }}
h1 {{ font-size: 1.9rem !important; font-weight: 700 !important; margin: 0 0 .2rem 0 !important; }}
h2 {{ font-size: 1.25rem !important; font-weight: 650 !important; margin-top: 1.4rem !important; }}
h3 {{ font-size: 1.05rem !important; font-weight: 650 !important; }}
.block-container {{ max-width: 1240px; padding-top: 1.8rem; padding-bottom: 4rem; }}
#MainMenu, footer {{ visibility: hidden; }}
.eyebrow {{ font-size: .72rem; font-weight: 700; letter-spacing: .09em; color: #0f766e; text-transform: uppercase; margin-bottom: .25rem; }}
.eyebrow span {{ color: {MUTED}; }}
.lead {{ color: {MUTED}; font-size: .98rem; max-width: 80ch; margin: .1rem 0 1rem 0; line-height: 1.5; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .75rem; margin: .6rem 0 1.1rem 0; }}
.kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: .85rem 1rem; }}
.kpi .l {{ font-size: .76rem; color: {MUTED}; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
.kpi .v {{ font-size: 1.65rem; font-weight: 700; color: {INK}; margin-top: .2rem; font-variant-numeric: tabular-nums; line-height: 1.15; }}
.kpi .n {{ font-size: .8rem; color: {MUTED}; margin-top: .15rem; }}
.kpi .v.good {{ color: {GREEN}; }} .kpi .v.bad {{ color: {RED}; }} .kpi .v.warn {{ color: {AMBER}; }}
.panel {{ background: {PANEL}; color: #e5e9f0; border-radius: 14px; padding: 1rem 1.15rem; margin: .5rem 0 1rem 0; }}
.ph {{ font-weight: 650; font-size: 1.02rem; margin: 0 0 .45rem 0; display: flex; justify-content: space-between; align-items: center; gap: 1rem; }}
.panel .ph {{ color: #fff; }} .card .ph {{ color: {INK}; }} .blocked .ph {{ color: #f87171; }}
.panel .row {{ display: flex; align-items: center; gap: .75rem; padding: .48rem 0; border-top: 1px solid #333b46; }}
.panel .row:first-of-type {{ border-top: none; }}
.panel .ic {{ width: 1.2rem; text-align: center; font-weight: 700; }}
.panel .tx {{ flex: 1; min-width: 0; }}
.panel .tx b {{ color: #fff; font-weight: 600; font-size: .92rem; }}
.panel .tx div {{ color: #aab4c3; font-size: .8rem; line-height: 1.3; overflow-wrap: anywhere; }}
.panel .meta {{ color: #8d98a8; font-size: .76rem; white-space: nowrap; }}
.panel .bar {{ height: 8px; background: #333b46; border-radius: 6px; margin-top: .55rem; overflow: hidden; }}
.panel .bar div {{ height: 100%; background: #22c55e; }}
.panel .foot {{ color: #8d98a8; font-size: .78rem; margin-top: .6rem; display: flex; justify-content: space-between; }}
.pill {{ display: inline-block; padding: .14rem .55rem; border-radius: 999px; font-size: .72rem; font-weight: 600; white-space: nowrap; }}
.pill.SUCCESS, .pill.PASS, .pill.COMPLETED, .pill.APPROVED, .pill.OPTIMAL {{ background: #dcfce7; color: #166534; }}
.pill.REUSED {{ background: #e0e7ff; color: #3730a3; }}
.pill.RUNNING {{ background: #dbeafe; color: #1d4ed8; }}
.pill.PENDING, .pill.NA, .pill.NOT_RELEASED {{ background: #e5e7eb; color: #374151; }}
.pill.SKIPPED {{ background: #f1f5f9; color: #475569; }}
.pill.WARN, .pill.AWAITING_REVIEW, .pill.REVISION_REQUESTED, .pill.HOLD, .pill.SUPERSEDED {{ background: #fef3c7; color: #92400e; }}
.pill.FAIL, .pill.FAILED, .pill.BLOCKED, .pill.REJECTED {{ background: #fee2e2; color: #991b1b; }}
.panel .pill.SUCCESS, .panel .pill.PASS {{ background: #14532d; color: #bbf7d0; }}
.panel .pill.RUNNING {{ background: #1e3a8a; color: #bfdbfe; }}
.panel .pill.PENDING, .panel .pill.SKIPPED {{ background: #374151; color: #d1d5db; }}
.panel .pill.FAILED, .panel .pill.BLOCKED, .panel .pill.FAIL {{ background: #7f1d1d; color: #fecaca; }}
.panel .pill.REUSED {{ background: #312e81; color: #c7d2fe; }}
.card {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: 1rem 1.15rem; margin: .4rem 0 .9rem 0; }}
.card p {{ margin: .2rem 0; color: {MUTED}; font-size: .9rem; line-height: 1.45; }}
.blocked {{ background: #2a1215; border: 1px solid #7f1d1d; color: #fecaca; border-radius: 14px; padding: 1rem 1.15rem; margin: .5rem 0 1rem 0; }}
.blocked p {{ margin: .25rem 0; font-size: .9rem; }}
.okbox {{ background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; border-radius: 12px; padding: .75rem 1rem; margin: .5rem 0 1rem 0; font-size: .92rem; }}
.warnbox {{ background: #fffbeb; border: 1px solid #fde68a; color: #78350f; border-radius: 12px; padding: .75rem 1rem; margin: .5rem 0 1rem 0; font-size: .9rem; }}
.runstrip {{ display: flex; flex-wrap: wrap; align-items: center; gap: .6rem 1.1rem; background: #fff; border: 1px solid {LINE}; border-left: 4px solid {BLUE}; border-radius: 10px; padding: .5rem .9rem; margin: .15rem 0 .85rem 0; font-size: .82rem; color: {INK}; }}
.runstrip .rs-k {{ color: {MUTED}; font-weight: 600; text-transform: uppercase; font-size: .7rem; letter-spacing: .04em; margin-right: .25rem; }}
.muted {{ color: {MUTED}; font-size: .85rem; }}
[data-testid="stSidebar"] .brand {{ font-size: 1.12rem; font-weight: 700; color: #fff; margin: .2rem 0 .1rem 0; line-height: 1.25; }}
[data-testid="stSidebar"] .brandsub {{ font-size: .78rem; color: #aebbd0; margin-bottom: .9rem; }}
div[data-testid="stMetric"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 12px; padding: .6rem .9rem; }}
</style>
"""


def page(num: str, section: str, title: str, lead: str) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="eyebrow">Energy Scheduling Assistant <span>/ {num} / {section}</span></div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="lead">{lead}</p>', unsafe_allow_html=True)


def kpis(items: list[tuple]) -> None:
    """items: (label, value, note, tone) with tone in '', good, bad, warn."""
    def esc(x):   # a pair of '$' would otherwise be rendered as a formula
        return str(x).replace("$", "&#36;")
    cells = "".join(f'<div class="kpi"><div class="l">{html.escape(l)}</div><div class="v {t}">{esc(v)}</div>'
                    f'<div class="n">{esc(n)}</div></div>' for l, v, n, t in [(*i, "", "")[:4] for i in items])
    st.markdown(f'<div class="kpis">{cells}</div>', unsafe_allow_html=True)


def pill(status: str, text: str | None = None) -> str:
    cls = str(status).replace("/", "").replace(" ", "_")
    return f'<span class="pill {cls}">{html.escape(text or str(status).replace("_", " ").title())}</span>'


ICON = {"SUCCESS": ("✓", "#22c55e"), "REUSED": ("↺", "#a5b4fc"), "RUNNING": ("◉", "#60a5fa"), "PENDING": ("○", "#6b7280"),
        "SKIPPED": ("–", "#6b7280"), "FAILED": ("✕", "#f87171"), "BLOCKED": ("■", "#f87171")}


def monitor_html(steps: list[dict], title: str = "Pipeline execution monitor", run_id: str | None = None) -> str:
    rows = []
    for s in steps:
        ic, col = ICON.get(s["status"], ("○", "#6b7280"))
        sub = s.get("error") or s.get("outputs") or ("Waiting for dependency" if s["status"] == "PENDING" else "")
        sub = html.escape(str(sub))[:260]
        meta = f'{s["seconds"]:.2f} s' if s.get("seconds") is not None else ""
        rows.append(f'<div class="row"><div class="ic" style="color:{col}">{ic}</div><div class="tx"><b>{html.escape(s["agent"])}</b>'
                    f'<div>{sub}</div></div><div class="meta">{meta}</div>{pill(s["status"])}</div>')
    done = sum(s["status"] not in ("PENDING", "RUNNING") for s in steps)
    pct = done / max(len(steps), 1) * 100
    head = f'{html.escape(title)}<span class="meta">{html.escape(run_id or "")}</span>'
    return (f'<div class="panel"><div class="ph">{head}</div>{"".join(rows)}<div class="foot"><span>Execution progress</span>'
            f'<span>{done}/{len(steps)}</span></div><div class="bar"><div style="width:{pct:.0f}%"></div></div></div>')


def execute(req: P.Request, title: str = "Pipeline execution monitor") -> dict:
    """Run the orchestrator and show every agent's real status while it runs."""
    box = st.empty()
    box.markdown(monitor_html([{"agent": a, "status": "PENDING", "seconds": None} for a, _, _ in P.AGENTS], title), unsafe_allow_html=True)
    res = P.run(req, on_update=lambda steps: box.markdown(monitor_html(steps, title), unsafe_allow_html=True))
    box.markdown(monitor_html(res["steps"], title, res["run_id"]), unsafe_allow_html=True)
    st.session_state["run_id"] = res["run_id"]
    return res


def execute_revision(parent_id: str, cfg: dict, source: str, title: str) -> dict:
    box = st.empty()
    res = P.revise(parent_id, cfg, on_update=lambda steps: box.markdown(monitor_html(steps, title), unsafe_allow_html=True),
                   source=source)
    box.markdown(monitor_html(res["steps"], title, res["run_id"]), unsafe_allow_html=True)
    st.session_state["run_id"] = res["run_id"]
    return res


def outcome(res: dict) -> None:
    if res["status"] == "COMPLETED":
        run = store.get_run(res["run_id"])
        a = run["payload"]["accounting"]
        st.markdown(f'<div class="okbox"><b>Recommendation ready for review</b> · run {res["run_id"]} · cost '
                    f'{a["cost_savings_pct"]:.1f}% lower, CO2 {a["co2_reduction_pct"]:.1f}% lower, all limits passed.</div>',
                    unsafe_allow_html=True)
    elif res["status"] == "HOLD":
        st.markdown(f'<div class="warnbox"><b>Run placed on HOLD (not eligible for approval)</b> · run {res["run_id"]}<br>'
                    f'{html.escape(res["detail"])}</div>', unsafe_allow_html=True)
    elif res["status"] == "BLOCKED":
        st.markdown(f'<div class="blocked"><div class="ph">Recommendation blocked</div><p>{html.escape(res["detail"])}</p>'
                    '<p>No schedule is released for approval until the configuration is corrected.</p></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="blocked"><div class="ph">Run failed</div><p>{html.escape(res["detail"])}</p>'
                    '<p>Agents that depend on the failed one were not run, so no stale result is shown.</p></div>', unsafe_allow_html=True)


def run_label(r) -> str:
    return f"{r['run_id']} · {r['dataset_name']} · {r['forecast_date']} · {r['status'].lower()}"


def run_context_strip(run: dict | None = None, experiment_id: str | None = None) -> None:
    """Persistent header strip showing active run, mode, candidate, outcome, and data source (B1)."""
    if run is None:
        cur_id = st.session_state.get("run_id")
        if cur_id:
            run = store.get_run(cur_id)
        if run is None:
            latest_df = store.list_runs(1)
            if not latest_df.empty:
                run = store.get_run(latest_df.iloc[0]["run_id"])
                if run is not None:
                    st.session_state["run_id"] = run["run_id"]
    if run is None:
        if experiment_id:
            st.markdown(
                f'<div class="runstrip"><span><span class="rs-k">Active run</span>none yet</span>'
                f'<span>{pill("REUSED", f"Experiment: {experiment_id}")}</span></div>',
                unsafe_allow_html=True,
            )
        return
    p = run.get("payload") or {}
    is_assisted = (p.get("mode") == "agent_assisted") or bool(p.get("candidates"))
    mode_txt = "Agent-assisted" if is_assisted else "Standard"
    cand_txt = str(p.get("active_candidate_id") or ("P1" if is_assisted else "—"))
    outcome = str(p.get("revision_outcome") or run.get("status") or "-")
    out_cls = "SUCCESS" if outcome in ("READY_FOR_REVIEW", "COMPLETED") else ("HOLD" if outcome == "HOLD" else "FAIL")
    ds_txt = f"{run.get('dataset_name') or '-'} · {run.get('forecast_date') or '-'}"
    exp_html = (
        f'<span>{pill("REUSED", f"Experiment view: {experiment_id} (separate from run)")}</span>'
        if experiment_id
        else ""
    )
    st.markdown(
        f'<div class="runstrip">'
        f'<span><span class="rs-k">Run</span><code>{html.escape(str(run["run_id"]))}</code></span>'
        f'<span><span class="rs-k">Mode</span>{pill("REUSED" if is_assisted else "PENDING", mode_txt)}</span>'
        f'<span><span class="rs-k">Candidate</span><b>{html.escape(cand_txt)}</b></span>'
        f'<span><span class="rs-k">Outcome</span>{pill(out_cls, outcome)}</span>'
        f'<span><span class="rs-k">Data</span>{html.escape(ds_txt)}</span>'
        f'{exp_html}</div>',
        unsafe_allow_html=True,
    )


def pick_run(key: str, only: tuple | None = None, help_text: str | None = None):
    """Select a stored run; defaults to the session's current run and renders the persistent header strip."""
    runs = store.list_runs()
    if only:
        runs = runs[runs.status.isin(only)] if not runs.empty else runs
    if runs.empty:
        st.info("No analysis yet. Start one on **New analysis** (or use Quick start on **Overview**).")
        st.page_link("product/p02_new_analysis.py", label="Go to New analysis", icon=":material/play_arrow:")
        st.stop()
    ids = runs["run_id"].tolist()
    cur = st.session_state.get("run_id")
    idx = ids.index(cur) if cur in ids else 0
    labels = {r.run_id: run_label(r._asdict()) for r in runs.itertuples()}
    rid = st.selectbox("Analysis run", ids, index=idx, format_func=lambda i: labels[i], key=key, help=help_text)
    st.session_state["run_id"] = rid
    run = store.get_run(rid)
    run_context_strip(run)
    return run


def style(fig: go.Figure, h: int = 360, legend: bool = True) -> go.Figure:
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=44, b=10),
                      font=dict(family="Inter, system-ui, sans-serif", size=12.5, color=INK),
                      title=dict(font=dict(size=14.5)), hovermode="x unified", showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff")
    fig.update_xaxes(gridcolor="#eef2f6", linecolor=LINE)
    fig.update_yaxes(gridcolor="#eef2f6", linecolor=LINE)
    return fig


def schedule_chart(base, opt, price=None, title="Original and optimized schedule", h=380, extra=None) -> go.Figure:
    hours = list(range(24))
    labels = [f"{x:02d}:00" for x in hours]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=base, name="Original load", marker_color="#cbd5e1"))
    fig.add_trace(go.Scatter(x=labels, y=opt, name="Optimized load", mode="lines+markers", line=dict(color=BLUE, width=3, shape="hvh"),
                             marker=dict(size=5)))
    for name, y, color in (extra or []):
        fig.add_trace(go.Scatter(x=labels, y=y, name=name, mode="lines", line=dict(color=color, width=2, dash="dot", shape="hvh")))
    if price is not None:
        fig.add_trace(go.Scatter(x=labels, y=np.asarray(price) * 100, name="Price (¢/kWh)", yaxis="y2",
                                 line=dict(color=AMBER, width=1.6, dash="dash")))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="¢ per kWh", showgrid=False))
    fig.update_layout(title=title, yaxis_title="kWh per hour", barmode="overlay")
    return style(fig, h)


def checks_panel(ck: pd.DataFrame, title="Operating constraint validation") -> str:
    rows = []
    applied = ck[ck.status != "N/A"]
    for r in ck.to_dict("records"):
        st_ = r["status"]
        ic, col = (("✓", "#22c55e") if st_ == "PASS" else ("✕", "#f87171") if st_ == "FAIL" else ("–", "#6b7280"))
        name = str(r["constraint"]).replace("_", " ").capitalize()
        detail = r.get("rule") or ""
        if r.get("detail"):
            detail = r["detail"]
        if st_ != "N/A" and r.get("limit") is not None and not pd.isna(r.get("limit")):
            detail += f" · limit {r['limit']:,.1f}, observed {r['observed']:,.1f}, margin {r['margin']:,.2f}"
        elif st_ == "N/A":
            detail += " · not applicable in this configuration"
        rows.append(f'<div class="row"><div class="ic" style="color:{col}">{ic}</div><div class="tx"><b>{html.escape(name)}</b>'
                    f'<div>{html.escape(detail)}</div></div>{pill("NA" if st_ == "N/A" else st_, "N/A" if st_ == "N/A" else st_)}</div>')
    n_pass = int((applied.status == "PASS").sum())
    verdict = f'{n_pass}/{len(applied)} passed'
    color = "#22c55e" if n_pass == len(applied) else "#f87171"
    return (f'<div class="panel"><div class="ph">{html.escape(title)}<span style="color:{color};font-size:.9rem">{verdict}</span></div>'
            f'{"".join(rows)}</div>')


def sidebar_brand() -> None:
    with st.sidebar:
        st.markdown('<div class="brand">⚡ Energy Scheduling Assistant</div>'
                    '<div class="brandsub">AI decision support for industrial energy: forecast, schedule, validate, approve</div>',
                    unsafe_allow_html=True)

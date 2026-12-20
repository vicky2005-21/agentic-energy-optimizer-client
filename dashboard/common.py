"""Shared look, loaders and chart helpers for every dashboard page.

Rules baked in here (from the PRD):
  * every number comes from a file produced by an agent - pages never invent data
  * a missing file shows a plain instruction instead of crashing
  * one palette, one readout style, one chart style across all eight pages
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.utils import config as C  # noqa: E402

INK, PAPER, STEEL, RULE = "#13233a", "#f6f7f9", "#66758a", "#d5dbe3"
BASE, OPT, CARBON = "#9aa6b5", "#1f4e9c", "#b5701a"
PASS, FAIL = "#1f7a4d", "#b3261e"
FONT = "IBM Plex Sans, system-ui, -apple-system, Segoe UI, sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');
.stApp {{ font-family: {FONT}; }}
h1, h2, h3 {{ font-family: 'Source Serif 4', Georgia, serif !important; color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-size: 2.1rem !important; font-weight: 600 !important; margin-bottom: .1rem; }}
h2 {{ font-size: 1.35rem !important; font-weight: 600 !important; margin-top: 1.6rem; }}
h3 {{ font-size: 1.1rem !important; font-weight: 600 !important; }}
.block-container {{ max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }}
#MainMenu, footer {{ visibility: hidden; }}
.purpose {{ color: {STEEL}; max-width: 64ch; margin: .1rem 0 .6rem 0; font-size: 1.02rem; line-height: 1.5; }}
.readout {{ display: flex; flex-wrap: wrap; border-top: 2px solid {INK}; border-bottom: 1px solid {RULE}; margin: 1rem 0 1.5rem 0; background: #fff; }}
.readout .cell {{ flex: 1 1 150px; padding: .9rem 1rem .8rem 1rem; border-right: 1px solid {RULE}; }}
.readout .cell:last-child {{ border-right: none; }}
.readout .v {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 1.85rem; font-weight: 600; color: {INK};
               line-height: 1.1; font-variant-numeric: lining-nums tabular-nums; }}
.readout .l {{ font-size: .86rem; color: {INK}; margin-top: .3rem; font-weight: 500; }}
.readout .n {{ font-size: .78rem; color: {STEEL}; margin-top: .1rem; line-height: 1.35; }}
.banner {{ border-left: 5px solid {STEEL}; background: #fff; padding: .8rem 1.1rem; margin: .6rem 0 1rem 0; border-top: 1px solid {RULE};
           border-right: 1px solid {RULE}; border-bottom: 1px solid {RULE}; }}
.banner.pass {{ border-left-color: {PASS}; }} .banner.fail {{ border-left-color: {FAIL}; }}
.banner .t {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 1.25rem; font-weight: 600; }}
.banner.pass .t {{ color: {PASS}; }} .banner.fail .t {{ color: {FAIL}; }}
.banner .d {{ color: {STEEL}; font-size: .9rem; margin-top: .15rem; }}
.src {{ font-size: .78rem; color: {STEEL}; margin: .25rem 0 1.2rem 0; }}
.note {{ background: #fff; border: 1px solid {RULE}; border-left: 4px solid {CARBON}; padding: .7rem 1rem; font-size: .92rem;
         color: {INK}; margin: .8rem 0; max-width: 90ch; line-height: 1.5; }}
.flow {{ display: flex; flex-wrap: wrap; gap: 0; margin: .6rem 0 1.4rem 0; }}
.flow .step {{ flex: 1 1 100px; padding: .55rem .6rem .55rem .7rem; border-top: 3px solid {OPT}; background: #fff; border-right: 1px solid {RULE};
               font-size: .84rem; line-height: 1.25; }}
.flow .step b {{ display: block; font-weight: 600; color: {INK}; }}
.flow .step span {{ color: {STEEL}; font-size: .76rem; }}
[data-testid="stSidebar"] .brand {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 1.25rem; font-weight: 600; line-height: 1.2; color: #fff; margin: .2rem 0 .15rem 0; }}
[data-testid="stSidebar"] .brandsub {{ font-size: .8rem; color: #aebbd0; margin-bottom: 1rem; }}
:focus-visible {{ outline: 2px solid {OPT}; outline-offset: 2px; }}
</style>
"""


# --------------------------------------------------------------------------- #
# page furniture                                                               #
# --------------------------------------------------------------------------- #
def setup() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, purpose: str) -> None:
    setup()
    st.title(title)
    st.markdown(f'<p class="purpose">{purpose}</p>', unsafe_allow_html=True)


def readout(items: list[tuple]) -> None:
    """items: (label, value, note). One ruled strip instead of separate cards."""
    cells = "".join(
        f'<div class="cell"><div class="v">{v}</div><div class="l">{l}</div>'
        + (f'<div class="n">{n}</div>' if n else "") + "</div>"
        for l, v, n in [(i[0], i[1], i[2] if len(i) > 2 else "") for i in items])
    st.markdown(f'<div class="readout">{cells}</div>', unsafe_allow_html=True)


def banner(ok: bool, title: str, detail: str) -> None:
    st.markdown(f'<div class="banner {"pass" if ok else "fail"}"><div class="t">{title}</div>'
                f'<div class="d">{detail}</div></div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def source(*paths) -> None:
    rel = []
    for p in paths:
        try:
            rel.append(str(Path(p).relative_to(C.ROOT)))
        except ValueError:
            rel.append(str(p))
    st.markdown(f'<div class="src">Data: {", ".join(rel)}</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# loading                                                                      #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float, parse_dates: tuple) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=list(parse_dates) or False)


def load_csv(path: Path, parse_dates: tuple = ()) -> pd.DataFrame:
    return _read_csv(str(path), Path(path).stat().st_mtime, tuple(parse_dates))


def require(path: Path, stage: str, parse_dates: tuple = ()) -> pd.DataFrame:
    """Load a CSV or stop the page with a plain instruction if it does not exist yet."""
    if not Path(path).exists():
        st.warning(f"{Path(path).name} has not been generated yet. Run `{stage}` first, then reload this page.")
        st.stop()
    return load_csv(path, parse_dates)


def load_json(path: Path) -> dict:
    import json
    if not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text())


def audit_log() -> pd.DataFrame:
    df = require(C.AUDIT_LOG_FILE, "python run_pipeline.py")
    return df.sort_values("timestamp_utc", ascending=False).reset_index(drop=True)


def run_label(r) -> str:
    return f"{r['run_id']}  |  {r['date_optimized']}  |  {r['trigger']}"


def pick_run(log: pd.DataFrame, key: str):
    """Select an audit run (default: latest). Returns the audit-log row as a Series."""
    labels = [run_label(r) for _, r in log.iterrows()]
    choice = st.selectbox("Audit run", labels, key=key, help="Every run is logged; pick one to inspect.")
    return log.iloc[labels.index(choice)]


# --------------------------------------------------------------------------- #
# formatting                                                                   #
# --------------------------------------------------------------------------- #
def usd(v, d=0): return f"${v:,.{d}f}"
def pct(v, d=1): return f"{v:.{d}f}%"
def num(v, d=0): return f"{v:,.{d}f}"


# --------------------------------------------------------------------------- #
# charts                                                                       #
# --------------------------------------------------------------------------- #
def style(fig: go.Figure, height: int = 330, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=72, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=INK), hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
        title=dict(font=dict(size=14, family="Source Serif 4, Georgia, serif"), x=0, xanchor="left", y=0.97, yanchor="top"))
    fig.update_xaxes(automargin=True, showgrid=False, linecolor=RULE, tickcolor=RULE, zeroline=False)
    fig.update_yaxes(gridcolor="#e8ecf1", linecolor="rgba(0,0,0,0)", zeroline=False)
    return fig


def line_chart(df, x, ys: dict, title: str, yname: str = "", height: int = 330) -> go.Figure:
    fig = go.Figure()
    for col, (label, color) in ys.items():
        fig.add_trace(go.Scatter(x=df[x], y=df[col], name=label, mode="lines", line=dict(color=color, width=1.6)))
    fig.update_layout(title=title, yaxis_title=yname)
    return style(fig, height)


def bar_chart(x, y, title: str, color: str = OPT, yname: str = "", height: int = 300, names=None) -> go.Figure:
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=color, name=names or ""))
    fig.update_layout(title=title, yaxis_title=yname, hovermode="closest")
    return style(fig, height, legend=False)


def schedule_figure(s: pd.DataFrame, height: int = 520) -> go.Figure:
    """Baseline vs optimized load with price and carbon strips underneath.
    Dark strip cells = expensive / dirty hours: the optimizer should leave them."""
    hours = pd.to_datetime(s["timestamp"]).dt.hour.values
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=[0.76, 0.12, 0.12])
    fig.add_trace(go.Scatter(x=hours, y=s["baseline_kwh"], name="Baseline", mode="lines",
                             line=dict(color=BASE, width=2.2, shape="hvh"), hovertemplate="%{y:,.0f} kWh"), 1, 1)
    fig.add_trace(go.Scatter(x=hours, y=s["optimized_kwh"], name="Optimized", mode="lines",
                             line=dict(color=OPT, width=3, shape="hvh"), hovertemplate="%{y:,.0f} kWh"), 1, 1)
    p, c = s["price_usd_kwh"].values, s["carbon_gco2_kwh"].values
    fig.add_trace(go.Heatmap(x=hours, y=["Price"], z=[p], colorscale=[[0, "#f1f4f9"], [1, INK]], showscale=False,
                             xgap=2, hovertemplate="%{x}:00  $%{z:.3f}/kWh<extra>Price</extra>"), 2, 1)
    fig.add_trace(go.Heatmap(x=hours, y=["Carbon"], z=[c], colorscale=[[0, "#fbf3e6"], [1, CARBON]], showscale=False,
                             xgap=2, hovertemplate="%{x}:00  %{z:.0f} g/kWh<extra>Carbon</extra>"), 3, 1)
    fig.update_yaxes(title_text="kWh per hour", row=1, col=1)
    fig.update_yaxes(showgrid=False, row=2, col=1); fig.update_yaxes(showgrid=False, row=3, col=1)
    fig.update_xaxes(dtick=2, ticksuffix=":00", row=3, col=1, title_text="Hour of day")
    fig.update_layout(title="Load schedule against price and carbon intensity", hovermode="x")
    return style(fig, height)


def status_table(df: pd.DataFrame, col: str = "status"):
    """Style PASS / FAIL cells."""
    def colour(v):
        return f"color: {PASS}; font-weight: 600" if v == "PASS" else (f"color: {FAIL}; font-weight: 600" if v == "FAIL" else "")
    return df.style.map(colour, subset=[col])

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import product_ui as U
from src.product import pipeline as P
from src.product import scheduler as S
from src.product import validation as V
from src.utils import config as C

U.page("02", "New analysis", "New analysis",
       "Provide the facility data, check its quality, configure how the plant may operate, and run 9 core roles "
       "(plus specialist agents in agent-assisted mode). Nothing runs on data that fails validation.")
U.run_context_strip()


@st.cache_data(show_spinner=False, max_entries=8)
def _validate(data: bytes, time_col, load_col, unit, price_col, price_unit, carbon_col):
    raw = V.read_csv(data)
    rep = V.validate(raw, time_col, load_col, unit, price_col, price_unit, carbon_col)
    ds = V.assemble(rep["hourly"])[0] if rep["ok"] else None
    return rep, ds


# ---- 1 data --------------------------------------------------------------------------------
st.subheader("1 · Facility dataset")
src = st.radio("Data source", ["Sample industrial dataset", "Upload a CSV file"], horizontal=True, label_visibility="collapsed")
if src == "Sample industrial dataset":
    name = st.selectbox("Sample dataset", list(U.SAMPLES))
    data = (C.SAMPLES_DIR / U.SAMPLES[name]).read_bytes()
    mapping = dict(U.SAMPLE_MAPPING, price_col=None, carbon_col=None, price_unit="USD per kWh")
    st.caption("Real measured plant load: UCI dataset 851 (steel, 2018) and Kim et al., Scientific Data 9:227 (2022), CC BY 4.0. "
               "Price and carbon intensity: German day-ahead market and generation mix for the same dates.")
else:
    with st.expander("Required file format", expanded=False):
        st.dataframe(pd.DataFrame([
            ("Timestamp", "Required", "Identify operating hours", "2023-01-31 14:00"),
            ("Energy consumption (kWh or kW)", "Required", "Historical facility demand", "412.5"),
            ("Electricity price", "Optional", "Cost optimization (USD or EUR, per kWh or MWh)", "0.124 or 85.3"),
            ("Carbon intensity (g CO2e/kWh)", "Optional", "Emissions optimization", "385"),
        ], columns=["Column", "Needed", "Purpose", "Example"]), hide_index=True, width="stretch")
        st.markdown("Hourly or finer readings, at least 6 weeks (3 months recommended). Minimum and maximum load, flexible "
                    "share, production schedule and equipment availability are entered in step 3. Templates are on the "
                    "documentation page *Try it on any plant's data*.")
    up = st.file_uploader("Facility CSV", type=["csv"])
    if up is None:
        st.stop()
    data, name = up.getvalue(), up.name
    try:
        head = V.read_csv(data).head(200)
    except Exception:
        st.error("This file could not be read as CSV. Save it as comma-separated values and try again.")
        st.stop()
    st.dataframe(head.head(5), hide_index=True, width="stretch")
    cols = list(head.columns)
    if len(cols) < 2:
        st.error("The file needs at least a date/time column and an energy column.")
        st.stop()
    none = "(not in the file)"
    a, b, c = st.columns(3)
    gt = next((x for x in cols if any(k in x.lower() for k in ("time", "date"))), cols[0])
    tcol = a.selectbox("Timestamp column", cols, index=cols.index(gt))
    lcol = b.selectbox("Energy column", [x for x in cols if x != tcol])
    unit = c.radio("Energy values are", ["kWh", "kW"], horizontal=True)
    d, e, f = st.columns(3)
    pcol = d.selectbox("Price column", [none] + cols)
    punit = e.selectbox("Price unit", list(V.PRICE_UNITS))
    ccol = f.selectbox("Carbon-intensity column (g/kWh)", [none] + cols)
    mapping = {"time_col": tcol, "load_col": lcol, "unit": unit, "price_col": None if pcol == none else pcol,
               "price_unit": punit, "carbon_col": None if ccol == none else ccol}

# ---- 2 validation ----------------------------------------------------------------------------
st.subheader("2 · Data quality report")
with st.spinner("Data agent validating the dataset"):
    try:
        rep, ds = _validate(data, mapping["time_col"], mapping["load_col"], mapping["unit"], mapping.get("price_col"),
                            mapping.get("price_unit", "USD per kWh"), mapping.get("carbon_col"))
    except Exception as ex:                                  # noqa: BLE001
        st.error(f"The file could not be processed ({type(ex).__name__}). Check the selected columns.")
        st.stop()
checks = pd.DataFrame(rep["checks"])
n_fail, n_warn = int((checks.status == "FAIL").sum()), int((checks.status == "WARN").sum())
left, right = st.columns([1.35, 1])
with left:
    rows = "".join(f'<div class="row"><div class="ic" style="color:{"#22c55e" if r.status == "PASS" else "#fbbf24" if r.status == "WARN" else "#f87171"}">'
                   f'{"✓" if r.status == "PASS" else "!" if r.status == "WARN" else "✕"}</div><div class="tx"><b>{r.check}</b><div>{r.detail}</div></div>'
                   f'{U.pill(r.status)}</div>' for r in checks.itertuples())
    verdict = "Ready" if not n_fail else "Blocked"
    st.markdown(f'<div class="panel"><div class="ph">Automatic data validation<span style="font-size:.85rem;color:'
                f'{"#22c55e" if not n_fail else "#f87171"}">{verdict} · {n_warn} warning(s)</span></div>{rows}</div>', unsafe_allow_html=True)
with right:
    if rep["provenance"]:
        prov = pd.DataFrame(rep["provenance"])
        tone = {"Measured": "SUCCESS", "Derived": "REUSED", "Assumed": "WARN", "Forecast": "RUNNING"}
        prow = "".join(f'<div class="row"><div class="tx"><b>{r.data}</b><div>{r.how}</div></div>{U.pill(tone[r.type], r.type)}</div>'
                       for r in prov.itertuples())
        st.markdown(f'<div class="panel"><div class="ph">Data provenance</div>{prow}</div>', unsafe_allow_html=True)
if n_fail:
    st.markdown('<div class="blocked"><div class="ph">Validation failed</div><p>Correct the file or the column selection. The remaining '
                'agents will not run on this data.</p></div>', unsafe_allow_html=True)
    st.stop()
sm = rep["summary"]
U.kpis([("History", f"{sm['days']} days", f"{sm['first_day']} to {sm['last_day']}"),
        ("Average load", f"{sm['mean_kwh']:,.0f} kWh", "per hour"),
        ("Hours", f"{sm['rows']:,}", "after cleaning"),
        ("Price and carbon", "file" if mapping.get("price_col") and mapping.get("carbon_col") else "market data", sm["signals"][:60])])

# ---- 3 configuration ---------------------------------------------------------------------------
st.subheader("3 · Facility configuration")
last = ds["timestamp"].dt.normalize().max()
work = V.last_working_day(ds)
first_ok = ds["timestamp"].dt.normalize().min() + pd.Timedelta(days=36)
days = pd.date_range(first_ok, last, freq="D")
lim = ds.iloc[-1][["min_load_kwh", "max_load_kwh", "peak_cap_kwh", "ramp_limit_kwh"]].to_dict()
dflt = S.default_config(ds[C.TARGET_COL].tail(24 * 28).values, lim)

t1, t2, t3, t4 = st.tabs(["Forecast day and production", "Process model and flexibility", "Operating limits", "Objective"])
with t1:
    choice = st.radio("Forecast day", [f"Most recent working day in the data ({work.date()}) · forecast is checked against reality",
                                       f"Next day after the data ({(last + pd.Timedelta(days=1)).date()}) · true day-ahead forecast",
                                       "Pick a day from the history"], index=0)
    if choice.startswith("Most"):
        day = work
    elif choice.startswith("Next"):
        day = last + pd.Timedelta(days=1)
    else:
        day = pd.Timestamp(st.selectbox("Day", list(days)[::-1], format_func=lambda d: f"{d.date()} ({d:%A})"))
    derived = ds.loc[ds["timestamp"].dt.normalize() == day, "planned_shutdown"]
    shut = st.checkbox("Planned shutdown day (production schedule)", value=bool(derived.max()) if len(derived) else False,
                       help="A plant knows a day ahead whether it will run. Pre-filled from the reconstructed production calendar.")
with t2:
    a, b = st.columns([1, 1.1])
    with a:
        flex = st.slider("Flexible share of the non-batch load", 0, 40, int(dflt.flexible_pct), 5, format="%d%%",
                         help="Storage-supported utilities, non-critical cleaning, material handling: may move between hours.")
        st.markdown("**Batch reactor (explicitly scheduled)**")
        batch = st.checkbox("Model a batch reactor", value=True)
        bp = st.number_input("Batch power (kW)", 1.0, float(max(lim["max_load_kwh"], 2.0)), float(dflt.batch_power_kw), 1.0, disabled=not batch)
        bd = st.slider("Batch duration (hours)", 1, 12, dflt.batch_duration_h, disabled=not batch)
        bu = st.slider("Usual start time", 0, 23, dflt.batch_usual_start, format="%d:00", disabled=not batch)
        bw = st.slider("Allowed window (start to deadline)", 0, 24, (0, 24), disabled=not batch, format="%d:00")
        bm = st.checkbox("The optimizer may move the batch start", value=True, disabled=not batch)
        st.markdown("**Equipment availability**")
        unav = st.multiselect("Hours in which flexible equipment is unavailable", list(range(24)), format_func=lambda h: f"{h:02d}:00",
                              help="No extra load and no batch in these hours (e.g. maintenance).")
    with b:
        nonflex = 100 - flex
        fig = go.Figure(go.Pie(labels=["Continuous reactors", "Essential cooling and safety", "Critical pumps", "Flexible utilities"],
                               values=[nonflex * .55, nonflex * .25, nonflex * .20, flex], hole=.55, sort=False,
                               marker=dict(colors=["#1e3a8a", "#3b82f6", "#93c5fd", "#22c55e"])))
        fig.update_layout(title="Non-batch load classification", height=330, margin=dict(l=0, r=0, t=40, b=0),
                          legend=dict(orientation="h", y=-0.1), font=dict(family="Inter"))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f'<p class="muted">Non-flexible ({nonflex}%): continuous reactors, essential cooling, safety systems and '
                    f'critical pumps cannot be rescheduled. Flexible ({flex}%): may move within the limits. The split of the '
                    'non-flexible part is an engineering assumption for display; it is not a measured equipment inventory.</p>',
                    unsafe_allow_html=True)
with t3:
    st.markdown('<p class="muted">Pre-filled from the plant\'s own load history. Enter the real values if you know them.</p>',
                unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    mn = a.number_input("Minimum operating load (kWh)", 0.0, 1e7, float(dflt.min_load_kwh), help="90% of the lowest 1% of hours")
    mx = b.number_input("Maximum operating load (kWh)", 0.0, 1e7, float(dflt.max_load_kwh), help="115% of the 98th percentile")
    pk = c.number_input("Peak demand cap (kWh)", 0.0, 1e7, float(dflt.peak_cap_kwh), help="98th percentile of hourly load")
    rp = d.number_input("Ramp limit (kWh per hour)", 0.0, 1e7, float(dflt.ramp_kwh), help="largest hour-to-hour change seen, +5%")
with t4:
    mode = st.radio("Optimization objective", ["Balance cost and carbon", "Minimize electricity cost", "Minimize carbon emissions",
                                               "Custom weights"], horizontal=True)
    cw = st.slider("Cost weight (carbon weight = 1 - cost weight)", 0.0, 1.0, 0.5, 0.05, disabled=mode != "Custom weights")
    neutral = st.checkbox("Energy-neutral (the day's total energy may not change)", value=False)
    tol = 0.0 if neutral else st.slider("Daily energy band", 0.0, 5.0, 2.0, 0.5, format="±%.1f%%")

cfg = S.FacilityConfig(mode={"Balance cost and carbon": "balanced", "Minimize electricity cost": "cost",
                             "Minimize carbon emissions": "carbon", "Custom weights": "custom"}[mode],
                       cost_weight=cw, flexible_pct=float(flex), energy_tolerance_pct=float(tol), min_load_kwh=mn,
                       max_load_kwh=mx, peak_cap_kwh=pk, ramp_kwh=rp, batch_enabled=batch, batch_movable=bm,
                       batch_power_kw=bp, batch_duration_h=int(bd), batch_usual_start=int(bu), batch_earliest_start=int(bw[0]),
                       batch_latest_finish=int(bw[1]), unavailable_hours=[int(h) for h in unav])
issues = S.precheck(cfg)
if issues:
    st.markdown('<div class="warnbox"><b>Configuration problem:</b> ' + " ".join(issues) +
                ' The Constraint safety agent will block this run; correct the values to get a recommendation.</div>',
                unsafe_allow_html=True)

# ---- 4 run ------------------------------------------------------------------------------------
st.subheader("4 · Run analysis (9 core roles, plus specialist agents in agent-assisted mode)")
run_mode_label = st.radio(
    "Execution mode",
    ["Standard analysis", "Agent-assisted revision"],
    horizontal=True,
    help="Standard analysis runs the 9 core roles (unchanged baseline). Agent-assisted revision adds Risk stress-testing "
         "and a bounded challenge → revise → recheck loop (P1 → P2 → P3, up to 3 candidates).",
)
is_assisted = run_mode_label == "Agent-assisted revision"
min_pass_rate = 0.80
max_rev_rounds = 3
if is_assisted:
    rc1, rc2 = st.columns(2)
    min_pass_pct = rc1.slider(
        "Minimum stress-scenario pass rate (fixed pre-run risk criterion)",
        50, 100, 80, 5, format="%d%%",
        help="If a candidate passes fewer than this share of calibrated forecast scenarios, Risk challenges Optimization to tighten and re-solve.",
    )
    min_pass_rate = min_pass_pct / 100.0
    max_rev_rounds = rc2.slider("Max candidates / rounds", 2, 3, 3, 1, help="P1 + up to 2 tightening revisions; unresolved runs end in HOLD.")
    st.markdown(
        f'<div class="card"><div class="ph">Agent-assisted revision config preview</div>'
        f'<p><b>Risk criterion:</b> ≥ {min_pass_pct}% of 20 conformal scenarios pass all hard limits · '
        f'<b>Max rounds:</b> {max_rev_rounds} (P1 → P2 → P3) · <b>Rule:</b> revisions may only tighten constraints; '
        f'unresolved runs stop in <b>HOLD</b> (cannot be approved).</p></div>',
        unsafe_allow_html=True,
    )

if st.button("▶  Run AI optimization pipeline", type="primary", width="stretch"):
    raw = V.read_csv(data)
    res = U.execute(
        P.Request(
            raw=raw,
            mapping=mapping,
            dataset_name=name,
            forecast_day=str(day.date()),
            shutdown=shut,
            config=cfg.to_dict(),
            mode="agent_assisted" if is_assisted else "standard",
            min_scenario_pass_rate=min_pass_rate,
            max_rounds=max_rev_rounds,
        )
    )
    U.outcome(res)
    a, b, c, d = st.columns(4)
    a.page_link("product/p03_agent_execution.py", label="Agent execution & Plan history", icon=":material/account_tree:")
    b.page_link("product/p04_forecasting.py", label="AI forecasting", icon=":material/insights:")
    c.page_link("product/p05_optimization.py", label="Optimization studio", icon=":material/tune:")
    d.page_link("product/p07_recommendations.py", label="Review and approve", icon=":material/fact_check:")
st.caption(f"Data fingerprint {hashlib.sha256(data).hexdigest()[:12]} · every run gets a new run id and fresh timestamps.")

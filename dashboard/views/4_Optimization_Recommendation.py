import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.agents import optimization_agent as O
from src.agents.orchestrator import recommend
from src.utils import config as C

D.header("Optimization recommendation",
         "The next 24 hours of load, moved out of expensive and carbon-heavy hours and into cheaper, cleaner ones, "
         "inside every operating limit. This is a recommendation for a person to approve.")


@st.cache_data(show_spinner=False)
def _frame(m1: float, m2: float) -> pd.DataFrame:
    return O.load_test_frame()


for f in (C.FINAL_DATASET, C.TEST_PREDICTIONS_FILE):
    if not f.exists():
        st.warning(f"{f.name} has not been generated yet. Run `python run_pipeline.py` first, then reload this page.")
        st.stop()
frame = _frame(C.FINAL_DATASET.stat().st_mtime, C.TEST_PREDICTIONS_FILE.stat().st_mtime)
days = O.available_days(frame)
summary = D.load_json(C.RUN_SUMMARY_FILE)
default_day = pd.Timestamp(summary.get("demo_date", days[0])).date()
default_idx = days.index(default_day) if default_day in days else 0

# ---- controls -------------------------------------------------------------------
c1, c2 = st.columns([2, 2])
date = c1.selectbox("Day to schedule", days, index=default_idx, format_func=lambda d: f"{d}  ({pd.Timestamp(d):%a})")
base_label = c2.radio("Baseline", ["Actual load", "Day-ahead forecast"], horizontal=True,
                      help="The optimizer shifts load relative to this baseline, and savings are measured against it.")
c3, c4 = st.columns(2)
alpha = c3.slider("Cost weight", 0.0, 1.0, C.ALPHA_COST, 0.05)
beta = c4.slider("Carbon weight", 0.0, 1.0, C.BETA_CARBON, 0.05)
a_n, b_n = O.norm_weights(alpha, beta)
st.caption(f"Weights are normalised to sum to 1, so this plan weighs cost {a_n:.0%} and carbon {b_n:.0%}.")
run = st.button("Run optimization", type="primary")

if run:
    day = O.day_inputs(frame, date, "actual" if base_label == "Actual load" else "forecast")
    with st.spinner("Solving the schedule and checking every limit"):
        res = recommend(day, baseline_type="actual" if base_label == "Actual load" else "forecast",
                        alpha=alpha, beta=beta, trigger="dashboard", write_latest=False)
    st.session_state["opt"] = res
    st.success(f"Plan ready and logged as {res['run_id']}.")

# ---- what to show: the user's run, otherwise the pipeline's latest ----------------
if "opt" in st.session_state:
    r = st.session_state["opt"]
    sched, acct, cons, attr = r["schedule"], r["accounting"], r["constraints"], r["attribution"]
    label = f"Your run {r['run_id']} for {r['log_row']['date_optimized']} ({r['log_row']['baseline_type']} baseline)"
    ok = r["verdict"]["constraint_status"] == "PASS"
else:
    sched = D.require(C.OPTIMIZED_SCHEDULE_FILE, "python run_pipeline.py", parse_dates=("timestamp",))
    acct = D.require(C.CARBON_SUMMARY_FILE, "python run_pipeline.py").iloc[0].to_dict()
    cons = D.require(C.CONSTRAINT_REPORT_FILE, "python run_pipeline.py")
    attr = D.load_csv(C.BINDING_DAY_FILE) if C.BINDING_DAY_FILE.exists() else None
    label = f"Pipeline run {summary.get('latest_run_id', '')} for {summary.get('demo_date', '')} (median-savings day, actual baseline)"
    ok = (cons["status"] == "PASS").all()
st.markdown(f"**Showing:** {label}")

D.readout([
    ("Baseline energy", f"{acct['baseline_energy_kwh']:,.0f} kWh", "the day as it would have run"),
    ("Optimized energy", f"{acct['optimized_energy_kwh']:,.0f} kWh", f"{acct['energy_change_pct']:+.1f}% against baseline"),
    ("Cost saving", f"${acct['cost_savings_usd']:,.0f}  ({acct['cost_savings_pct']:.1f}%)",
     f"${acct['cost_savings_from_shifting_usd']:,.0f} from moving load in time"),
    ("CO2 avoided", f"{acct['co2_avoided_kg']:,.0f} kg  ({acct['co2_reduction_pct']:.1f}%)",
     f"{acct['co2_avoided_from_shifting_kg']:,.0f} kg from moving load in time"),
])
D.banner(bool(ok), "All safety checks passed" if ok else "A safety check failed",
         "The plan stays inside all seven operating limits." if ok else "Do not act on this plan; see Constraint safety.")

st.plotly_chart(D.schedule_figure(sched), width="stretch")
st.caption("Under the chart, darker cells mark hours that are more expensive (top strip) or more carbon-intensive (bottom strip).")

st.subheader("Hour-by-hour schedule")
t = sched.assign(Hour=pd.to_datetime(sched["timestamp"]).dt.strftime("%H:00"))[
    ["Hour", "baseline_kwh", "optimized_kwh", "shift_kwh", "price_usd_kwh", "carbon_gco2_kwh"]]
t.columns = ["Hour", "Baseline kWh", "Optimized kWh", "Change kWh", "Price $/kWh", "Carbon g/kWh"]
st.dataframe(t.style.format({"Baseline kWh": "{:,.0f}", "Optimized kWh": "{:,.0f}", "Change kWh": "{:+,.0f}",
                             "Price $/kWh": "{:.3f}", "Carbon g/kWh": "{:.0f}"}), hide_index=True, width="stretch", height=300)

st.subheader("Which limits held the saving back")
if attr is not None and len(attr):
    a = attr.copy()
    a["Limiting"] = a["binding"].map({True: "Yes", False: "No"})
    a = a.sort_values("extra_cost_saving_usd", ascending=False)
    a = a[["constraint", "limit_type", "Limiting", "dual_value", "relaxation_applied", "extra_cost_saving_usd", "extra_co2_saving_kg"]]
    a.columns = ["Constraint", "Type", "Limiting", "Shadow price", "Relaxation tested", "Extra cost saving $", "Extra CO2 saving kg"]
    st.dataframe(a.style.format({"Shadow price": "{:.5f}", "Extra cost saving $": "{:+.2f}", "Extra CO2 saving kg": "{:+.2f}"}),
                 hide_index=True, width="stretch")
    D.note("<b>How to read this.</b> A constraint is limiting when its shadow price is above zero. The last two columns re-solve the day "
           "with that one limit relaxed and show what the plan would have saved. Relaxing the energy-band rows saves money only by using "
           "less energy, so treat them as policy choices, not free savings. Among the other limits, the shiftable share of load "
           "(operational flexibility) is usually what matters most.")
else:
    st.info("No attribution was produced for this run.")

sens_file = C.OPT_DIR / "shiftable_share_sensitivity.csv"
bench_file = C.OPT_DIR / "solver_benchmark.csv"
if sens_file.exists() and bench_file.exists():
    st.divider()
    st.subheader("Conference extensions: sensitivity & solver benchmarking")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Shiftable load flexibility sweep (5% to 30%)**")
        s_df = pd.read_csv(sens_file)
        st.dataframe(s_df.rename(columns={
            "shiftable_share_pct": "Shiftable %",
            "cost_saving_pct_mean": "Total Cost Sav %",
            "cost_saving_shift_only_mean": "Shift-Only Cost %",
            "co2_reduction_pct_mean": "Total CO2 %",
            "co2_saving_shift_only_mean": "Shift-Only CO2 %",
            "constraint_pass_rate_pct": "Clean Days %",
            "median_solve_ms": "Solve ms"
        }), hide_index=True, width="stretch")
        step = s_df["cost_saving_pct_mean"].diff().mean() / s_df["shiftable_share_pct"].diff().mean() * 5
        worst = s_df["constraint_pass_rate_pct"].min()
        st.caption(("At every flexibility level all" if worst == 100 else f"At every flexibility level at least {worst:.0f}% of the")
                   + f" test days pass all constraints. Each extra 5% of flexible load adds about {step:.1f} points of cost saving.")
    with col2:
        st.markdown("**Solver latency benchmark (Clarabel vs HiGHS vs OSQP)**")
        b_df = pd.read_csv(bench_file)
        st.dataframe(b_df.rename(columns={
            "solver": "Solver",
            "optimal_status_pct": "Optimal %",
            "mean_solve_ms": "Mean ms",
            "median_solve_ms": "Median ms",
            "p95_solve_ms": "P95 ms",
            "mean_objective": "Mean Obj"
        }), hide_index=True, width="stretch")
        fastest = b_df.loc[b_df["median_solve_ms"].idxmin()]
        spread = b_df["mean_objective"].max() - b_df["mean_objective"].min()
        st.caption(f"{fastest['solver'].title()} is fastest at {fastest['median_solve_ms']:.2f} ms median solve time; the solvers' "
                   f"average objectives differ by {spread:.1e}.")

D.source(C.OPTIMIZED_SCHEDULE_FILE, C.CARBON_SUMMARY_FILE, C.BINDING_DAY_FILE, C.AUDIT_LOG_FILE)

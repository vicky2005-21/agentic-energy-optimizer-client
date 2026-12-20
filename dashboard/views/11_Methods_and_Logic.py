import ast
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from dashboard import common as D
from src.agents import audit_agent as AU
from src.agents import carbon_agent as CA
from src.agents import constraint_agent as CK
from src.agents import feature_agent as FE
from src.agents import optimization_agent as O
from src.agents import orchestrator as OR
from src.utils import config as C

D.header("Methods and logic",
         "How each step works, with its formulas, its settings and the actual code that runs. "
         "Open a tab for the step you want to understand.")


def show_code(obj, label: str) -> None:
    with st.expander(f"Show the code: {label}"):
        st.code(inspect.getsource(obj), language="python")


def show_code_from_file(rel: str, func: str, label: str) -> None:
    """Read one function's source without importing its module (training libraries are not installed online)."""
    text = (C.ROOT / rel).read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == func)
    with st.expander(f"Show the code: {label}"):
        st.code(ast.get_source_segment(text, node), language="python")


tabs = st.tabs(["Features", "Forecasting", "Optimization", "Attribution", "Safety check",
                "Carbon accounting", "Audit log", "Orchestrator", "Predict, then measure", "Other plants' data"])

# =========================================================================== features
with tabs[0]:
    st.subheader("Forecasting inputs (features)")
    st.markdown(f"""
The plan for tomorrow is made today, so the forecast is **day-ahead**: every input built from past load is at least
**{C.FORECAST_HORIZON_H} hours old**. Measurements of the current hour (equipment loads, batch flag) are never used,
because they would not be known when the forecast is made. Inputs that *are* known in advance are allowed: the calendar
and the planned operating mode.
""")
    cols = json.loads(C.FEATURE_COLUMNS_JSON.read_text()) if C.FEATURE_COLUMNS_JSON.exists() else {}
    expl = {
        "hour_sin": "time of day as a point on a circle (sine)", "hour_cos": "time of day (cosine)",
        "dow_sin": "day of week on a circle (sine)", "dow_cos": "day of week (cosine)",
        "month_sin": "season on a circle (sine)", "month_cos": "season (cosine)",
        "is_weekend": "1 on Saturday and Sunday", "ambient_temp_c": "temperature forecast",
        "lag_24": "total load at the same hour yesterday", "lag_48": "same hour two days ago",
        "lag_168": "same hour last week", "roll_mean_24": "average load over the day ending 24 h ago",
        "roll_mean_168": "average load over the week ending 24 h ago",
        "cont_lag_24": "continuous load, same hour yesterday", "cont_lag_168": "continuous load, same hour last week",
        "cont_roll_mean_24": "continuous load, day average ending 24 h ago",
        "cont_roll_mean_168": "continuous load, week average ending 24 h ago",
        "batch_lag_24": "batch load, same hour yesterday", "batch_lag_48": "batch load, same hour 2 days ago",
        "batch_lag_72": "batch load, same hour 3 days ago", "batch_lag_168": "batch load, same hour last week",
        "batch_same_hour_mean_3d": "average batch load at this hour over the last 3 days",
    }
    rows = []
    for f in dict.fromkeys(cols.get("uniform", []) + cols.get("process_aware", [])):
        sets = [s for s in ("uniform", "process_aware") if f in cols.get(s, [])]
        rows.append((f, expl.get(f, f"1 when the operating mode is '{f[5:]}'" if f.startswith("mode_") else ""),
                     " and ".join(sets)))
    st.dataframe(pd.DataFrame(rows, columns=["Input", "Meaning", "Used in recipe"]), hide_index=True, width="stretch", height=420)
    st.markdown("""
Two competing **recipes** are built so an idea can be tested fairly:
* **uniform**: history of the total load, treated as one signal;
* **process-aware**: separate history for the steady (continuous) and the pulsed (batch) parts of the load.

The forecasting step picks the recipe that does better in validation, without looking at the test data.
""")
    show_code(FE.build_features, "build_features (src/agents/feature_agent.py)")

# =========================================================================== forecasting
with tabs[1]:
    st.subheader("Forecasting protocol")
    card = D.load_json(C.MODEL_CARD_FILE)
    st.markdown(f"""
1. **Split by time, never shuffled.** The first {C.TRAIN_FRACTION:.0%} of the timeline is for learning
   ({card.get('train_rows', '?'):,} hours, {str(card.get('train_period', ['?'])[0])[:10]} to {str(card.get('train_period', ['', '?'])[1])[:10]}),
   the last {1 - C.TRAIN_FRACTION:.0%} for testing ({card.get('test_rows', '?'):,} hours,
   {str(card.get('test_period', ['?'])[0])[:10]} to {str(card.get('test_period', ['', '?'])[1])[:10]}).
2. **Walk-forward validation inside the learning part.** {C.WALK_FORWARD_FOLDS} rounds; in each, a model learns from
   everything before a block of time and is scored on that block.
3. **Choose the set-up** with the lowest average error in those rounds, over every input set x XGBoost setting
   ({', '.join(C.XGB_CANDIDATES)}) x target scale (load or log of load). Chosen: **{card.get('primary_feature_set', '?')}**,
   **{card.get('xgboost_candidate', '?')}**, {'log of load' if card.get('log_target') else 'load'}.
4. **Train the final models** on the whole learning part: linear regression (a simple reference) and XGBoost (main model).
5. **Score once** on the test part, next to two naive rules: 'same hour yesterday' and 'same hour last week'.
6. **Floor predictions at zero**, because a plant cannot draw negative load.
""")
    st.markdown("**XGBoost settings**")
    st.json(card.get("xgboost_params", {}), expanded=False)
    mt = D.require(C.MODEL_METRICS_FILE, "python run_pipeline.py")
    st.markdown("**Results on the test part** (MAE and RMSE in kWh; R2 = share of the variation explained, 1 is perfect)")
    st.dataframe(mt.rename(columns={"MAPE_pct": "MAPE %", "R2": "R squared"}).style.format(
        {"MAE": "{:.1f}", "RMSE": "{:.1f}", "MAPE %": "{:.1f}", "R squared": "{:.3f}"}), hide_index=True, width="stretch")
    st.caption("WAPE = total absolute miss / total energy. Percentage errors (MAPE) look large because the plant draws very little "
               "at night; a small miss on a small number is a big percentage. WAPE, MAE and RMSE are the fairer measures here.")
    show_code_from_file("src/agents/forecasting_agent.py", "run", "run (src/agents/forecasting_agent.py)")

# =========================================================================== optimization
with tabs[2]:
    st.subheader("The scheduling model (a linear program)")
    st.markdown("**Unknowns.** 24 numbers, x(0) ... x(23): the planned load in each hour. "
                "**Given.** b(t) the baseline load (actual or forecast), p(t) the price, c(t) the carbon intensity.")
    st.markdown("**Goal.** Minimise a weighted mix of cost and carbon, each as a fraction of the unchanged day:")
    st.latex(r"\min_{x}\;\; \alpha\,\frac{\sum_t p_t\,x_t}{\left|\sum_t p_t\,b_t\right|} \;+\; \beta\,\frac{\sum_t c_t\,x_t}{\sum_t c_t\,b_t},"
             r"\qquad \alpha+\beta=1")
    st.markdown(f"Default weights alpha = {C.ALPHA_COST}, beta = {C.BETA_CARBON} ('balanced'). The cost term divides by the "
                "*size* of the baseline cost because real prices can make a whole day's cost zero or negative.")
    st.markdown("**The seven rules (constraints)**")
    st.latex(r"""\begin{aligned}
&(1)\;\; x_t \ge \text{lo}_t && \text{minimum operating load}\\
&(2)\;\; x_t \le \text{hi}_t && \text{maximum operating load}\\
&(3)\;\; x_t \le \text{pk}_t && \text{peak demand cap}\\
&(4)\;\; |x_t - x_{t-1}| \le R && \text{ramp limit}\\
&(5)\;\; (1-s)\,b_t \le x_t \le (1+s)\,b_t && \text{shiftable share}\\
&(6)\;\; \textstyle\sum_t x_t \le (1+\tau)\sum_t b_t && \text{daily energy budget}\\
&(7)\;\; \textstyle\sum_t x_t \ge (1-\tau)\sum_t b_t && \text{production preservation}
\end{aligned}""")
    st.markdown(f"""
with s = {C.SHIFT_FRACTION} and tau = {C.ENERGY_TOLERANCE}. If the baseline itself is already outside a limit in some hour,
that limit is widened just enough for the plan to stay feasible (`compute_limits`).

* **Solver.** The problem is written with CVXPY and solved by its default solver (Clarabel), in a few milliseconds.
  If that fails, SCS is tried. If no solution is found at all, the unchanged day is returned and marked as a fallback.
* **Comparator.** A rule of thumb ('take 20% of the 17:00-21:00 load and move it into 00:00-05:00') is scored next to the
  optimizer so the gain from optimizing can be seen.
""")
    show_code(O.compute_limits, "compute_limits")
    show_code(O.solve, "solve")
    show_code(O.heuristic_schedule, "heuristic_schedule (rule-of-thumb comparator)")

# =========================================================================== attribution
with tabs[3]:
    st.subheader("Binding-constraint attribution: what stopped us from saving more?")
    st.markdown(f"""
An ordinary optimizer returns a schedule and stops. This one also explains, for every plan, which limits held the
saving back, in two independent ways:

1. **Shadow prices (dual values).** When the solver finishes it reports, for each rule, how much the goal would improve
   if that rule were loosened slightly. Above zero means the rule is limiting the plan.
2. **'What if' re-solves.** The same day is solved seven more times, each time with one rule loosened (physical and
   contractual limits by {C.RELAX_STEP:.0%}, the energy band by 1% of the day's energy), and the extra saving is recorded.

Loosening the energy-band rules 'saves' money only by producing less, so they are policy choices, not free savings.
""")
    at = D.require(C.BINDING_ALL_DAYS_FILE, "python run_pipeline.py")
    st.markdown("**Across all test days**")
    st.dataframe(at.rename(columns={"constraint": "Constraint", "limit_type": "Type", "days_binding_pct": "% of days limiting",
                                    "mean_dual_value": "Average shadow price", "mean_extra_cost_saving_usd": "Extra $ per day if loosened",
                                    "mean_extra_co2_saving_kg": "Extra kg CO2 per day if loosened", "relaxation_applied": "Loosening tested"})
                 .style.format({"% of days limiting": "{:.0f}", "Average shadow price": "{:.5f}",
                                "Extra $ per day if loosened": "{:.2f}", "Extra kg CO2 per day if loosened": "{:.2f}"}),
                 hide_index=True, width="stretch")
    show_code(O.attribute, "attribute")

# =========================================================================== safety
with tabs[4]:
    st.subheader("Independent safety check")
    st.markdown(f"""
The optimizer proposes; a separate piece of code checks. It takes the finished schedule and recalculates every limit
from the numbers in it, without asking the optimizer whether it succeeded.

* For each limit it computes a **margin**: the room left before the limit (positive is safe, negative is a violation).
* **PASS / FAIL**: PASS when the tightest margin is at least -0.001 kWh (a tolerance for solver rounding).
* **Binding**: the plan is within {C.BINDING_THRESHOLD:.0%} of the limit.
* **Verdict**: one FAIL rejects the whole plan. A test deliberately breaks a schedule to make sure this is caught.
""")
    show_code(CK.check, "check (src/agents/constraint_agent.py)")

# =========================================================================== accounting
with tabs[5]:
    st.subheader("Carbon and cost accounting")
    st.latex(r"\text{cost} = \sum_t x_t\,p_t \qquad \text{CO}_2\,[\text{kg}] = \sum_t x_t\,c_t / 1000")
    st.markdown(f"""
Because a plan may use up to {C.ENERGY_TOLERANCE:.0%} less energy, part of any saving comes simply from using less.
That part is valued at the day's **average** price (and average carbon intensity); the rest is the genuine scheduling
gain from **moving load in time**. The two are always reported separately.
""")
    st.latex(r"\text{saving from less energy} = (E_b - E_x)\cdot\frac{\text{baseline cost}}{E_b}"
             r"\qquad \text{saving from shifting} = \text{total saving} - \text{saving from less energy}")
    show_code(CA.account, "account (src/agents/carbon_agent.py)")

# =========================================================================== audit
with tabs[6]:
    st.subheader("Audit log")
    st.markdown("""
Every recommendation adds one row to `outputs/audit_logs/audit_log.csv`; existing rows are never edited by the code.

* **Run id**: `RUN-` + the real UTC date and time + 4 random characters.
* **Input hash**: a SHA-256 fingerprint of the baseline, price and carbon values plus the settings. Two runs with the
  same hash were given identical inputs.
* **Model version**: the forecasting library version, the recipe and a fingerprint of the model file.
""")
    st.markdown("**The recorded fields:** " + ", ".join(f"`{c}`" for c in AU.COLUMNS))
    show_code(AU.input_hash, "input_hash")
    show_code(AU.log_run, "log_run")

# =========================================================================== orchestrator
with tabs[7]:
    st.subheader("Orchestrator: one recommendation from start to finish")
    st.markdown(f"Optimize, check, and if a check fails reduce the shiftable share by a fifth and try again "
                f"(at most {OR.MAX_ATTEMPTS} attempts); then account, save the run files and write the audit row.")
    show_code(OR.recommend, "recommend (src/agents/orchestrator.py)")

# =========================================================================== predict and measure
with tabs[8]:
    st.subheader("Predict, then measure on the real day")
    st.markdown(f"""
1. **Plan on the forecast.** The optimizer plans the day using the day-ahead forecast as the baseline.
2. **Express the plan as kWh moved**: planned load minus forecast, hour by hour.
3. **Apply it to the real day**: real load plus the planned moves.
4. **Correct on the day.** The moves are changed as little as possible (smallest total kWh) so that all seven limits hold
   on the real load, with the day's energy inside the +/- {C.ENERGY_TOLERANCE:.0%} band. A small linear program.
5. **Measure** the saving against the real load, and compare it with the ideal plan (made knowing the real day).
""")
    st.latex(r"\min_{x}\;\sum_t \left| (x_t - a_t) - m_t \right| \quad \text{subject to the seven limits on the real load } a_t")
    st.caption("m = planned move in each hour, a = real load, x = load actually run.")
    show_code(O.realised_schedule, "realised_schedule (src/agents/optimization_agent.py)")

# =========================================================================== other plants
with tabs[9]:
    st.subheader("Running the system on another plant's data")
    st.markdown("""
The page **Try it on any plant's data** runs the same agents in memory, without touching the project's files:
readings are turned into hourly kWh, gaps of up to six hours are filled, outliers capped and only whole days kept;
the continuous / batch split, operating limits and production calendar are derived with the same rules as the main
study; the forecast uses the set-up selected for the main study, trained on the first 80% of the timeline; every test day
is planned, replayed on the real day with the on-the-day correction, checked and costed. Price and carbon intensity come
from the file itself, or from real German market data for the same dates, or from a typical German profile.
""")
    from src.agents import custom_data as CD
    show_code(CD.run, "run (src/agents/custom_data.py)")

D.source(C.MODEL_METRICS_FILE, C.BINDING_ALL_DAYS_FILE, C.FEATURE_COLUMNS_JSON, C.MODEL_CARD_FILE)

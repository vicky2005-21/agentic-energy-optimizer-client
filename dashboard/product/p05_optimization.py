import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import product_ui as U
from src.product import pipeline as P
from src.product import scheduler as S
from src.product import store

U.page("05", "Optimization studio", "Optimization studio",
       "Choose the objective, the flexibility and the operating conditions; the schedule is solved again on every change. "
       "Test what-if scenarios and see how the result depends on the engineering assumptions.")

run = U.pick_run("opt_run", only=("COMPLETED", "BLOCKED", "HOLD"))
rid = run["run_id"]
if "day" not in run["payload"]:
    st.warning("This run has no forecast day to optimize. Pick another run.")
    st.stop()
d = P.day_inputs(run)
base_cfg = S.FacilityConfig.from_dict(run["payload"]["config"])
MODES = {"Minimize electricity cost": "cost", "Minimize carbon emissions": "carbon", "Balance cost and carbon": "balanced",
         "Custom weights": "custom"}


def solve(cfg: S.FacilityConfig):
    s = S.day_signals(cfg, d["load"], d["price"], d["carbon"])
    r = S.solve(cfg, s)
    acc = S.account(r["x"], s["X0"], s["p"], s["c"]) if r["status"] == "OPTIMAL" else None
    ck = S.safety_check(cfg, s, r) if r["status"] == "OPTIMAL" else S.blocked_report(cfg, r["reasons"])
    return s, r, acc, ck


tab1, tab2, tab3, tab4 = st.tabs(["Configure and solve", "What-if scenarios", "Sensitivity analysis", "Mathematics"])

# ---- 1 configure and solve ---------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns([1, 2.1], gap="large")
    with c1:
        st.markdown("**Optimization configuration**")
        inv = {v: k for k, v in MODES.items()}
        mode = st.radio("Objective", list(MODES), index=list(MODES).index(inv.get(base_cfg.mode, "Balance cost and carbon")),
                        key=f"st_mode_{rid}")
        cw = st.slider("Cost weight", 0.0, 1.0, float(base_cfg.cost_weight), 0.05, disabled=MODES[mode] != "custom", key=f"st_cw_{rid}")
        flex = st.slider("Flexible load", 0, 40, int(base_cfg.flexible_pct), 5, format="%d%%", key=f"st_flex_{rid}")
        neutral = st.checkbox("Energy-neutral (total energy unchanged)", value=base_cfg.energy_tolerance_pct == 0, key=f"st_neu_{rid}")
        tol = 0.0 if neutral else st.slider("Daily energy band", 0.0, 5.0, float(base_cfg.energy_tolerance_pct or 2.0), 0.5,
                                            format="±%.1f%%", key=f"st_tol_{rid}")
        bm = st.checkbox("Batch start may move", value=base_cfg.batch_movable, disabled=not base_cfg.batch_enabled, key=f"st_bm_{rid}")
        unav = st.multiselect("Equipment unavailable", list(range(24)), default=base_cfg.unavailable_hours,
                              format_func=lambda h: f"{h:02d}:00", key=f"st_un_{rid}")
        cfg = S.FacilityConfig.from_dict({**base_cfg.to_dict(), "mode": MODES[mode], "cost_weight": cw, "flexible_pct": float(flex),
                                          "energy_tolerance_pct": float(tol), "batch_movable": bm,
                                          "unavailable_hours": [int(h) for h in unav]})
        a, w = cfg.weights()
        st.markdown(f'<div class="panel"><div class="ph">Selected configuration</div><div class="tx"><div>{mode}<br>Maximum hourly flexibility: '
                    f'{flex}%<br>Cost weight {a:.0%} · Carbon weight {w:.0%}<br>Energy band ±{tol:.1f}%</div></div></div>',
                    unsafe_allow_html=True)
    s, r, acc, ck = solve(cfg)
    with c2:
        if r["status"] != "OPTIMAL":
            st.markdown('<div class="blocked"><div class="ph">Recommendation blocked</div><p>' + " ".join(r["reasons"]) + "</p></div>",
                        unsafe_allow_html=True)
        else:
            applied = ck[ck.status != "N/A"]
            U.kpis([("Daily electricity cost", f"&#36;{acc['optimized_cost_usd']:,.2f}",
                     f"{acc['cost_savings_pct']:.1f}% lower than &#36;{acc['baseline_cost_usd']:,.2f}", "good"),
                    ("Daily CO₂ emissions", f"{acc['optimized_co2_kg']:,.0f} kg",
                     f"{acc['co2_reduction_pct']:.1f}% lower than {acc['baseline_co2_kg']:,.0f} kg", "good"),
                    ("Total energy", f"{acc['optimized_energy_kwh']:,.0f} kWh", f"{acc['energy_change_pct']:+.1f}% vs original"),
                    ("Modelled constraints", f"{(applied.status == 'PASS').sum()}/{len(applied)}", "all limits satisfied"
                     if (applied.status == "PASS").all() else "a limit fails", "good" if (applied.status == "PASS").all() else "bad")])
            st.plotly_chart(U.schedule_chart(s["X0"], r["x"], s["p"], "Before and after load scheduling", 360), width="stretch")
            st.caption(f"Solved by {r['solver']} in {r['solve_ms']:.0f} ms. Load moves out of expensive or carbon-intensive hours "
                       f"into permissible hours" + (f"; the batch reactor starts at {r['batch_start']:02d}:00 "
                                                    f"(usually {cfg.batch_usual_start:02d}:00)." if cfg.batch_enabled else "."))
    if r["status"] == "OPTIMAL":
        st.subheader("Where the savings come from")
        e1, e2 = st.columns(2)
        with e1:
            st.latex(r"C=\sum_{t=1}^{24} L_t\,P_t \qquad E=\frac{1}{1000}\sum_{t=1}^{24} L_t\,I_t")
            st.markdown("L in kWh, P in USD/kWh, I in g CO₂e/kWh. Wholesale EUR/MWh prices are converted with ÷1000 and the "
                        "yearly EUR→USD rate.")
            st.markdown(f"Both totals are computed twice, as vectors and hour by hour: **{'reconciled' if acc['reconciled'] else 'NOT reconciled'}**.")
        with e2:
            st.dataframe(pd.DataFrame({
                "": ["Moving load in time", "Using less energy", "Total"],
                "Cost saving ($)": [acc["cost_from_shifting_usd"], acc["cost_from_less_energy_usd"], acc["cost_savings_usd"]],
                "CO₂ avoided (kg)": [acc["co2_from_shifting_kg"], acc["co2_from_less_energy_kg"], acc["co2_avoided_kg"]],
            }).style.format({"Cost saving ($)": "{:,.2f}", "CO₂ avoided (kg)": "{:,.1f}"}), hide_index=True, width="stretch")
            st.caption("'Using less energy' = energy not used × the day's average price (or carbon intensity). Modelled savings "
                       "for the forecast day, not realised factory savings.")
        with st.expander("Hour-by-hour calculation"):
            h = S.hourly_table(s, r)
            st.dataframe(h.style.format({c: "{:,.3f}" for c in h.columns if c != "hour"}), hide_index=True, width="stretch", height=320)
        st.markdown("---")
        if st.button("💾  Save as a new recommendation for review", type="primary"):
            res = U.execute_revision(run["run_id"], cfg.to_dict(), "studio", "Re-solving with the new configuration")
            U.outcome(res)
            st.page_link("product/p07_recommendations.py", label="Review and approve it", icon=":material/fact_check:")

# ---- 2 what-if --------------------------------------------------------------------------------------
with tab2:
    st.dataframe(pd.DataFrame([
        ("What if electricity prices increase?", "Recalculate cost and schedule"),
        ("What if carbon intensity increases at night?", "Reconsider suitable shifting hours"),
        ("What if only 10% of load is flexible?", "Recalculate within tighter limits"),
        ("What if there is no flexible demand?", "Return the baseline schedule, if feasible"),
        ("What if a machine is unavailable?", "Respect updated equipment restrictions"),
        ("What if the conditions are infeasible?", "Block the recommendation"),
        ("What if the forecast is inaccurate?", "Quantify the effect on the optimization"),
    ], columns=["Question", "Expected system response"]), hide_index=True, width="stretch")
    st.markdown("**What-if scenario analysis**")
    with st.form("whatif"):
        a, b, c = st.columns(3)
        w_flex = a.slider("New flexible load", 0, 40, 10, 5, format="%d%%")
        w_price = b.slider("Price change, all hours", 0.5, 2.0, 1.0, 0.1, format="×%.1f")
        w_even = c.slider("Evening price spike (17:00–20:00)", 1.0, 3.0, 1.0, 0.25, format="×%.2f")
        a, b, c = st.columns(3)
        w_night = a.slider("Night carbon intensity (22:00–05:00)", 0.5, 2.0, 1.0, 0.1, format="×%.1f")
        w_err = b.slider("Forecast perturbation", -30, 30, 0, 5, format="%+d%%")
        w_un = c.multiselect("Machine unavailable", list(range(24)), format_func=lambda h: f"{h:02d}:00")
        a, b = st.columns(2)
        w_min = a.number_input("Minimum operating load (kWh)", 0.0, 1e7, float(base_cfg.min_load_kwh))
        w_max = b.number_input("Maximum permitted load (kWh)", 0.0, 1e7, float(base_cfg.max_load_kwh))
        go_w = st.form_submit_button("▶  Re-solve scenario", type="primary", width="stretch")
    new = S.FacilityConfig.from_dict({**base_cfg.to_dict(), "flexible_pct": float(w_flex), "price_multiplier": w_price,
                                      "evening_price_multiplier": w_even, "night_carbon_multiplier": w_night,
                                      "forecast_perturbation_pct": float(w_err), "unavailable_hours": [int(h) for h in w_un],
                                      "min_load_kwh": w_min, "max_load_kwh": w_max})
    if go_w or st.session_state.get("whatif_done"):
        st.session_state["whatif_done"] = True
        s0, r0, a0, _ = solve(base_cfg)
        s1, r1, a1, ck1 = solve(new)
        L, R = st.columns(2)
        for col, title, cf, rr, aa in ((L, "Original configuration", base_cfg, r0, a0), (R, "New configuration", new, r1, a1)):
            with col:
                if rr["status"] == "OPTIMAL":
                    col.markdown(f'<div class="panel"><div class="ph">{title}{U.pill("OPTIMAL", "Feasible")}</div><div class="tx"><div>'
                                 f'Flexible load {cf.flexible_pct:.0f}%<br>Cost &#36;{aa["optimized_cost_usd"]:,.2f} '
                                 f'(saves {aa["cost_savings_pct"]:.1f}%)<br>CO₂ {aa["optimized_co2_kg"]:,.0f} kg '
                                 f'(saves {aa["co2_reduction_pct"]:.1f}%)<br>Energy {aa["energy_change_pct"]:+.1f}%</div></div></div>',
                                 unsafe_allow_html=True)
                else:
                    col.markdown(f'<div class="blocked"><div class="ph">{title}: recommendation blocked</div><p>{" ".join(rr["reasons"])}</p>'
                                 '<p>No schedule is released for approval until the configuration is corrected.</p></div>',
                                 unsafe_allow_html=True)
        if r1["status"] == "OPTIMAL":
            st.plotly_chart(U.schedule_chart(s1["X0"], r1["x"], s1["p"], "New scenario: before and after", 340,
                                             extra=[("Original-configuration plan", r0["x"], "#64748b")] if r0["status"] == "OPTIMAL" else None),
                            width="stretch")
            if w_err != 0 and not np.isnan(d["actual"]).any():
                m = S.apply_to_actual(new, s1, r1, d["actual"], d["price"], d["carbon"])
                if m:
                    st.markdown(f'<div class="card"><div class="ph">Effect of the forecast error</div><p>Planned on a forecast that is {w_err:+d}% off, '
                                f'then applied to the real load: real saving <b>&#36;{m["real"]["cost_savings_usd"]:,.2f}</b> against '
                                f'&#36;{m["ideal"]["cost_savings_usd"]:,.2f} with a perfect forecast; every limit held on the real load: '
                                f'<b>{"yes" if m["limits_ok"] else "no"}</b>.</p></div>', unsafe_allow_html=True)
        if w_flex == 0 and r1["status"] == "OPTIMAL":
            st.caption("With no flexible demand only the batch reactor can still move; untick 'Batch start may move' in the "
                       "studio to get exactly the original schedule.")

# ---- 3 sensitivity ----------------------------------------------------------------------------------------
with tab3:
    st.markdown("How changing the engineering assumptions changes the result, for this run's forecast day. Each row is a "
                "separate optimization.")
    sens = S.sensitivity(base_cfg, d["load"], d["price"], d["carbon"])
    show = sens.copy()
    show.columns = [c.replace("_", " ").replace("pct", "%").replace("usd", "($)").replace("kg", "(kg)").capitalize() for c in show.columns]
    st.dataframe(show.style.format({c: "{:,.2f}" for c in show.columns if show[c].dtype.kind == "f"}), hide_index=True, width="stretch")
    ok = sens[sens.status == "OPTIMAL"]
    if ok.empty:
        st.info("Every scenario is infeasible with this run's operating limits.")
        st.stop()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=ok["scenario"], y=ok["cost_saving_pct"], name="Cost saving %", marker_color=U.AMBER))
    fig.add_trace(go.Bar(x=ok["scenario"], y=ok["co2_reduction_pct"], name="CO₂ reduction %", marker_color="#0f766e"))
    fig.update_layout(title="Savings by scenario", barmode="group", yaxis_title="%")
    st.plotly_chart(U.style(fig, 360), width="stretch")
    st.caption("Baseline = 0% flexibility, fixed batch, no energy band: the optimizer returns the original schedule. "
               "Energy-neutral = the day's total energy may not change, so every saving comes from moving load.")

# ---- 4 mathematics ---------------------------------------------------------------------------------------
with tab4:
    st.latex(r"\min_{y,\,s}\; J=\alpha\,\frac{\sum_t P_t x_t}{P_{\mathrm{ref}}}+\beta\,\frac{\sum_t I_t x_t}{C_{\mathrm{ref}}},\qquad x_t=y_t+b_t")
    st.latex(r"P_{\mathrm{ref}}=\textstyle\sum_t X^0_t\cdot\overline{|P|}>0,\qquad C_{\mathrm{ref}}=\sum_t I_t X^0_t>0")
    st.markdown("Positive reference scales keep the objective valid when wholesale prices are zero or negative. "
                "α/β are the cost/carbon priorities (they sum to 1).")
    st.latex(r"""\begin{aligned}
&x_t \ge L_{\min},\quad x_t \le L_{\max},\quad x_t \le L_{\mathrm{peak}},\quad |x_t-x_{t-1}|\le R &&\text{(1–4) operating limits}\\
&(1-f)N_t \le y_t \le (1+f)N_t &&\text{(5) hourly flexibility}\\
&(1-\tau)\textstyle\sum_t N_t \le \sum_t y_t \le (1+\tau)\sum_t N_t &&\text{(6–7) energy band / production proxy}\\
&b_t = P_B\textstyle\sum_{k\le t<k+D} s_k,\;\; \sum_k s_k = 1,\;\; s_k\in\{0,1\} &&\text{(8) batch completion}\\
&y_t \le N_t,\;\; b_t = 0 \;\; \text{for unavailable hours} &&\text{(9) equipment availability}
\end{aligned}""")
    st.markdown("N = forecast load without the batch, f = flexible share, τ = energy band, P_B and D = batch power and duration, "
                "s_k = 1 if the batch starts at hour k. With a movable batch this is a mixed-integer linear program (HiGHS); "
                "otherwise a linear program (Clarabel). Keeping daily energy in the band is a proxy for production; only the "
                "batch has an explicit completion requirement.")

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from dashboard import product_ui as U
from src.product import pipeline as P
from src.product import scheduler as S
from src.product import store
from src.utils import config as C

U.page("06", "Safety and validation", "Safety and validation",
       "Every recommendation is re-checked against each operating limit from its own numbers. Infeasible conditions are "
       "blocked. Below: a failure demonstration, the six engineering experiments, and the proposal targets.")

run = U.pick_run("safety_run", only=("COMPLETED", "BLOCKED", "HOLD"))
ck = store.frame(run["payload"].get("checks"))
cands_s = run["payload"].get("candidates") or []
if cands_s:
    st.subheader("Per-candidate verification: nominal limits vs stress scenarios")
    st.caption(
        "Every candidate (P1, P2, P3) receives fresh nominal Safety checks and fresh Risk stress-scenario results keyed "
        "by its SHA-256 fingerprint. Earlier candidates' verdicts are marked SUPERSEDED and never carry over."
    )
    for c_item in cands_s:
        cid = c_item["candidate_id"]
        sv = c_item.get("safety_verdict") or {}
        rv = c_item.get("risk_verdict") or {}
        is_sup = bool(sv.get("superseded") or rv.get("superseded") or c_item.get("status") == "SUPERSEDED")
        sup_pill = U.pill("SUPERSEDED", "SUPERSEDED") if is_sup else U.pill(
            "PASS" if (sv.get("passed") and rv.get("passed")) else "HOLD",
            c_item.get("status", "ACTIVE"),
        )
        with st.expander(
            f"{cid} · fingerprint {str(c_item.get('fingerprint', ''))[:12]} · "
            f"Nominal: {'PASS' if sv.get('passed') else 'FAIL'} ({sv.get('passed_count', 0)}/{sv.get('total_count', 0)}) · "
            f"Stress: {rv.get('passed_scenarios', 0)}/{rv.get('n_scenarios', 0)} ({rv.get('pass_rate', 0.0):.0%})"
            + (" · SUPERSEDED" if is_sup else ""),
            expanded=not is_sup,
        ):
            st.markdown(f"**Candidate status:** {sup_pill} · **Restrictions:** `{c_item.get('restrictions') or 'none'}`", unsafe_allow_html=True)
            c_nom, c_str = st.columns(2)
            with c_nom:
                st.markdown("**Nominal deterministic safety checks**")
                c_ck = store.frame(sv.get("checks"))
                if not c_ck.empty:
                    st.markdown(U.checks_panel(c_ck, f"{cid} nominal checks" + (" (SUPERSEDED)" if is_sup else "")), unsafe_allow_html=True)
                else:
                    st.info("No nominal checks recorded for this candidate.")
            with c_str:
                st.markdown("**Stress-scenario results (Risk & Uncertainty Agent)**")
                if rv:
                    st.markdown(
                        f'<div class="card"><div class="ph">{cid} stress test '
                        f'{U.pill("SUPERSEDED", "SUPERSEDED") if is_sup else U.pill("PASS" if rv.get("passed") else "WARN", "PASS" if rv.get("passed") else "CHALLENGED")}</div>'
                        f'<p><b>Passed:</b> {rv.get("passed_scenarios", 0)}/{rv.get("n_scenarios", 0)} scenarios '
                        f'({rv.get("pass_rate", 0.0):.0%}; criterion ≥ {rv.get("min_scenario_pass_rate", 0.80):.0%})</p>'
                        f'<p>{html.escape(str(rv.get("summary", "")))}</p></div>',
                        unsafe_allow_html=True,
                    )
                    if rv.get("failing_hours"):
                        st.markdown("**Shift-induced stress failures**")
                        fh_df = pd.DataFrame(rv["failing_hours"])[
                            ["hour", "limit_type", "worst_actual_kwh", "limit_kwh", "worst_excess_kwh", "n_failing_scenarios"]
                        ]
                        fh_df["hour"] = fh_df["hour"].map(lambda h: f"{int(h):02d}:00")
                        fh_df.columns = ["Hour", "Limit", "Worst kWh", "Cap kWh", "Excess kWh", "Fail sc."]
                        st.dataframe(fh_df, hide_index=True, width="stretch")
                    if rv.get("baseline_failures"):
                        st.markdown("**Unshifted baseline stress failures (shifting cannot fix)**")
                        bf_df = pd.DataFrame(rv["baseline_failures"])[
                            ["hour", "limit_type", "worst_actual_kwh", "limit_kwh", "worst_excess_kwh", "n_failing_scenarios"]
                        ]
                        bf_df["hour"] = bf_df["hour"].map(lambda h: f"{int(h):02d}:00")
                        bf_df.columns = ["Hour", "Limit", "Worst kWh", "Cap kWh", "Excess kWh", "Fail sc."]
                        st.dataframe(bf_df, hide_index=True, width="stretch")
                else:
                    st.info("No stress-scenario verdict recorded.")
a, b = st.columns([1.3, 1], gap="large")
with a:
    if not ck.empty:
        st.markdown(U.checks_panel(ck), unsafe_allow_html=True)
    st.markdown('<p class="muted">This is <b>operating constraint validation</b>: the schedule is checked against the configured '
                'limits. It does not certify chemical process safety, and keeping daily energy within the band is only a proxy '
                'for production output; the batch reactor has an explicit completion check.</p>', unsafe_allow_html=True)
with b:
    st.markdown("**Failure demonstration**")
    st.markdown('<p class="muted">Enter operating limits that cannot be met together. The pipeline re-runs on this run\'s '
                'forecast, the Constraint safety agent blocks the recommendation, and the blocked run is recorded.</p>',
                unsafe_allow_html=True)
    cfg0 = S.FacilityConfig.from_dict(run["payload"]["config"])
    with st.form("fail"):
        test = st.selectbox("Scenario", ["Minimum load above maximum load", "Peak cap below minimum load",
                                         "Batch longer than its window", "Forecast load above the equipment maximum",
                                         "Custom limits"])
        mn = st.number_input("Minimum operating load (kWh)", 0.0, 1e7, float(round(cfg0.max_load_kwh * 1.2, 0)))
        mx = st.number_input("Maximum permitted load (kWh)", 0.0, 1e7, float(round(cfg0.max_load_kwh, 0)))
        go_f = st.form_submit_button("⚠  Run infeasible scenario", width="stretch")
    if go_f:
        new = cfg0.to_dict()
        if test == "Minimum load above maximum load" or test == "Custom limits":
            new.update(min_load_kwh=mn, max_load_kwh=mx)
        elif test == "Peak cap below minimum load":
            new.update(peak_cap_kwh=cfg0.min_load_kwh * 0.5)
        elif test == "Batch longer than its window":
            new.update(batch_enabled=True, batch_duration_h=6, batch_earliest_start=1, batch_latest_finish=4)
        else:
            load = np.asarray(run["payload"]["day"]["load"], float)
            new.update(max_load_kwh=float(load.max() * 0.6), peak_cap_kwh=float(load.max() * 0.6), flexible_pct=0.0)
        res = U.execute_revision(run["run_id"], new, "safety-test", "Safety test run")
        U.outcome(res)

# ---- experiments ---------------------------------------------------------------------------------
st.subheader("Engineering experiments")
p = run["payload"]
e = st.tabs(["1 · Model benchmarking", "2 · Flexibility", "3 · Cost vs carbon", "4 · Safety testing",
             "5 · Forecast error", "6 · Multi-day testing"])
with e[0]:
    st.markdown("**Does XGBoost outperform conventional forecasting?**")
    if p.get("forecast"):
        bm = store.frame(p["forecast"]["benchmark"])
        st.dataframe(bm.style.format({c: "{:.2f}" for c in bm.columns if c != "model"}), hide_index=True, width="stretch")
        st.markdown(("Yes" if p["forecast"]["beats_baseline"] else "No") + f": on the 14 held-out days before this run's "
                    f"forecast day, XGBoost {'beats' if p['forecast']['beats_baseline'] else 'does not beat'} the best simple "
                    f"rule ({p['forecast']['best_simple'].lower()}).")
    mt = D.load_csv(C.MODEL_METRICS_FILE)
    if not mt.empty:
        st.markdown("Main study, 71 unseen test days (steel plant 2018):")
        st.dataframe(mt[mt.role != "ablation"][["model", "MAE", "RMSE", "WAPE_pct", "R2"]].round(3), hide_index=True, width="stretch")
with e[1]:
    st.markdown("**How does shiftable demand affect savings?**")
    sens = store.frame(p.get("sensitivity"))
    if "cost_saving_pct" not in sens:
        st.info("This run's configuration is infeasible, so there are no savings to compare. Pick a completed run.")
        sens = pd.DataFrame()
    if not sens.empty:
        flex = sens[sens.scenario.isin(["Baseline (no optimization)", "Conservative", "Standard", "High flexibility"])]
        fig = go.Figure(go.Scatter(x=flex.flexible_pct, y=flex.cost_saving_pct, mode="lines+markers", name="Cost saving %",
                                   line=dict(color=U.AMBER, width=3)))
        fig.add_trace(go.Scatter(x=flex.flexible_pct, y=flex.co2_reduction_pct, mode="lines+markers", name="CO₂ reduction %",
                                 line=dict(color="#0f766e", width=3)))
        fig.update_layout(title="This run's day", xaxis_title="Flexible share (%)", yaxis_title="%")
        st.plotly_chart(U.style(fig, 320), width="stretch")
    ss = D.load_csv(C.OPT_DIR / "shiftable_share_sensitivity.csv")
    if not ss.empty:
        st.markdown("Main study, average over 71 test days:")
        st.dataframe(ss[["shiftable_share_pct", "cost_saving_pct_mean", "co2_reduction_pct_mean", "constraint_pass_rate_pct"]].round(2),
                     hide_index=True, width="stretch")
with e[2]:
    st.markdown("**What is the trade-off between cost and carbon?**")
    if not sens.empty:
        obj = sens[sens.scenario.isin(["Cost priority", "Standard", "Carbon priority", "Energy-neutral"])]
        st.dataframe(obj[["scenario", "objective", "cost_saving_pct", "co2_reduction_pct", "energy_change_pct"]].round(2),
                     hide_index=True, width="stretch")
    sm = D.load_csv(C.SCENARIO_SUMMARY_FILE)
    if not sm.empty:
        st.markdown("Main study, 71 test days:")
        st.dataframe(sm[sm.baseline_type == "actual"][["scenario", "cost_savings_pct_mean", "co2_reduction_pct_mean",
                                                        "days_all_constraints_pass"]].round(2), hide_index=True, width="stretch")
with e[3]:
    st.markdown("**Does the system detect infeasible schedules?**")
    runs = store.list_runs(500)
    tests = runs[runs.status == "BLOCKED"] if not runs.empty else runs
    st.markdown(f"Blocked runs recorded so far: **{len(tests)}**. None of them was released for approval.")
    if len(tests):
        t = tests[["run_id", "created_utc", "source", "status_detail", "approval_status"]].head(15).copy()
        t.columns = ["Run", "Created (UTC)", "Source", "Why blocked", "Approval"]
        st.dataframe(t, hide_index=True, width="stretch")
    cfg0 = S.FacilityConfig.from_dict(p["config"])
    d = P.day_inputs(run)
    quick = []
    for name, upd in [("0% flexibility, fixed batch", dict(flexible_pct=0.0, batch_movable=False)),
                      ("Minimum load above maximum", dict(min_load_kwh=cfg0.max_load_kwh * 1.2)),
                      ("Peak cap below minimum load", dict(peak_cap_kwh=cfg0.min_load_kwh * .5)),
                      ("Batch longer than its window", dict(batch_duration_h=6, batch_earliest_start=1, batch_latest_finish=4))]:
        c = S.FacilityConfig.from_dict({**cfg0.to_dict(), **upd})
        s = S.day_signals(c, d["load"], d["price"], d["carbon"])
        r = S.solve(c, s)
        same = r["status"] == "OPTIMAL" and np.allclose(r["x"], s["X0"], atol=1e-3)
        quick.append({"Test": name, "Result": r["status"], "Returns original schedule": "yes" if same else "no",
                      "Detail": " ".join(r["reasons"])[:140] if r["reasons"] else "feasible"})
    st.markdown("Automatic checks on this run's day (solved live):")
    st.dataframe(pd.DataFrame(quick), hide_index=True, width="stretch")
with e[4]:
    st.markdown("**How does prediction uncertainty affect savings?**")
    m = p.get("measured")
    acc = p.get("accounting")
    if m and acc:
        t = pd.DataFrame([
            ("Unoptimized baseline", 0.0, "-"),
            ("Schedule from predicted demand (promised)", acc["cost_savings_usd"], "on the forecast"),
            ("Same schedule applied to the real day", m["real"]["cost_savings_usd"], "measured, limits " + ("held" if m["limits_ok"] else "broken")),
            ("Perfect knowledge of actual demand (theoretical)", m["ideal"]["cost_savings_usd"] if m["ideal"] else float("nan"), "upper benchmark"),
        ], columns=["Schedule", "Cost saving ($)", "Note"])
        st.dataframe(t.style.format({"Cost saving ($)": "{:,.2f}"}), hide_index=True, width="stretch")
    else:
        st.info("This run forecasts a day after the data ends, so the real load is not known yet.")
    rs = D.load_csv(C.REALISED_SUMMARY_FILE)
    if not rs.empty:
        st.markdown("Main study, 71 test days (mean per day):")
        st.dataframe(rs[["scenario", "execution", "promised_cost_savings_usd_per_day", "realised_cost_savings_usd_per_day",
                         "perfect_cost_savings_usd_per_day", "share_of_perfect_saving_captured_pct", "days_all_limits_held_pct"]].round(2),
                     hide_index=True, width="stretch")
with e[5]:
    st.markdown("**Are the results consistent across unseen days?**")
    sm = D.load_csv(C.SCENARIO_SUMMARY_FILE)
    if not sm.empty:
        r_ = sm[(sm.baseline_type == "actual")][["scenario", "days", "cost_savings_pct_mean", "cost_savings_pct_std",
                                                  "co2_reduction_pct_mean", "co2_reduction_pct_std", "days_with_cost_saving",
                                                  "days_all_constraints_pass"]]
        st.dataframe(r_.round(2), hide_index=True, width="stretch")
        st.caption("Average and variability over all 71 held-out test days, not the best day.")

# ---- targets ----------------------------------------------------------------------------------------
st.subheader("Proposal targets vs. current results")
mt = D.load_csv(C.MODEL_METRICS_FILE)
sm = D.load_csv(C.SCENARIO_SUMMARY_FILE)
if not mt.empty and not sm.empty:
    xg = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
    act = sm[sm.baseline_type == "actual"].set_index("scenario")
    bal, neu = act.loc["balanced"], act.loc["balanced_energy_neutral"]
    sb = D.load_csv(C.OPT_DIR / "solver_benchmark.csv")
    ms = float(sb.loc[sb.solver == "CLARABEL", "median_solve_ms"].iloc[0]) if not sb.empty else float("nan")
    t = pd.DataFrame([
        ("Forecasting MAPE", "≤ 9.7%", "45.4%", f"{xg['MAPE_pct']:.1f}% (WAPE {xg['WAPE_pct']:.1f}%)", "Not met"),
        ("Forecast R²", "≥ 0.91", "0.30", f"{xg['R2']:.2f}", "Not met"),
        ("Electricity cost savings", "12–18%", "6.85%", f"{bal['cost_savings_pct_mean']:.1f}% per day", "Not met"),
        ("CO₂ avoided from shifting", "≥ 85 kg/day", "134 kg/day", f"{neu['co2_avoided_kg_per_day']:.0f} kg/day "
                                                                   f"({bal['co2_avoided_kg_per_day']:.0f} kg/day balanced)", "Not met"),
        ("Constraint compliance", "100%", "100%", f"{bal['days_all_constraints_pass']:.0f}% of days", "Met"),
        ("Optimization solve time", "< 100 ms", "4–5 ms", f"{ms:.1f} ms median", "Met"),
    ], columns=["Metric", "Proposal target", "Earlier result (quoted in the roadmap)", "Current result (steel plant, 71 days)", "Assessment"])
    st.dataframe(t.style.map(lambda v: "color:#15803d;font-weight:600" if v == "Met" else ("color:#b91c1c;font-weight:600" if v == "Not met" else ""),
                             subset=["Assessment"]), hide_index=True, width="stretch")
    st.caption("Earlier results are as quoted in the review roadmap from the first version (household power data with simulated "
               "prices); they were not re-verified and are kept for comparison only. The current results come from the real steel plant with real German market data. "
               "Missing a target is reported, not hidden.")

"""Learning Lab / Closed-Loop Simulator page (UI-5, AG-4.2, AG-4.3, GR-10)."""
from __future__ import annotations

import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import product_ui as U
from src.agents_core import simulate as SIM

U.page(
    "09",
    "Learning lab",
    "Learning lab & closed-loop simulator",
    "Replay historical days sequentially with strict no-leakage walk-forward evaluation (< D). "
    "Watch the Forecasting ensemble, Accountability calibration model, and Preference contextual bandit "
    "learn from realised outcomes and simulated engineer feedback — always compared side-by-side "
    "against the fixed Phase 1 baseline on the exact same days and seed.",
)

eng_cfg = SIM.load_engineer_config()
profiles = eng_cfg["profiles"]
_sim_exp_id = (st.session_state.get("sim_last_result") or {}).get("exp_id") or "SIM-ISOLATED"
U.run_context_strip(experiment_id=_sim_exp_id)

st.markdown(
    f'<div class="warnbox"><b>SIMULATED EVALUATION DISCLOSURE</b> {U.pill("WARN", "Simulated Engineer")}<br>'
    f'{html.escape(eng_cfg["disclosure"])} Loaded from <code>src/agents_core/sim_engineer_config.json</code>. '
    "Every simulation writes to an isolated experiment SQLite database and never alters operational runs.</div>",
    unsafe_allow_html=True,
)

# ---- 1 Configuration ---------------------------------------------------------------------------
left, right = st.columns([1.15, 1], gap="large")
with left:
    st.subheader("1 · Simulation setup")
    c1, c2 = st.columns(2)
    plant_keys = list(SIM.PLANTS)
    plant = c1.selectbox(
        "Industrial plant dataset",
        plant_keys,
        index=0,
        format_func=lambda k: f"{k} — {SIM.PLANTS[k][0]}",
    )
    days = c2.slider("Simulated days", 15, 120, 30, 5)
    c3, c4, c5 = st.columns(3)
    warmup = c3.slider("Warm-up days", 30, 60, 60, 5, help="Used strictly before day 1 to initialize limits & models.")
    seed = c4.number_input("Random seed", min_value=0, max_value=99999, value=1, step=1)
    cadence = c5.slider(
        "Retrain cadence (days)",
        3,
        14,
        7,
        1,
        help="Simulations retrain on this schedule plus immediately on Page-Hinkley drift (live UI runs always train fresh).",
    )

with right:
    st.subheader("2 · Simulated engineer preferences (SIMULATED)")
    prof_key = st.selectbox(
        "Simulated engineer profile",
        list(profiles),
        index=list(profiles).index(eng_cfg["default_profile"]),
        format_func=lambda k: profiles[k]["label"],
    )
    prof = profiles[prof_key]
    st.caption(prof["description"])
    e1, e2, e3 = st.columns(3)
    ov_flex = e1.slider("Max flexibility %", 10, 35, int(prof["max_flexible_pct"]), 5, format="%d%%")
    ov_min_sav = e2.slider("Min saving %", 0.0, 5.0, float(prof["min_promised_saving_pct"]), 0.5, format="%.1f%%")
    ov_noise = e3.slider("Decision noise %", 0, 25, int(round(prof["noise_rate"] * 100)), 1, format="%d%%")

    pref_table = pd.DataFrame(
        [
            ("Identity", "SIMULATED (config: src/agents_core/sim_engineer_config.json)"),
            ("Max flexibility / peak shift", f"{ov_flex}% flex · {prof['max_peak_shift_pct']:.0f}% peak shift"),
            ("Weekday preferred modes", ", ".join(prof["weekday_preferred_modes"])),
            ("Weekend preferred modes", ", ".join(prof["weekend_preferred_modes"])),
            ("Min promised saving", f"{ov_min_sav:.1f}%"),
            ("Random decision noise", f"{ov_noise}%"),
        ],
        columns=["Simulated preference parameter", "Value"],
    )
    st.dataframe(pref_table, hide_index=True, width="stretch")

run_btn = st.button("▶  Run closed-loop simulation (Adaptive vs Fixed Phase 1)", type="primary", width="stretch")

if run_btn:
    prog = st.progress(0, text="Initializing isolated simulation database and warm-up baseline...")
    overrides = {
        "max_flexible_pct": float(ov_flex),
        "min_promised_saving_pct": float(ov_min_sav),
        "noise_rate": float(ov_noise) / 100.0,
    }

    def _on_day(done: int, total: int, row: dict) -> None:
        prog.progress(
            done / max(total, 1),
            text=(
                f"Day {done}/{total} ({row['date']}) · "
                f"WAPE {row['adapt_wape_pct']:.1f}% vs base {row['base_wape_pct']:.1f}% · "
                f"arm {row['chosen_arm']} ({'approved' if row['adapt_approved'] else 'rejected'})"
            ),
        )

    res = SIM.run_simulation(
        plant=plant,
        days=int(days),
        warmup_days=int(warmup),
        seed=int(seed),
        profile_name=prof_key,
        engineer_overrides=overrides,
        retrain_cadence_days=int(cadence),
        progress_cb=_on_day,
        save_artifacts=True,
    )
    prog.empty()
    st.session_state["sim_result"] = res

res = st.session_state.get("sim_result")
if res is None:
    st.info("Configure a plant and simulated engineer profile above, then click **Run closed-loop simulation**.")
    st.stop()

sm = res["summary"]
df: pd.DataFrame = res["daily"]
a, b = sm["adaptive"], sm["baseline"]

# ---- 2 Headline KPIs (Honest Comparison, GR-10) ------------------------------------------------
st.subheader("3 · Adaptive learning agents vs. fixed Phase 1 baseline")
wape_delta = a["mean_wape_pct"] - b["mean_wape_pct"]
cov_err_delta = a["cov80_err_pts"] - b["cov80_err_pts"]
cal_delta = a["calibrated_promise_mae_usd"] - a["raw_promise_mae_usd"]
appr_delta = a["approval_rate_pct"] - b["approval_rate_pct"]
appr_sav_delta = a["mean_approved_saving_usd"] - b["mean_approved_saving_usd"]
regret_delta = a["cumulative_regret"] - b["cumulative_regret"]

U.kpis(
    [
        (
            "Forecast WAPE",
            f"{a['mean_wape_pct']:.2f}%",
            f"Fixed Phase 1: {b['mean_wape_pct']:.2f}% ({wape_delta:+.2f} pts)",
            "good" if wape_delta < 0 else "warn",
        ),
        (
            "80% coverage error |cov-80|",
            f"{a['cov80_err_pts']:.1f} pts",
            f"Raw {a['cov80_pct']:.1f}% (95%: {a['cov95_pct']:.1f}%) · Base err: {b['cov80_err_pts']:.1f} pts ({cov_err_delta:+.1f})",
            "good" if cov_err_delta < 0 else "warn",
        ),
        (
            "Promise calibration MAE",
            f"&#36;{a['calibrated_promise_mae_usd']:.2f}",
            f"Raw: &#36;{a['raw_promise_mae_usd']:.2f} ({cal_delta:+.2f}) · Base: &#36;{b['promise_mae_usd']:.2f}",
            "good" if cal_delta < 0 else "warn",
        ),
        (
            "Approved saving (realised)",
            f"&#36;{a['mean_approved_saving_usd']:.2f}/d",
            f"Fixed Phase 1: &#36;{b['mean_approved_saving_usd']:.2f}/d ({appr_sav_delta:+.2f}) · only approved days",
            "good" if appr_sav_delta >= 0 else "warn",
        ),
        (
            "Simulated approval",
            f"{a['approval_rate_pct']:.1f}%",
            f"1st->2nd half: {a['approval_first_half_pct']:.0f}%->{a['approval_second_half_pct']:.0f}% · Base: {b['approval_rate_pct']:.1f}%",
            "good" if appr_delta >= 0 else "warn",
        ),
        (
            "Cumulative regret",
            f"{a['cumulative_regret']:.2f}",
            f"Fixed Phase 1: {b['cumulative_regret']:.2f} ({regret_delta:+.2f}) · {sm['runtime_seconds']:.1f} s",
            "good" if regret_delta < 0 else "warn",
        ),
    ]
)

# Honest comparison table (GR-10)
comp = pd.DataFrame(
    [
        ("Forecast WAPE (%) — lower is better", b["mean_wape_pct"], a["mean_wape_pct"], a["mean_wape_pct"] - b["mean_wape_pct"]),
        ("80% Coverage Error |cov - 80| (pts) — lower is better", b["cov80_err_pts"], a["cov80_err_pts"], a["cov80_err_pts"] - b["cov80_err_pts"]),
        ("Promise Error MAE ($/day) — lower is better", b["promise_mae_usd"], a["calibrated_promise_mae_usd"], a["calibrated_promise_mae_usd"] - b["promise_mae_usd"]),
        ("Realised Saving, all days ($/day)", b["mean_realised_saving_usd"], a["mean_realised_saving_usd"], a["mean_realised_saving_usd"] - b["mean_realised_saving_usd"]),
        ("Approved Realised Saving ($/day) — higher is better", b["mean_approved_saving_usd"], a["mean_approved_saving_usd"], a["mean_approved_saving_usd"] - b["mean_approved_saving_usd"]),
        ("Realised CO2 Avoided (kg/day)", b["mean_realised_co2_kg"], a["mean_realised_co2_kg"], a["mean_realised_co2_kg"] - b["mean_realised_co2_kg"]),
        ("Real-Day Limits Held (%)", b["limits_ok_pct"], a["limits_ok_pct"], a["limits_ok_pct"] - b["limits_ok_pct"]),
        ("Simulated Approval Rate (%)", b["approval_rate_pct"], a["approval_rate_pct"], a["approval_rate_pct"] - b["approval_rate_pct"]),
        ("Cumulative Regret — lower is better", b["cumulative_regret"], a["cumulative_regret"], a["cumulative_regret"] - b["cumulative_regret"]),
    ],
    columns=["Metric", "Fixed Phase 1 Baseline", "Adaptive Learning Agents", "Delta (Adaptive - Base)"],
)
st.dataframe(
    comp.style.format({"Fixed Phase 1 Baseline": "{:.2f}", "Adaptive Learning Agents": "{:.2f}", "Delta (Adaptive - Base)": "{:+.2f}"}),
    hide_index=True,
    width="stretch",
)

# ---- 3 Learning Curves -------------------------------------------------------------------------
t1, t2, t3, t4 = st.tabs(
    [
        "1 · Forecast error, weights & drift",
        "2 · Promise calibration",
        "3 · Approval rate & regret (SIMULATED)",
        "4 · Realised savings & policy versions",
    ]
)

win = min(7, max(len(df) // 4, 2))

with t1:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["base_wape_pct"].rolling(win, min_periods=1).mean(),
            name=f"Fixed Phase 1 XGBoost ({win}d rolling WAPE)",
            line=dict(color=U.GREY, width=2.2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["adapt_wape_pct"].rolling(win, min_periods=1).mean(),
            name=f"Adaptive Hedge Ensemble ({win}d rolling WAPE)",
            line=dict(color=U.BLUE, width=2.8),
        )
    )
    drifts = df[df["drift_detected"] == 1]
    if not drifts.empty:
        fig.add_trace(
            go.Scatter(
                x=drifts["date"],
                y=drifts["adapt_wape_pct"].rolling(win, min_periods=1).mean(),
                mode="markers",
                name="Page-Hinkley drift detected",
                marker=dict(color=U.RED, size=10, symbol="diamond"),
            )
        )
    fig.update_layout(title="Rolling forecast error (WAPE %, lower is better)", yaxis_title="WAPE (%)")
    st.plotly_chart(U.style(fig, 340), width="stretch")

    # Ensemble weight trajectory
    w_df = pd.DataFrame(df["weights"].tolist())
    w_df["date"] = df["date"].values
    fig_w = go.Figure()
    for col in [c for c in w_df.columns if c != "date"]:
        fig_w.add_trace(go.Scatter(x=w_df["date"], y=w_df[col] * 100.0, mode="lines", name=col, stackgroup="one"))
    fig_w.update_layout(title="Hedge online ensemble weights over time (%)", yaxis_title="Weight (%)", yaxis_range=[0, 100])
    st.plotly_chart(U.style(fig_w, 300), width="stretch")
    st.caption(
        f"Conformal 80% coverage: {a['cov80_pct']:.1f}% (Fixed Phase 1 empirical holdout: {b['cov80_pct']:.1f}%). "
        f"Conformal 95% coverage: {a['cov95_pct']:.1f}%. Drift events: {a['drift_events']}."
    )

with t2:
    fig_c = go.Figure()
    fig_c.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["adapt_raw_promise_err_usd"].rolling(win, min_periods=1).mean(),
            name="Adaptive raw promise error ($/day)",
            line=dict(color=U.AMBER, width=2.2, dash="dash"),
        )
    )
    fig_c.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["adapt_cal_promise_err_usd"].rolling(win, min_periods=1).mean(),
            name="Adaptive calibrated promise error ($/day)",
            line=dict(color=U.GREEN, width=2.8),
        )
    )
    fig_c.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["base_promise_err_usd"].rolling(win, min_periods=1).mean(),
            name="Fixed Phase 1 promise error ($/day)",
            line=dict(color=U.GREY, width=1.8, dash="dot"),
        )
    )
    fig_c.update_layout(title=f"Promise-reality error ({win}d rolling MAE, lower is better)", yaxis_title="Absolute error ($/day)")
    st.plotly_chart(U.style(fig_c, 340), width="stretch")

    fig_t = go.Figure()
    fig_t.add_trace(go.Scatter(x=df["date"], y=df["adapt_trust_factor"], name="Learned trust factor", line=dict(color=U.BLUE, width=2.4)))
    fig_t.add_hline(y=1.0, line_dash="dot", line_color=U.GREY)
    fig_t.update_layout(title="Accountability Agent learned trust factor (realised / promised)", yaxis_title="Trust factor")
    st.plotly_chart(U.style(fig_t, 260), width="stretch")

with t3:
    c_l, c_r = st.columns(2)
    with c_l:
        fig_a = go.Figure()
        fig_a.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["base_approved"].expanding().mean() * 100.0,
                name="Fixed Phase 1 defaults (cumulative %)",
                line=dict(color=U.GREY, width=2.2, dash="dash"),
            )
        )
        fig_a.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["adapt_approved"].expanding().mean() * 100.0,
                name="Preference Bandit (cumulative %)",
                line=dict(color=U.GREEN, width=2.8),
            )
        )
        fig_a.update_layout(title="Simulated engineer approval rate (%)", yaxis_title="Approval rate (%)", yaxis_range=[0, 105])
        st.plotly_chart(U.style(fig_a, 340), width="stretch")
    with c_r:
        fig_r = go.Figure()
        fig_r.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["cum_regret_base"],
                name="Fixed Phase 1 cumulative regret",
                line=dict(color=U.GREY, width=2.2, dash="dash"),
            )
        )
        fig_r.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["cum_regret_adapt"],
                name="Preference Bandit cumulative regret",
                line=dict(color=U.BLUE, width=2.8),
            )
        )
        fig_r.update_layout(title="Cumulative preference regret (lower is better)", yaxis_title="Cumulative regret")
        st.plotly_chart(U.style(fig_r, 340), width="stretch")

    arm_counts = df.groupby("chosen_arm").agg(
        days=("day_index", "count"),
        exploratory_days=("exploratory", "sum"),
        approval_rate_pct=("adapt_approved", lambda s: s.mean() * 100.0),
        mean_realised_usd=("adapt_realised_usd", "mean"),
    ).reset_index()
    st.dataframe(
        arm_counts.style.format({"approval_rate_pct": "{:.1f}%", "mean_realised_usd": "${:.2f}"}),
        hide_index=True,
        width="stretch",
    )
    st.caption("All approvals and regret figures on this tab come from the configured SIMULATED engineer profile.")

with t4:
    s_l, s_r = st.columns(2)
    with s_l:
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["base_approved_saving_usd"].cumsum(),
                name="Fixed Phase 1 cumulative approved saving ($)",
                line=dict(color=U.GREY, width=2.2, dash="dash"),
            )
        )
        fig_s.add_trace(
            go.Scatter(
                x=df["date"],
                y=df["adapt_approved_saving_usd"].cumsum(),
                name="Adaptive Agents cumulative approved saving ($)",
                line=dict(color=U.GREEN, width=2.8),
            )
        )
        fig_s.update_layout(title="Cumulative approved realised saving ($)", yaxis_title="Cumulative USD (approved days only)")
        st.plotly_chart(U.style(fig_s, 320), width="stretch")
    with s_r:
        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Scatter(
                x=[b["approval_rate_pct"]],
                y=[b["mean_realised_saving_usd"]],
                mode="markers+text",
                name="Fixed Phase 1 (all days)",
                text=[f"Fixed (${b['mean_approved_saving_usd']:.2f}/d approved)"],
                textposition="top center",
                marker=dict(color=U.GREY, size=14, symbol="square"),
            )
        )
        fig_tr.add_trace(
            go.Scatter(
                x=[a["approval_rate_pct"]],
                y=[a["mean_realised_saving_usd"]],
                mode="markers+text",
                name="Adaptive Agents (all days)",
                text=[f"Adaptive (${a['mean_approved_saving_usd']:.2f}/d approved)"],
                textposition="bottom center",
                marker=dict(color=U.BLUE, size=16, symbol="circle"),
            )
        )
        fig_tr.update_layout(
            title="Saving vs. Simulated Approval trade-off",
            xaxis_title="Simulated Approval Rate (%)",
            yaxis_title="Realised Saving, all days ($/day)",
            xaxis_range=[0, 105],
        )
        st.plotly_chart(U.style(fig_tr, 320), width="stretch")
    st.caption(
        "A rejected schedule cannot be deployed in a human-in-the-loop plant (GR-3), so 'Approved Realised Saving' "
        "counts realised savings strictly on approved days."
    )

    st.markdown("**Final learned policy versions (stored in isolated simulation DB)**")
    st.json(
        {
            "experiment_id": sm["exp_id"],
            "isolated_db": sm["db_path"],
            "results_file": res.get("results_path"),
            "policy_versions": a["final_policy_versions"],
            "final_ensemble_weights": a["final_weights"],
            "final_trust_factor": a["final_trust_factor"],
        }
    )

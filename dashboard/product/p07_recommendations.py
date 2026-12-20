import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import product_ui as U
from src.agents_core.agents.accountability_agent import AccountabilityAgent
from src.agents_core.agents.copilot_agent import CopilotAgent
from src.agents_core.agents.insight_agent import DEFAULT_CARD_ORDER, InsightAgent, rank_insight_cards
from src.agents_core.agents.preference_agent import PreferenceLearningAgent, _arm_score, build_context_vector
from src.product import store

U.page(
    "07",
    "Recommendations",
    "Recommendations & Copilot",
    "A recommendation never becomes an operating instruction by itself. Review calibrated savings, adaptive insight "
    "cards, learned setting suggestions, and ask the offline-capable grounded Copilot before approving, rejecting, or "
    "requesting a revision.",
)

runs = store.list_runs(500)
if runs.empty:
    U.pick_run("rec_empty")
waiting = runs[runs.approval_status == "AWAITING_REVIEW"]
if len(waiting) and st.session_state.get("run_id") not in set(runs.run_id):
    st.session_state["run_id"] = waiting.iloc[0].run_id
st.markdown(f'<p class="muted"><b>{len(waiting)}</b> recommendation(s) awaiting review.</p>', unsafe_allow_html=True)
run = U.pick_run("rec_run")
p = run["payload"]
appr = run.get("approval_status") or "NOT_RELEASED"

if st.session_state.get("flash"):
    st.success(st.session_state.pop("flash"))
    if appr == "REVISION_REQUESTED":
        st.page_link("product/p05_optimization.py", label="Revise it in the Optimization studio", icon=":material/tune:")


def _calibrated_summary(run_rec: dict) -> dict | None:
    payload = run_rec.get("payload") or {}
    if payload.get("calibrated_promise"):
        return payload["calibrated_promise"]
    acc_d = payload.get("accounting")
    if not acc_d:
        return None
    fc_df = store.frame((payload.get("forecast") or {}).get("forecast"))
    unc_ratio = 0.20
    if not fc_df.empty and {"lower_kwh", "upper_kwh", "forecast_kwh"}.issubset(fc_df.columns):
        mean_fc = max(float(fc_df["forecast_kwh"].mean()), 1e-6)
        unc_ratio = float((fc_df["upper_kwh"] - fc_df["lower_kwh"]).mean() / mean_fc)
    day_ts = pd.Timestamp(run_rec.get("forecast_date") or "2018-06-01")
    is_wknd = int(day_ts.dayofweek >= 5)
    agent = AccountabilityAgent()
    cal, lo, hi = agent.predict_calibrated(float(acc_d["cost_savings_usd"]), unc_ratio, is_wknd)
    trust = float(agent.policy.params.get("trust_factor", 1.0))
    return {
        "raw_promised_usd": round(float(acc_d["cost_savings_usd"]), 2),
        "calibrated_usd": round(float(cal), 2),
        "lower_80_usd": round(float(lo), 2),
        "upper_80_usd": round(float(hi), 2),
        "trust_factor": round(trust, 3),
        "warning": bool(trust < float(agent.policy.params.get("warn_trust_threshold", 0.72))),
    }


def _preference_summary(run_rec: dict) -> dict | None:
    payload = run_rec.get("payload") or {}
    if payload.get("preference_proposal"):
        return payload["preference_proposal"]
    day_ts = pd.Timestamp(run_rec.get("forecast_date") or "2018-06-01")
    fc_df = store.frame((payload.get("forecast") or {}).get("forecast"))
    unc_ratio = 0.15
    if not fc_df.empty and {"lower_kwh", "upper_kwh", "forecast_kwh"}.issubset(fc_df.columns):
        mean_fc = max(float(fc_df["forecast_kwh"].mean()), 1e-6)
        unc_ratio = float((fc_df["upper_kwh"] - fc_df["lower_kwh"]).mean() / mean_fc)
    prices = np.asarray((payload.get("day") or {}).get("price") or [0.10], dtype=float)
    spread = float((prices.max() - prices.min()) / max(float(prices.mean()), 1e-6)) if len(prices) > 1 else 0.30
    x = np.asarray(
        build_context_vector(
            {
                "is_weekend": int(day_ts.dayofweek >= 5),
                "month": int(day_ts.month),
                "forecast_uncertainty_ratio": unc_ratio,
                "price_spread_norm": spread,
            }
        ),
        dtype=float,
    )
    pref = PreferenceLearningAgent()
    pol = pref.policy.params
    arms = pol.get("arms") or []
    states = pol.get("arm_states") or {}
    alpha = float(pol.get("alpha", 0.85))
    if not arms:
        return None
    scored = []
    for a in arms:
        st_a = states.get(a["name"])
        if st_a is None:
            continue
        ucb, mean_p, bonus = _arm_score(st_a, x, alpha)
        scored.append((ucb, mean_p, bonus, a))
    if not scored:
        return None
    best_ucb = max(scored, key=lambda t: t[0])
    best_greedy = max(scored, key=lambda t: t[1])
    ucb, mean_p, _, arm = best_ucb
    prob = float(np.clip(mean_p, 0.05, 0.99)) if states.get(arm["name"], {}).get("pulls", 0) > 0 else 0.50
    return {
        "arm_name": arm["name"],
        "flexible_pct": float(arm["flexible_pct"]),
        "mode": arm["mode"],
        "predicted_approval_prob": round(prob, 3),
        "exploratory": bool(arm["name"] != best_greedy[3]["name"]),
    }


# Mandatory risk-first insight banner (B2 — never hidden or overridden by learned card order)
_insight_init = InsightAgent()
_ranked_preview = rank_insight_cards(
    run,
    learned_order=p.get("insight_card_order") or _insight_init.policy.params.get("card_order"),
    fixed_order=bool(_insight_init.policy.params.get("fixed_order", False)),
)
_banner = _ranked_preview["banner"]
_b_box = "blocked" if _banner["tone"] == "bad" else ("warnbox" if _banner["tone"] == "warn" else "okbox")
_b_head = html.escape(_banner["headline"]).replace("$", "&#36;")
st.markdown(f'<div class="{_b_box}"><b>Priority insight:</b> {_b_head}</div>', unsafe_allow_html=True)

if run["status"] == "HOLD":
    st.markdown(
        f'<div class="warnbox"><b>Run placed on HOLD — cannot be approved</b> {U.pill("HOLD", "HOLD")}<br>'
        f'{html.escape(str(p.get("hold_reason") or run.get("status_detail") or "Unresolved risk or infeasibility."))}<br>'
        'A HOLD run keeps its full candidate trace and diagnosis but is never eligible for approval.</div>',
        unsafe_allow_html=True,
    )
    if p.get("diagnosis_fixes"):
        st.markdown("**Diagnosis Agent — minimal feasible fixes**")
        st.dataframe(
            pd.DataFrame(
                [{"Rank": i + 1, "Fix": f["fix_type"], "Description": f["description"]} for i, f in enumerate(p["diagnosis_fixes"])]
            ),
            hide_index=True,
            width="stretch",
        )
    st.page_link("product/p03_agent_execution.py", label="Inspect Plan history & decision timeline", icon=":material/account_tree:")
elif run["status"] != "COMPLETED":
    st.markdown(
        f'<div class="blocked"><div class="ph">Not released for approval ({run["status"].lower()})</div>'
        f'<p>{html.escape(str(run["status_detail"]))}</p>'
        f'<p>Only recommendations that pass every operating check can be approved.</p></div>',
        unsafe_allow_html=True,
    )
else:
    acc = p["accounting"]
    ck = store.frame(p["checks"])
    applied = ck[ck.status != "N/A"]
    fc_bm = store.frame((p.get("forecast") or {}).get("benchmark"))
    xgb_wape = None
    if not fc_bm.empty and "XGBoost" in set(fc_bm["model"]):
        xgb_wape = float(fc_bm.set_index("model").loc["XGBoost", "WAPE_pct"])

    st.markdown(
        f'<div class="panel"><div class="ph">Schedule recommendation · {run["forecast_date"]}{U.pill(appr)}</div></div>',
        unsafe_allow_html=True,
    )

    # If agent_assisted revision occurred, clearly show active candidate & why the plan changed (Task 2 #4)
    cands_r = p.get("candidates") or []
    active_cid = p.get("active_candidate_id")
    active_cand = next((c for c in cands_r if c.get("candidate_id") == active_cid), None)
    if cands_r and active_cand is not None:
        rv_act = active_cand.get("risk_verdict") or {}
        if len(cands_r) > 1:
            p1_c = cands_r[0]
            p1_rv = p1_c.get("risk_verdict") or {}
            p1_acc = p1_c.get("accounting") or {}
            act_acc = active_cand.get("accounting") or {}
            st.markdown(
                f'<div class="card"><div class="ph">Why this plan changed ({p1_c["candidate_id"]} → {active_cid}) '
                f'{U.pill("PASS", f"Active: {active_cid}")}</div>'
                f'<p><b>Challenge on {p1_c["candidate_id"]}:</b> {html.escape(str(p1_rv.get("summary", "-")))}</p>'
                f'<p><b>Revision applied ({active_cid}):</b> <code>{html.escape(str(active_cand.get("restrictions") or {}))}</code> · '
                f'Energy moved {float(p1_c.get("energy_moved_kwh", 0.0)):,.1f} → {float(active_cand.get("energy_moved_kwh", 0.0)):,.1f} kWh · '
                f'Saving &#36;{float(p1_acc.get("cost_savings_usd", 0.0)):,.2f} → &#36;{float(act_acc.get("cost_savings_usd", 0.0)):,.2f} · '
                f'Stress scenarios passed {p1_rv.get("passed_scenarios", 0)}/{p1_rv.get("n_scenarios", 0)} → '
                f'{rv_act.get("passed_scenarios", 0)}/{rv_act.get("n_scenarios", 0)}.</p>'
                f'<p class="muted">Only active candidate <b>{active_cid}</b> (fingerprint <code>{str(active_cand.get("fingerprint", ""))[:12]}</code>) is eligible for approval.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption(
                f"Agent-assisted mode: candidate {active_cid} passed nominal safety and stress-test "
                f"({rv_act.get('passed_scenarios', 0)}/{rv_act.get('n_scenarios', 0)} scenarios) on round 1."
            )

    # Adaptive insight cards with one-click fixed-order restore (Sec 6.8, UI-8)
    insight_agent = InsightAgent()
    fixed_currently = bool(insight_agent.policy.params.get("fixed_order", False))
    hdr_l, hdr_r = st.columns([2.2, 1.0])
    hdr_l.caption(
        "Insight cards ordered by Insight Agent"
        + (" (fixed default order active)." if fixed_currently else " (adaptive reviewer ranking).")
    )
    restore_fixed = hdr_r.checkbox(
        "Restore fixed default card order",
        value=fixed_currently,
        key="rec_fixed_card_order",
    )
    if restore_fixed != fixed_currently:
        insight_agent.set_fixed_order(restore_fixed)
        st.rerun()

    card_specs = {
        "cost_savings": (
            "Cost savings",
            f"{acc['cost_savings_pct']:.1f}%",
            f"&#36;{acc['cost_savings_usd']:,.2f} on the forecast day",
            "good",
        ),
        "co2_reduction": (
            "CO₂ reduction",
            f"{acc['co2_reduction_pct']:.1f}%",
            f"{acc['co2_avoided_kg']:,.1f} kg",
            "good",
        ),
        "constraint_safety": (
            "Constraints",
            f"{(applied.status == 'PASS').sum()}/{len(applied)}",
            "independently verified",
            "good",
        ),
        "forecast_accuracy": (
            "Forecast WAPE",
            f"{xgb_wape:.1f}%" if xgb_wape is not None else f"{acc['energy_change_pct']:+.1f}%",
            "14-day held-out benchmark" if xgb_wape is not None else f"energy change ±{p['config']['energy_tolerance_pct']:.1f}%",
            "",
        ),
        "batch_schedule": (
            "Batch reactor start",
            f"{p['result']['batch_start']:02d}:00" if p["config"]["batch_enabled"] else "–",
            f"usually {p['config']['batch_usual_start']:02d}:00" if p["config"]["batch_enabled"] else "not modelled",
            "",
        ),
    }
    ranked_info = rank_insight_cards(
        run,
        learned_order=p.get("insight_card_order") or insight_agent.policy.params.get("card_order"),
        fixed_order=restore_fixed,
    )
    card_order = [k for k in ranked_info["card_order"] if k in card_specs] + [k for k in DEFAULT_CARD_ORDER if k not in ranked_info["card_order"]]
    U.kpis([card_specs[k] for k in card_order])

    # Calibrated promise (6.5) + Preference suggestion (7.4) side by side (UI-8)
    cal = _calibrated_summary(run)
    pref = _preference_summary(run)
    c_cal, c_pref = st.columns(2)
    if cal:
        warn_tag = U.pill("WARN", "LOW TRUST") if cal.get("warning") else U.pill("PASS", "CALIBRATED")
        c_cal.markdown(
            f'<div class="card"><div class="ph">Calibrated savings promise{warn_tag}</div>'
            f'<p><b>Calibrated estimate:</b> &#36;{cal["calibrated_usd"]:,.2f} '
            f'(80% range &#36;{cal["lower_80_usd"]:,.2f} to &#36;{cal["upper_80_usd"]:,.2f})</p>'
            f'<p class="muted">Raw optimizer promise: &#36;{cal["raw_promised_usd"]:,.2f} · '
            f'Trust factor: {cal["trust_factor"]:.2f} (Accountability Agent online ridge calibration).</p></div>',
            unsafe_allow_html=True,
        )
    if pref:
        exp_pill = U.pill("WARN", "EXPLORATORY") if pref.get("exploratory") else U.pill("PASS", "EXPLOIT")
        c_pref.markdown(
            f'<div class="card"><div class="ph">Suggested settings (Preference Agent){exp_pill}</div>'
            f'<p><b>Arm:</b> {html.escape(str(pref.get("arm_name", "-")))} · '
            f'flex {float(pref.get("flexible_pct", 20.0)):.0f}% · mode <code>{html.escape(str(pref.get("mode", "balanced")))}</code></p>'
            f'<p class="muted">Predicted approval probability: <b>{float(pref.get("predicted_approval_prob", 0.5)) * 100.0:.0f}%</b> '
            f'(LinUCB contextual bandit inside deterministic safety envelope).</p></div>',
            unsafe_allow_html=True,
        )

    rlp = p.get("rl_proposal")
    if rlp and rlp.get("projected_accounting"):
        racc = rlp["projected_accounting"]
        st.caption(
            f"Research comparison (RL Scheduling Agent + QP safety projection): saves "
            f"\\${racc['cost_savings_usd']:,.2f} ({racc['cost_savings_pct']:.1f}%), "
            f"CO2 {racc['co2_avoided_kg']:,.1f} kg, runtime {rlp.get('solve_ms', 0.0):.1f} ms "
            f"(raw RL safe before projection: {'yes' if rlp.get('raw_limits_ok') else 'no -> projected'})."
        )

    h = store.frame(p["hourly"])
    st.plotly_chart(
        U.schedule_chart(h["baseline_kwh"], h["optimized_kwh"], h["price_usd_kwh"], "Recommended schedule", 320),
        width="stretch",
    )
    m = p.get("measured")
    if m:
        st.caption(
            f"Checked against what really happened that day: the plan would have saved \\${m['real']['cost_savings_usd']:,.2f} "
            f"with every limit {'held' if m['limits_ok'] else 'NOT held'} (ideal with a perfect forecast "
            f"\\${m['ideal']['cost_savings_usd']:,.2f})."
        )
    if appr in ("APPROVED", "REJECTED", "REVISION_REQUESTED"):
        st.markdown(
            f'<div class="card"><div class="ph">Decision: {appr.replace("_", " ").title()}</div><p>By {html.escape(str(run.get("reviewer") or "reviewer"))} '
            f'at {str(run.get("reviewed_utc")).replace("T", " ")[:19]} UTC.</p><p>{html.escape(str(run.get("approval_note") or ""))}</p></div>',
            unsafe_allow_html=True,
        )
    with st.form("review"):
        st.markdown("**Operator review**")
        reviewer = st.text_input("Reviewer", value=run.get("reviewer") or "", placeholder="Name or role, e.g. shift engineer")
        note = st.text_area("Review notes", value=run.get("approval_note") or "Review production requirements before accepting the recommendation.")
        a, b, c = st.columns(3)
        ok = a.form_submit_button("✓  Approve", type="primary", width="stretch")
        no = b.form_submit_button("✕  Reject", width="stretch")
        rev = c.form_submit_button("↻  Request revision", width="stretch")
    if ok or no or rev:
        status = "APPROVED" if ok else "REJECTED" if no else "REVISION_REQUESTED"
        try:
            store.set_approval(
                run["run_id"],
                status,
                note,
                reviewer.strip() or "reviewer",
                candidate_id=active_cid,
                verdict_fingerprint=active_cand.get("fingerprint") if active_cand is not None else None,
            )
            st.session_state["flash"] = f"{status.replace('_', ' ').title()} and recorded for {run['run_id']}."
            st.rerun()
        except ValueError as exc:
            st.error(f"Approval rejected: {exc}")

# Grounded Copilot panel — available for COMPLETED, BLOCKED, and FAILED runs (Sec 7.7, UI-8, UI-10, GR-4)
st.subheader("Grounded Copilot (offline-capable)")
st.caption(
    "Every number in a Copilot response is checked against the stored run record (or live CVXPY optimizer for "
    "what-if questions). Works offline with zero API key."
)
quick_qs = [
    "Where do savings come from?",
    "Did all safety checks pass?",
    "What if flexibility is 10%?",
    "Why predict this load (SHAP drivers)?",
    "Explain the calibrated promise",
]
qcols = st.columns(len(quick_qs))
for idx, qq in enumerate(quick_qs):
    if qcols[idx].button(qq, key=f"copilot_q_{idx}", width="stretch"):
        st.session_state["copilot_input"] = qq

with st.form("copilot_form"):
    user_q = st.text_input(
        "Ask about this run or run a what-if",
        value=st.session_state.get("copilot_input", ""),
        placeholder="e.g., What if flexibility is 15%? / How much CO2 was avoided? / Why was this run blocked?",
    )
    ask = st.form_submit_button("Ask Copilot", type="primary")

if ask or st.session_state.get("copilot_input"):
    active_q = (user_q or st.session_state.get("copilot_input") or "").strip()
    if active_q:
        copilot = CopilotAgent()
        resp = copilot.answer(active_q, run)
        chk = resp["number_check"]
        mode_lbl = resp["mode"].replace("_", " ").upper()
        chk_pill = (
            U.pill("PASS", f"VERIFIED GROUNDED · {chk['checked_count']} nums")
            if chk["grounded"]
            else U.pill("FAIL", "UNGROUNDED BLOCKED")
        )
        cites_html = ", ".join(f"<code>{html.escape(c)}</code>" for c in resp["citations"])
        ans_html = html.escape(resp["answer"]).replace("$", "&#36;")
        st.markdown(
            f'<div class="card"><div class="ph">Copilot · {html.escape(mode_lbl)}{chk_pill}</div>'
            f'<p>{ans_html}</p>'
            f'<p class="muted">Citations: {cites_html}</p></div>',
            unsafe_allow_html=True,
        )

st.subheader("Audit history")
f1, f2, f3 = st.columns(3)
fs = f1.multiselect("Status", sorted(runs.status.unique()), default=[])
fa = f2.multiselect("Approval", sorted(runs.approval_status.dropna().unique()), default=[])
fsrc = f3.multiselect("Source", sorted(runs.source.unique()), default=[])
t = runs.copy()
if fs:
    t = t[t.status.isin(fs)]
if fa:
    t = t[t.approval_status.isin(fa)]
if fsrc:
    t = t[t.source.isin(fsrc)]
t = t[["run_id", "created_utc", "dataset_name", "forecast_date", "source", "status", "approval_status", "reviewer",
       "reviewed_utc", "parent_run_id", "model_version"]].copy()
for c in ("created_utc", "reviewed_utc"):
    t[c] = t[c].fillna("").str.replace("T", " ").str[:19]
t.columns = ["Run", "Created (UTC)", "Dataset", "Forecast day", "Source", "Status", "Approval", "Reviewer", "Reviewed (UTC)",
             "Parent run", "Model"]
st.dataframe(t, hide_index=True, width="stretch", height=360)
st.caption(
    f"Stored in a SQLite database ({store.DB_PATH.name}) with the dataset fingerprint, model version, inputs, forecast, "
    "optimization settings, constraint results, timestamps and approval status of every run. Records survive a restart "
    "of the application; on hosting without a persistent disk they reset when the server is redeployed."
)

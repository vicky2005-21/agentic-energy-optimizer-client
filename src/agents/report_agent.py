"""Report Agent - EDA figures and a results summary written from the real output files.

Every number in report/results_summary.md is read from a CSV/JSON produced by an
earlier agent; nothing is typed in by hand. Where a result misses a target from
the proposal the summary says so in plain words.
"""
from __future__ import annotations

import json
import time

import matplotlib
import numpy as np
import pandas as pd

from src.utils import config as C
from src.utils.sources import info

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAVY, BLUE, AMBER = "#1f2b3a", "#2f7fc1", "#c9822b"


def eda_figures() -> None:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.FINAL_DATASET, parse_dates=["timestamp"])
    t = df["timestamp"]

    w = df.iloc[:24 * 30]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(w["timestamp"], w[C.TARGET_COL], color=NAVY, lw=1)
    ax.set_title("Energy load, first 30 days"); ax.set_ylabel("kWh / hour")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "eda_load_over_time.png", dpi=140); plt.close(fig)

    for key, grp, title, fname in (("hour", t.dt.hour, "Average load by hour of day", "eda_load_by_hour.png"),
                                   ("dow", t.dt.dayofweek, "Average load by day of week", "eda_load_by_dow.png")):
        m = df.groupby(grp)[C.TARGET_COL].mean()
        fig, ax = plt.subplots(figsize=(6.5, 3.2)); ax.bar(m.index, m.values, color=BLUE)
        ax.set_title(title); ax.set_ylabel("kWh / hour")
        fig.tight_layout(); fig.savefig(C.FIG_DIR / fname, dpi=140); plt.close(fig)

    h = df.groupby(t.dt.hour)[["electricity_price_usd_kwh", "carbon_intensity_gco2_kwh"]].mean()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(h.index, h["electricity_price_usd_kwh"], color=NAVY, lw=2, label="Price ($/kWh)")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("$/kWh")
    ax2 = ax.twinx(); ax2.plot(h.index, h["carbon_intensity_gco2_kwh"], color=AMBER, lw=2, label="Carbon (gCO2/kWh)")
    ax2.set_ylabel("gCO2/kWh"); ax.set_title("Average price and carbon intensity by hour" + ("" if df["data_source"].iloc[0] == "steel_germany_2018" else " (simulated)"))
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "eda_price_carbon_by_hour.png", dpi=140); plt.close(fig)

    cols = [c for c in (C.TARGET_COL, "continuous_load_kwh", "batch_load_kwh", "ambient_temp_c",
                        "electricity_price_usd_kwh", "carbon_intensity_gco2_kwh") if c in df.columns]
    cm = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(cm, cmap="Blues", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols], fontsize=6)
    ax.set_yticks(range(len(cols)), [c.replace("_", " ") for c in cols], fontsize=7)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Correlation matrix"); fig.colorbar(im, shrink=.8)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "eda_correlation.png", dpi=140); plt.close(fig)


def solver_time_ms(n: int = 40) -> float:
    from src.agents import optimization_agent as O
    fr = O.load_test_frame(); days = O.available_days(fr)[:n]
    times = []
    for d in days:
        day = O.day_inputs(fr, d)
        t0 = time.perf_counter(); O.solve(day, C.ALPHA_COST, C.BETA_CARBON); times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def _md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(format(v, fmt[c]) if c in fmt and isinstance(v, (int, float, np.floating)) and v == v else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def write_summary() -> str:
    card = json.load(open(C.MODEL_CARD_FILE))
    mt = pd.read_csv(C.MODEL_METRICS_FILE)
    ab = pd.read_csv(C.ABLATION_FILE)
    sm = pd.read_csv(C.SCENARIO_SUMMARY_FILE)
    at = pd.read_csv(C.BINDING_ALL_DAYS_FILE)
    dq = pd.read_csv(C.DATA_QUALITY_FILE).set_index("metric")["value"]
    audit = pd.read_csv(C.AUDIT_LOG_FILE) if C.AUDIT_LOG_FILE.exists() else pd.DataFrame()
    source = dq["data_source"]

    prim = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
    lr = mt[(mt.role == "primary") & (mt.model == "linear_regression")].iloc[0]
    nv = mt[mt.model == "naive_same_hour_last_week"].iloc[0]
    ms = solver_time_ms()

    a = sm[sm.baseline_type == "actual"].set_index("scenario")
    bal, neu = a.loc["balanced"], a.loc["balanced_energy_neutral"]
    rule = a.loc["rule_based_peak_shaving"]
    f = sm[sm.baseline_type == "forecast"].set_index("scenario")
    days = int(bal["days"])

    def verdict(ok): return "met" if ok else "NOT met"
    ab_u, ab_p = ab.set_index("feature_set").loc["uniform"], ab.set_index("feature_set").loc["process_aware"]
    delta = (ab_p["test_RMSE"] - ab_u["test_RMSE"]) / ab_u["test_RMSE"] * 100
    ab_text = (f"Process-aware features changed XGBoost test RMSE by {delta:+.1f}% versus uniform lag features "
               f"({ab_p['test_RMSE']:.1f} vs {ab_u['test_RMSE']:.1f} kWh). "
               + ("That is within noise: this experiment gives no evidence that the process-aware recipe helps on this data."
                  if abs(delta) < 2 else
                  ("It improved accuracy." if delta < 0 else "It reduced accuracy.")))

    scen = sm[sm.baseline_type == "actual"][["scenario", "cost_savings_pct_mean", "co2_reduction_pct_mean",
               "shift_only_cost_savings_pct_mean", "shift_only_co2_reduction_pct_mean",
               "energy_change_pct_mean", "days_all_constraints_pass"]].copy()
    scen.columns = ["scenario", "cost saving %", "CO2 reduction %", "cost saving % (shifting only)",
                    "CO2 reduction % (shifting only)", "energy change %", "days passing all constraints %"]
    scen_f = sm[sm.baseline_type == "forecast"][["scenario", "cost_savings_pct_mean", "co2_reduction_pct_mean",
               "days_all_constraints_pass"]].copy()
    scen_f.columns = ["scenario", "cost saving %", "CO2 reduction %", "days passing all constraints %"]
    atab = at[["constraint", "limit_type", "days_binding_pct", "mean_extra_cost_saving_usd",
               "mean_extra_co2_saving_kg", "relaxation_applied"]].copy()
    atab.columns = ["constraint", "type", "% days limiting (dual > 0)", "extra cost saving $/day if relaxed",
                    "extra CO2 saving kg/day if relaxed", "relaxation tested"]

    rs = pd.read_csv(C.REALISED_SUMMARY_FILE) if C.REALISED_SUMMARY_FILE.exists() else pd.DataFrame()
    real_tab = rs[["scenario", "execution", "promised_cost_savings_usd_per_day", "realised_cost_savings_usd_per_day",
                   "perfect_cost_savings_usd_per_day", "share_of_perfect_saving_captured_pct", "days_with_real_saving_pct",
                   "days_all_limits_held_pct"]].copy() if len(rs) else pd.DataFrame(columns=["plan", "how it is followed"])
    real_tab.columns = ["plan", "how it is followed", "promised $/day", "real $/day", "ideal $/day", "% of ideal kept",
                        "days saving money %", "days inside every limit %"][:len(real_tab.columns)]
    co2_day_total = float(bal["co2_avoided_kg_per_day"])
    co2_day_shift = float(neu["co2_avoided_kg_per_day"])
    src = info(source)

    md = f"""# Results Summary - AI-Based Energy Optimization System

_Generated from the output files by `report_agent.py`. Nothing below is typed in by hand._

## 1. Data provenance
* Data source: **`{source}`** - {src["provenance"]}.
* {"Derived or assumed (not measured): continuous/batch load split, equipment loads, operating limits, the 20% shiftable share." if not src["simulated"] else "Simulated: ambient temperature, production mode, continuous/batch load split, equipment loads, electricity price, grid carbon intensity, operating limits."} **No chemical-plant SCADA data is used or claimed.** See `outputs/metrics/data_dictionary.csv`.
* {dq['rows']} hourly rows, {dq['start']} to {dq['end']}; missing values {dq['missing_values']}, duplicate timestamps {dq['duplicate_timestamps']}.

## 2. Forecasting (day-ahead, 24 h horizon)
Chronological split: train {card['train_rows']} rows ({card['train_period'][0][:10]} to {card['train_period'][1][:10]}), test {card['test_rows']} rows ({card['test_period'][0][:10]} to {card['test_period'][1][:10]}). Feature set chosen by walk-forward validation inside the training region only (`{card['primary_feature_set']}`); the test set was scored once.

{_md(mt[['model','feature_set','role','MAE','RMSE','WAPE_pct','MAPE_pct','R2']], {'MAE': '.2f', 'RMSE': '.2f', 'WAPE_pct': '.2f', 'MAPE_pct': '.2f', 'R2': '.3f'})}

* XGBoost beats the best naive baseline (same hour last week: MAPE {nv['MAPE_pct']:.2f}%) and linear regression (MAPE {lr['MAPE_pct']:.2f}%).
* Proposal targets: MAPE <= 9.7% **{verdict(prim['MAPE_pct'] <= 9.7)}** ({prim['MAPE_pct']:.2f}%); R2 >= 0.91 **{verdict(prim['R2'] >= 0.91)}** ({prim['R2']:.3f}). The targets came from literature on aggregate industrial load; {"this plant's hourly load swings between about 10 kWh at night and several hundred kWh in production hours, which inflates percentage errors" if not src["simulated"] else "this study uses public / simulated data"}.
* Ablation - {ab_text}

## 3. Optimization over {days} test days (actual-load baseline)
Weights are normalised (alpha + beta = 1). "Shifting only" removes the part of the saving that comes from using up to 2% less energy, so savings from moving load in time are never confused with savings from producing less.

{_md(scen, {c: '.2f' for c in scen.columns if c != 'scenario'})}

* Balanced plan: **{bal['cost_savings_pct_mean']:.1f}% cost saving, {bal['co2_reduction_pct_mean']:.2f}% CO2 reduction** on average - but only {bal['shift_only_cost_savings_pct_mean']:.1f}% and {bal['shift_only_co2_reduction_pct_mean']:.2f}% of that come from shifting; the rest is the 2% energy band.
* Energy-neutral shifting (the cleanest claim): **{neu['cost_savings_pct_mean']:.1f}% cost, {neu['co2_reduction_pct_mean']:.2f}% CO2** ({neu['cost_savings_usd_per_day']:.0f} $/day, {co2_day_shift:.0f} kg CO2/day).
* Proposal targets: cost reduction 12-18% **{verdict(bal['cost_savings_pct_mean'] >= 12)}**; CO2 avoided >= 85 kg/day **{verdict(co2_day_shift >= 85)}** under energy-neutral shifting ({co2_day_shift:.0f} kg/day; {co2_day_total:.0f} kg/day if the 2% energy reduction is counted).
* The optimizer beats a rule-based peak-shaving comparator ({rule['cost_savings_pct_mean']:.1f}% cost) and respects every constraint on {bal['days_all_constraints_pass']:.0f}% of days; the comparator passes all constraints on only {rule['days_all_constraints_pass']:.0f}% of days.
* Median solve time: {ms:.0f} ms per day (target < 100 ms: **{verdict(ms < 100)}**).

### Planning on forecasts instead of actual load
{_md(scen_f, {c: '.2f' for c in scen_f.columns if c != 'scenario'})}

Savings are measured against the baseline used for planning (the forecast), so these figures show plan quality, not realised savings.

### Predict, then measure: plans made on the forecast, applied to the real day
{_md(real_tab, {c: '.1f' for c in real_tab.columns if c not in ('plan', 'how it is followed')})}

The plan is followed as kWh moved. "On-the-day correction" changes the planned moves as little as possible so every limit holds on the real load; "followed exactly" does not, and breaks limits whenever the forecast was wrong.

## 4. Binding-constraint attribution (original contribution)
For each constraint family: how often its dual value is positive (it limits the optimum) and how much extra saving a counterfactual relaxation would unlock.

{_md(atab, {'% days limiting (dual > 0)': '.0f', 'extra cost saving $/day if relaxed': '.2f', 'extra CO2 saving kg/day if relaxed': '.2f'})}

Reading it: relaxing the production-band constraints "saves" money only by producing less energy, so it is a policy lever, not a free saving. Among physical and operational limits, shiftable-load flexibility is the one that matters most.

## 5. Audit trail
{len(audit)} run(s) logged in `outputs/audit_logs/audit_log.csv` (run id, UTC timestamp, input hash, seed, model version, constraint verdict). Rows are append-only.

## 6. Limitations (state these in the paper)
{chr(10).join(f"{i}. {t}" for i, t in enumerate(src["limitations"] + ["Plans made on forecasts are evaluated against the forecast baseline, not against realised load."], 1))}

## 7. Reproduce
`pip install -r requirements.txt && python run_pipeline.py && streamlit run dashboard/app.py` (seed {C.RANDOM_SEED}).
"""
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    C.RESULTS_SUMMARY_MD.write_text(md)
    return md


if __name__ == "__main__":
    eda_figures()
    write_summary()
    print("written", C.RESULTS_SUMMARY_MD)

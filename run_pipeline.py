"""Run the whole 9-agent pipeline end to end:  python run_pipeline.py

data -> features -> forecasting -> multi-day optimization study -> demo-day
recommendation (carbon accounting + constraint safety + audit log) -> report.
"""
from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone

import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

from src.agents import data_agent, feature_agent, forecasting_agent, experiments, report_agent  # noqa: E402
from src.agents import optimization_agent as O  # noqa: E402
from src.agents.orchestrator import recommend  # noqa: E402
from src.utils import config as C  # noqa: E402


def main() -> dict:
    C.ensure_dirs()
    steps, t_all = [], time.time()

    def step(name, fn):
        t = time.time()
        out = fn()
        steps.append({"agent": name, "status": "success", "seconds": round(time.time() - t, 1)})
        print(f"[ok] {name} ({steps[-1]['seconds']}s)")
        return out

    step("Data Agent", data_agent.build_dataset)
    step("Feature Engineering Agent", feature_agent.build_features)
    fc = step("Forecasting Agent", forecasting_agent.run)
    ex = step("Optimization Agent (multi-day study)", experiments.run_all)

    # demo day = the MEDIAN-savings day of the balanced plan (not the best one)
    res = ex["results"]
    b = res[(res.baseline_type == "actual") & (res.scenario == "balanced")].sort_values("cost_savings_pct")
    demo_date = b.iloc[len(b) // 2]["date"]
    frame = O.load_test_frame()
    day = O.day_inputs(frame, demo_date, "actual")

    def demo():
        main_run = recommend(day, baseline_type="actual", trigger="pipeline", write_latest=True)
        for nm in ("cost_only", "carbon_only"):          # two further logged runs for comparison
            a, bt = C.SCENARIOS[nm]
            recommend(day, baseline_type="actual", alpha=a, beta=bt, trigger=f"pipeline_{nm}")
        return main_run

    run = step("Carbon + Constraint + Audit Agents (demo day)", demo)
    step("Report Agent", lambda: (report_agent.eda_figures(), report_agent.write_summary()))

    prim = fc["metrics"][(fc["metrics"].role == "primary") & (fc["metrics"].model == "xgboost")].iloc[0]
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_agents": 9, "pipeline_status": "success", "total_seconds": round(time.time() - t_all, 1),
        "latest_run_id": run["run_id"], "latest_recommendation_status": run["verdict"]["constraint_status"],
        "demo_date": str(demo_date), "data_source": pd.read_csv(C.FINAL_DATASET, nrows=1)["data_source"].iloc[0],
        "forecast": {"primary_feature_set": fc["primary_feature_set"], "xgboost_mape_pct": float(prim["MAPE_pct"]),
                     "xgboost_r2": float(prim["R2"])},
        "steps": steps,
    }
    json.dump(summary, open(C.RUN_SUMMARY_FILE, "w"), indent=2)
    print(f"pipeline complete in {summary['total_seconds']}s; demo day {demo_date}; run {run['run_id']}")
    return summary


if __name__ == "__main__":
    main()

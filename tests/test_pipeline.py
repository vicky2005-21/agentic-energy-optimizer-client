"""Checks that guard the claims made in the report.   python -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents import audit_agent as AU  # noqa: E402
from src.agents import carbon_agent as CA  # noqa: E402
from src.agents import constraint_agent as CK  # noqa: E402
from src.agents import optimization_agent as O  # noqa: E402
from src.agents.orchestrator import recommend  # noqa: E402
from src.utils import config as C  # noqa: E402


@pytest.fixture(scope="module")
def frame():
    return O.load_test_frame()


def test_dataset_is_clean():
    df = pd.read_csv(C.FINAL_DATASET, parse_dates=["timestamp"])
    assert df["timestamp"].is_monotonic_increasing and not df["timestamp"].duplicated().any()
    assert df.isna().sum().sum() == 0 and (df[C.TARGET_COL] > 0).all()
    assert np.allclose(df[C.TARGET_COL], df["continuous_load_kwh"] + df["batch_load_kwh"], atol=1e-2)
    assert df["data_source"].nunique() == 1


def test_no_feature_leakage():
    """Every lag/rolling feature must be built only from data >= 24 h old."""
    ds = pd.read_csv(C.FINAL_DATASET, parse_dates=["timestamp"]).set_index("timestamp")
    ft = pd.read_csv(C.MODEL_FEATURES_FILE, parse_dates=["timestamp"]).set_index("timestamp")
    y = ds[C.TARGET_COL]
    for lag in (24, 48, 168):
        assert np.allclose(ft[f"lag_{lag}"], y.shift(lag).loc[ft.index], atol=1e-3)
    assert np.allclose(ft["roll_mean_24"], y.shift(24).rolling(24).mean().loc[ft.index], atol=1e-3)
    cols = json.load(open(C.FEATURE_COLUMNS_JSON))
    forbidden = {"process_load_index", "batch_active", "reactor_load_pct", "separator_load_pct",
                 "compressor_load_pct", C.TARGET_COL, "continuous_load_kwh", "batch_load_kwh"}
    for s in ("uniform", "process_aware"):
        assert not forbidden & set(cols[s])
    # perturbing today's load must not change today's features
    ds2 = ds.copy(); t0 = ds2.index[2000]; ds2.loc[t0, C.TARGET_COL] *= 5; ds2.loc[t0, "continuous_load_kwh"] *= 5
    from src.agents.feature_agent import build_features
    f2 = build_features(ds2.reset_index()).set_index("timestamp")
    assert np.allclose(f2.loc[t0, cols["uniform"]].astype(float), ft.loc[t0, cols["uniform"]].astype(float))
    build_features()      # restore the real feature file


def test_test_set_is_after_training_set():
    card = json.load(open(C.MODEL_CARD_FILE))
    assert pd.Timestamp(card["train_period"][1]) < pd.Timestamp(card["test_period"][0])
    pred = pd.read_csv(C.TEST_PREDICTIONS_FILE, parse_dates=["timestamp"])
    assert pred["timestamp"].min() >= pd.Timestamp(card["test_period"][0])


def test_xgboost_beats_baselines():
    mt = pd.read_csv(C.MODEL_METRICS_FILE)
    x = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]["RMSE"]
    assert x < mt[mt.role == "baseline"]["RMSE"].min()
    assert x < mt[(mt.role == "primary") & (mt.model == "linear_regression")].iloc[0]["RMSE"]


@pytest.mark.parametrize("scenario", list(C.SCENARIOS))
def test_optimizer_respects_all_constraints(frame, scenario):
    a, b = C.SCENARIOS[scenario]
    for d in O.available_days(frame)[::7]:
        for base in ("actual", "forecast"):
            r = O.optimize_day(O.day_inputs(frame, d, base), a, b)
            assert r["status"] == "optimal"
            rep = CK.check(r["schedule"])
            assert (rep["status"] == "PASS").all(), (d, scenario, rep)


def test_energy_neutral_mode_conserves_energy(frame):
    d = O.available_days(frame)[3]
    r = O.optimize_day(O.day_inputs(frame, d), tol=0.0)
    s = r["schedule"]
    assert abs(s["optimized_kwh"].sum() - s["baseline_kwh"].sum()) < 1e-2
    acct = CA.account(s)
    assert abs(acct["cost_savings_usd"] - acct["cost_savings_from_shifting_usd"]) < 0.05


def test_savings_decomposition_adds_up(frame):
    s = O.optimize_day(O.day_inputs(frame, O.available_days(frame)[5]))["schedule"]
    a = CA.account(s)
    assert abs(a["cost_savings_usd"] - a["cost_savings_from_shifting_usd"] - a["cost_savings_from_less_energy_usd"]) < 1e-6
    assert abs(a["co2_avoided_kg"] - a["co2_avoided_from_shifting_kg"] - a["co2_avoided_from_less_energy_kg"]) < 1e-6
    assert a["cost_savings_usd"] > 0


def test_checker_catches_a_bad_schedule(frame):
    s = O.optimize_day(O.day_inputs(frame, O.available_days(frame)[2]))["schedule"].copy()
    s.loc[5, "optimized_kwh"] = s.loc[5, "lim_peak"] * 1.2          # break the peak cap
    rep = CK.check(s)
    assert CK.overall(rep)["constraint_status"] == "FAIL"
    assert rep.set_index("constraint").loc["peak_cap", "status"] == "FAIL"


def test_weights_are_normalised():
    assert O.norm_weights(2, 2) == (0.5, 0.5)
    assert O.norm_weights(1, 0) == (1.0, 0.0)
    assert O.norm_weights(0, 0) == (0.5, 0.5)


def test_duals_match_counterfactuals(frame):
    """A constraint with a zero dual must not improve the objective when relaxed."""
    d = O.available_days(frame)[8]
    r = O.optimize_day(O.day_inputs(frame, d), attribution=True)["attribution"]
    for _, row in r.iterrows():
        if not row["binding"]:
            assert row["objective_improvement"] == 0.0
        else:
            assert row["objective_improvement"] > 0


def test_audit_log_is_append_only(tmp_path, monkeypatch, frame):
    monkeypatch.setattr(C, "AUDIT_LOG_FILE", tmp_path / "audit.csv")
    monkeypatch.setattr(C, "RUNS_DIR", tmp_path / "runs")
    day = O.day_inputs(frame, O.available_days(frame)[1])
    r1 = recommend(day, trigger="test")
    first = pd.read_csv(C.AUDIT_LOG_FILE)
    r2 = recommend(day, trigger="test")
    both = pd.read_csv(C.AUDIT_LOG_FILE)
    assert len(first) == 1 and len(both) == 2
    assert both.iloc[0]["run_id"] == r1["run_id"] and r1["run_id"] != r2["run_id"]
    assert both.iloc[0]["input_hash"] == both.iloc[1]["input_hash"]      # same inputs -> same hash
    today = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d")
    assert both.iloc[0]["run_id"].startswith(f"RUN-{today}")           # real clock, not a hardcoded year
    assert both.iloc[0]["constraint_status"] == "PASS" and both.iloc[0]["model_version"] != "none"


def test_forecast_plan_applied_to_real_day_holds_limits(frame):
    """Predict, then measure: a plan made on the forecast, followed with the on-the-day
    correction on the actual day, must respect every limit on every day and save money overall
    (on at least 90 % of days)."""
    savings = []
    for d in O.available_days(frame)[::3]:
        plan = O.optimize_day(O.day_inputs(frame, d, "forecast"))["schedule"]
        real = O.realised_schedule(plan, O.day_inputs(frame, d, "actual"), cap=True)
        assert (CK.check(real)["status"] == "PASS").all(), d
        savings.append(CA.account(real)["cost_savings_usd"])
    assert sum(savings) > 0 and np.mean(np.array(savings) > 0) >= 0.9


def test_model_selection_never_uses_the_test_set():
    sel = pd.read_csv(C.MODEL_SELECTION_FILE)
    card = json.load(open(C.MODEL_CARD_FILE))
    best = sel.sort_values("walk_forward_RMSE").iloc[0]
    assert sel["selected"].sum() == 1 and bool(sel.loc[sel["selected"]].index[0] == sel["walk_forward_RMSE"].idxmin())
    assert card["primary_feature_set"] == best["feature_set"] and card["xgboost_candidate"] == best["candidate"]
    assert not any("test" in c for c in sel.columns)

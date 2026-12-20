"""Focused unit & leakage tests for ForecastingAgent (Sec 6.3, T-2, T-3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents_core.agents.forecasting_agent import EXPERTS, ForecastingAgent, conformal_quantile
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.simulate import make_isolated_connect
from src.agents_core.types import Episode, Observation
from src.product import forecast as F
from src.product import pipeline as P
from src.product import validation as V
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"


def test_forecasting_decide_cadence_and_drift(tmp_path):
    conn = make_isolated_connect(tmp_path / "fc.db")
    agent = ForecastingAgent(connect_fn=conn)

    # Cached simulation day within cadence -> reuse
    obs_reuse = Observation(
        run_id="R1",
        agent=agent.name,
        context={
            "adaptive_forecast": True,
            "is_simulation": True,
            "has_cached_models": True,
            "drift_detected": False,
            "days_since_retrain": 3,
        },
        summary={"forecast_date": "2018-11-01"},
    )
    dec_reuse = agent.decide(obs_reuse)
    assert dec_reuse.chosen.params["retrain"] is False

    # Drift detected -> immediate retrain regardless of cadence (Q3)
    obs_drift = Observation(
        run_id="R2",
        agent=agent.name,
        context={
            "adaptive_forecast": True,
            "is_simulation": True,
            "has_cached_models": True,
            "drift_detected": True,
            "days_since_retrain": 1,
        },
        summary={"forecast_date": "2018-11-02"},
    )
    dec_drift = agent.decide(obs_drift)
    assert dec_drift.chosen.params["retrain"] is True
    assert dec_drift.chosen.params["drift_triggered"] is True


def test_forecasting_reward_and_hedge_learn(tmp_path):
    conn = make_isolated_connect(tmp_path / "fc_learn.db")
    agent = ForecastingAgent(connect_fn=conn)

    actual = [100.0] * 24
    ep_outputs = {
        "forecast_kwh": [96.0] * 24,
        "lower_kwh": [90.0] * 24,
        "upper_kwh": [110.0] * 24,
        "lower_95_kwh": [85.0] * 24,
        "upper_95_kwh": [115.0] * 24,
        "expert_preds": {
            "XGBoost": [99.0] * 24,
            "Random forest": [90.0] * 24,
            "Linear regression": [75.0] * 24,
            "Persistence": [80.0] * 24,
            "Quantile": [97.0] * 24,
        },
        "retrained": False,
    }
    rec = agent.reward({"episode_id": "EP-1", "outputs": ep_outputs}, {"actual_load": actual, "source": "simulated"})
    assert rec is not None
    assert rec.components["mae_kwh"] == pytest.approx(4.0, abs=1e-6)
    assert rec.components["observed_coverage"] == pytest.approx(1.0, abs=1e-6)
    assert rec.components["loss_XGBoost"] < rec.components["loss_Linear regression"]

    # Feed 5 identical rewarded episodes -> XGBoost weight should clearly overtake Linear regression
    episodes = []
    for i in range(5):
        ep_id = f"EP-H-{i}"
        r = agent.reward({"episode_id": ep_id, "outputs": ep_outputs}, {"actual_load": actual, "source": "simulated"})
        episodes.append(
            {
                "episode_id": ep_id,
                "forecast_date": f"2018-10-{10 + i:02d}",
                "observation": {"plant_key": "steel", "forecast_date": f"2018-10-{10 + i:02d}"},
                "outputs": ep_outputs,
                "reward": r.reward,
                "reward_components": r.components,
            }
        )
    upd = agent.learn(episodes)
    assert upd is not None and upd.new_version == "v2"
    w = upd.new_params["weights"]
    assert abs(sum(w.values()) - 1.0) < 1e-4
    assert w["XGBoost"] > w["Linear regression"]
    assert len(upd.new_params["conformal_residuals"]) == 5 * 24


def test_forecasting_page_hinkley_drift_trigger(tmp_path):
    conn = make_isolated_connect(tmp_path / "fc_drift.db")
    agent = ForecastingAgent(connect_fn=conn)

    # 5 low-error days followed by 5 high-error days -> Page-Hinkley triggers drift
    episodes = []
    for i in range(10):
        nmae = 0.03 if i < 5 else 0.35
        episodes.append(
            {
                "episode_id": f"EP-D-{i}",
                "forecast_date": f"2018-10-{10 + i:02d}",
                "observation": {"plant_key": "steel", "forecast_date": f"2018-10-{10 + i:02d}"},
                "outputs": {"retrained": False},
                "reward": -nmae,
                "reward_components": {
                    "neg_normalized_mae": -nmae,
                    "observed_coverage": 0.80,
                    "observed_coverage_95": 0.95,
                    "log_abs_residuals": [nmae] * 24,
                    **{f"loss_{m}": nmae for m in EXPERTS},
                },
            }
        )
    upd = agent.learn(episodes)
    assert upd is not None
    assert upd.new_params["drift_detected"] is True
    assert len(upd.new_params["drift_events"]) >= 1
    assert conformal_quantile(upd.new_params["conformal_residuals"], 0.20) > 0


def test_forecasting_adaptive_no_leakage(tmp_path):
    """T-3: Tampering with day D's actual load must not alter day D's adaptive forecast or intervals."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")
    raw = pd.read_csv(STEEL)
    rep = V.validate(raw, "timestamp", "load_kwh", "kWh")
    ds, _ = V.assemble(rep["hourly"])
    day = pd.Timestamp("2018-11-01")

    def _run_one(df_in: pd.DataFrame, db_file):
        conn = make_isolated_connect(db_file)
        agent = ForecastingAgent(connect_fn=conn)
        bus = InMemoryMessageBus(persist=True, connect_fn=conn)
        ext = F.extend_to(df_in, day, False)
        feat = F.features(ext)
        ctx = {
            "req": P.Request(raw=pd.DataFrame(), mapping={}, dataset_name="steel", forecast_day="2018-11-01"),
            "run_id": "RUN-LEAK-FC",
            "ds": df_in,
            "day": day,
            "shutdown": False,
            "ext": ext,
            "features": feat,
            "adaptive_forecast": True,
            "is_simulation": True,
            "round": 1,
        }
        res, _ = agent.execute_step(bus=bus, ctx=ctx)
        return res.data

    clean = _run_one(ds, tmp_path / "clean.db")
    ds_tampered = ds.copy()
    ds_tampered.loc[ds_tampered["timestamp"].dt.normalize() == day, C.TARGET_COL] *= 7.0
    tampered = _run_one(ds_tampered, tmp_path / "tampered.db")

    assert np.allclose(clean["forecast_kwh"], tampered["forecast_kwh"], atol=1e-6)
    assert np.allclose(clean["lower_kwh"], tampered["lower_kwh"], atol=1e-6)
    assert np.allclose(clean["upper_kwh"], tampered["upper_kwh"], atol=1e-6)
    assert np.allclose(clean["lower_95_kwh"], tampered["lower_95_kwh"], atol=1e-6)
    assert np.allclose(clean["upper_95_kwh"], tampered["upper_95_kwh"], atol=1e-6)

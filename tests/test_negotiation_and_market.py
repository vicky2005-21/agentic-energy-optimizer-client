"""Focused unit, integration, and leakage tests for Negotiation (7.3) and Market Signal Agent (7.1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents_core.agents.carbon_agent import CarbonAgent
from src.agents_core.agents.cost_agent import CostAgent
from src.agents_core.agents.market_signal_agent import (
    MarketSignalAgent,
    evaluate_signal_saving_loss,
    forecast_market_day,
    load_market_history,
)
from src.agents_core.agents.mediator_agent import (
    MediatorAgent,
    compute_pareto_front,
    select_nash_bargaining_point,
)
from src.agents_core.agents.production_agent import ProductionAgent
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.simulate import make_isolated_connect
from src.agents_core.types import MessageType, Observation
from src.product import pipeline as P
from src.product import scheduler as S
from src.utils import config as C


def test_pareto_nash_bargaining_and_safety_veto(tmp_path):
    """Sec 7.3 acceptance: Negotiated plan lies on Pareto front, satisfies all limits, <= 3 rounds."""
    conn = make_isolated_connect(tmp_path / "neg.db")
    bus = InMemoryMessageBus(persist=True, connect_fn=conn)

    hrs = np.arange(24)
    load = 120.0 + 40.0 * np.sin(2 * np.pi * (hrs - 6) / 24)
    # Anti-correlated price & carbon so there is a real trade-off along the Pareto front
    price = 0.08 + 0.06 * np.sin(2 * np.pi * (hrs - 15) / 24)
    carbon = 350.0 + 140.0 * np.sin(2 * np.pi * (hrs - 4) / 24)
    cfg = S.FacilityConfig(
        min_load_kwh=30.0,
        max_load_kwh=250.0,
        peak_cap_kwh=220.0,
        ramp_kwh=100.0,
        flexible_pct=25.0,
        batch_enabled=True,
        batch_movable=True,
        batch_power_kw=20.0,
        batch_duration_h=3,
    )

    cost_ag = CostAgent(connect_fn=conn)
    carb_ag = CarbonAgent(connect_fn=conn)
    prod_ag = ProductionAgent(connect_fn=conn)
    med_ag = MediatorAgent(connect_fn=conn)

    ctx = {
        "req": P.Request(raw=pd.DataFrame(), mapping={}, dataset_name="steel", forecast_day="2018-11-01"),
        "run_id": "RUN-NEG-1",
        "day": pd.Timestamp("2018-11-01"),
        "cfg": cfg,
        "load": load,
        "price": price,
        "carbon": carbon,
        "round": 1,
    }
    cost_ag.execute_step(bus=bus, ctx=ctx)
    carb_ag.execute_step(bus=bus, ctx=ctx)
    prod_ag.execute_step(bus=bus, ctx=ctx)
    med_res, med_ep = med_ag.execute_step(bus=bus, ctx=ctx)

    assert med_res.status == "SUCCESS"
    neg = ctx["negotiation"]
    assert neg["vetoed"] is False
    assert 1 <= neg["rounds"] <= 3
    assert len(neg["pareto_front"]) >= 2
    assert sum(1 for pt in neg["pareto_front"] if pt["is_nash"]) == 1

    # Verify agreed schedule passes deterministic Safety check (GR-2)
    s = S.day_signals(cfg, load, price, carbon)
    ck = S.safety_check(cfg, s, neg["agreed_result"])
    assert (ck[ck.status != "N/A"].status == "PASS").all()

    # Verify PROPOSAL, ACCEPT/CRITIQUE, REQUEST messages persisted on MessageBus
    hist = bus.history("RUN-NEG-1")
    types = {m.msg_type for m in hist}
    assert MessageType.PROPOSAL in types
    assert MessageType.REQUEST in types
    assert MessageType.ACCEPT in types

    # Test Mediator learn() updates stakeholder weights when engineer approves a carbon-heavy compromise
    ep_dict = {
        "episode_id": med_ep.episode_id,
        "observation": {"plant_key": "steel"},
        "outputs": {"utilities": {"cost": 0.4, "carbon": 0.95, "production": 0.5}},
    }
    rec = med_ag.reward(ep_dict, {"approved": True, "realised_cost_savings_pct": 4.0, "source": "simulated"})
    assert rec is not None and rec.reward > 1.0
    ep_dict["reward"] = rec.reward
    ep_dict["reward_components"] = rec.components
    upd = med_ag.learn([ep_dict])
    assert upd is not None
    assert upd.new_params["weights"]["carbon"] > upd.old_params["weights"]["carbon"]
    assert abs(sum(upd.new_params["weights"].values()) - 1.0) < 1e-3

    # Test objective agent reward() formulas (T-2)
    assert cost_ag.reward({"episode_id": "E1"}, {"realised_cost_savings_usd": 8.0, "ideal_cost_savings_usd": 10.0}).reward == pytest.approx(0.8)
    assert carb_ag.reward({"episode_id": "E2"}, {"realised_co2_avoided_kg": 45.0, "ideal_co2_avoided_kg": 50.0}).reward == pytest.approx(0.9)
    assert prod_ag.reward({"episode_id": "E3"}, {"production_score": 0.88, "limits_ok": True}).reward == pytest.approx(0.88)


def test_market_signal_forecast_no_leakage_and_saving_loss(tmp_path):
    """Sec 7.1 & T-3: Market forecasts never leak day D; downstream saving loss vs perfect signals is quantified."""
    if not C.MARKET_SIGNALS_FILE.exists():
        pytest.skip("market_signals_germany.csv missing")

    hist = load_market_history()
    day = pd.Timestamp("2018-11-01")
    clean_fc = forecast_market_day(day, history_df=hist)

    # Tamper with day D's actual price and carbon -> forecast for day D must be bit-for-bit identical!
    tampered = hist.copy()
    mask = tampered["timestamp"].dt.normalize() == day
    tampered.loc[mask, "electricity_price_usd_kwh"] *= 9.0
    tampered.loc[mask, "carbon_intensity_gco2_kwh"] *= 3.0
    tampered_fc = forecast_market_day(day, history_df=tampered)

    assert np.allclose(clean_fc["price"], tampered_fc["price"], atol=1e-9)
    assert np.allclose(clean_fc["carbon"], tampered_fc["carbon"], atol=1e-9)

    # Quantify downstream saving lost vs perfect signals
    true_rows = hist[mask]
    true_p = true_rows["electricity_price_usd_kwh"].values
    true_c = true_rows["carbon_intensity_gco2_kwh"].values
    load = np.full(24, 120.0)
    cfg = S.FacilityConfig(min_load_kwh=20.0, max_load_kwh=250.0, peak_cap_kwh=220.0, ramp_kwh=100.0, batch_power_kw=20.0)
    loss = evaluate_signal_saving_loss(cfg, load, clean_fc["price"], clean_fc["carbon"], true_p, true_c)
    assert loss["saving_lost_usd"] >= 0.0
    assert loss["perfect_signal_saving_usd"] >= loss["forecast_plan_saving_usd"] - 1e-4

    # Test MarketSignalAgent decide / reward / learn
    conn = make_isolated_connect(tmp_path / "mkt.db")
    agent = MarketSignalAgent(connect_fn=conn)
    obs = Observation(run_id="R-M1", agent=agent.name, context={"has_pub_price": True, "has_pub_carbon": False})
    dec = agent.decide(obs)
    assert dec.chosen.name == "published_price_forecast_carbon"

    ep = {
        "episode_id": "EP-M1",
        "outputs": {
            "price_pred": clean_fc["price"].tolist(),
            "carbon_pred": clean_fc["carbon"].tolist(),
            "price_gb": clean_fc["price_gb"].tolist(),
            "price_pers": clean_fc["price_pers"].tolist(),
            "carbon_gb": clean_fc["carbon_gb"].tolist(),
            "carbon_pers": clean_fc["carbon_pers"].tolist(),
        },
    }
    rec = agent.reward(
        ep,
        {
            "actual_price": true_p.tolist(),
            "actual_carbon": true_c.tolist(),
            "signal_saving_lost_usd": loss["saving_lost_usd"],
            "baseline_cost_usd": 200.0,
            "source": "actual",
        },
    )
    assert rec is not None and rec.reward <= 0.0
    ep["reward"] = rec.reward
    ep["reward_components"] = rec.components
    upd = agent.learn([ep])
    assert upd is not None and upd.new_version == "v2"

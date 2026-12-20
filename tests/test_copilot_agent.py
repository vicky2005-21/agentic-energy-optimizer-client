"""Tests for Copilot / Explanation Agent — T-7 20-question number-checker, what-if, offline fallback (Sec 7.7, GR-4)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.agents_core.agents.copilot_agent import (
    CopilotAgent,
    extract_numbers_from_text,
    verify_numbers_grounded,
)
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.simulate import make_isolated_connect
from src.agents_core.types import Observation
from src.product import pipeline as P
from src.product import scheduler as S
from src.product import store
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"

TWENTY_QUESTIONS = [
    "How much cost does this schedule save?",
    "How much CO2 is avoided on the forecast day?",
    "Where do savings come from (shifting vs less energy)?",
    "Did all deterministic safety checks pass?",
    "What was the held-out forecast WAPE and interval coverage?",
    "Why predict this load — what are the top SHAP feature drivers?",
    "What is the batch reactor schedule and flexibility configuration?",
    "Explain the calibrated promise and trust factor.",
    "What did the measured real day achieve?",
    "Summarize the multi-agent Pareto negotiation and Nash agreement.",
    "What is the approval status and how many agent messages were logged?",
    "Give me an overall summary of this run.",
    "What is the daily electricity bill before and after optimization?",
    "How many active constraints were checked?",
    "What are the CO2 emissions before and after?",
    "What if flexibility is 10%?",
    "What if we minimize cost only?",
    "What if we minimize carbon only?",
    "What if energy-neutral (zero energy change) is enforced?",
    "What if electricity price doubles?",
]


@pytest.fixture(scope="module")
def extended_steel_run(tmp_path_factory):
    """Run one extended steel analysis in an isolated DB so all 20 Copilot questions test real stored data."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")
    db = tmp_path_factory.mktemp("copilot_db") / "copilot.db"
    old_db = store.DB_PATH
    store.DB_PATH = db
    try:
        res = P.run(
            P.Request(
                raw=pd.read_csv(STEEL),
                mapping={"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"},
                dataset_name="steel_plant_2018.csv",
                forecast_day="2018-11-01",
                enable_extended_agents=True,
            )
        )
        run = store.get_run(res["run_id"])
        # Also create a BLOCKED run for UI-10 / blocked-run Copilot testing
        bad_cfg = dict(run["payload"]["config"])
        bad_cfg["min_load_kwh"] = 99999.0
        bad_cfg["max_load_kwh"] = 10.0
        blk = P.revise(res["run_id"], bad_cfg)
        blocked_run = store.get_run(blk["run_id"])
    finally:
        store.DB_PATH = old_db
    return db, run, blocked_run


def test_t7_twenty_questions_offline_no_api_key_all_grounded(extended_steel_run, monkeypatch):
    """T-7 & GR-4: Without any API key, all 20 questions pass strict number-checking and cite run_id."""
    db, run, _ = extended_steel_run
    monkeypatch.delenv("ENERGY_COPILOT_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    old_db = store.DB_PATH
    store.DB_PATH = db
    try:
        copilot = CopilotAgent(connect_fn=make_isolated_connect(db))
        for q in TWENTY_QUESTIONS:
            resp = copilot.answer(q, run)
            assert resp["number_check"]["grounded"] is True, (
                f"Ungrounded numbers {resp['number_check']['ungrounded']} for Q='{q}': {resp['answer']}"
            )
            assert run["run_id"] in resp["answer"], f"Missing run_id citation for Q='{q}'"
            assert len(resp["citations"]) >= 1
            assert resp["mode"] in ("offline_template", "live_optimizer")
            assert resp["rejected_llm"] is False
    finally:
        store.DB_PATH = old_db


def test_t7_number_checker_rejects_hallucinated_llm_and_falls_back(extended_steel_run, monkeypatch):
    """T-7: When an LLM invents numbers not in the run record, the number-checker MUST reject it."""
    db, run, _ = extended_steel_run
    monkeypatch.delenv("ENERGY_COPILOT_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def hallucinating_llm(prompt: str) -> str:
        return "This schedule magically saves $99999.99 (87.65% reduction) and cuts 42424 kg of CO2."

    old_db = store.DB_PATH
    store.DB_PATH = db
    try:
        copilot = CopilotAgent(llm_fn=hallucinating_llm, connect_fn=make_isolated_connect(db))
        resp = copilot.answer("How much cost does this schedule save?", run)
        assert resp["rejected_llm"] is True
        assert resp["mode"] == "template_fallback_after_llm_rejection"
        assert 99999.99 in resp["rejected_numbers"]
        assert 87.65 in resp["rejected_numbers"]
        assert 42424.0 in resp["rejected_numbers"]
        assert resp["number_check"]["grounded"] is True
        assert run["run_id"] in resp["answer"]

        # Conversely, a grounded LLM response using exact numbers from the run passes!
        acc = run["payload"]["accounting"]
        def grounded_llm(prompt: str) -> str:
            return (
                f"Run {run['run_id']} saves ${acc['cost_savings_usd']:,.2f} "
                f"({acc['cost_savings_pct']:.1f}%) and avoids {acc['co2_avoided_kg']:,.1f} kg CO2."
            )

        copilot_ok = CopilotAgent(llm_fn=grounded_llm, connect_fn=make_isolated_connect(db))
        resp_ok = copilot_ok.answer("How much cost does this schedule save?", run)
        assert resp_ok["rejected_llm"] is False
        assert resp_ok["mode"] == "llm_verified"
        assert resp_ok["number_check"]["grounded"] is True
    finally:
        store.DB_PATH = old_db


def test_what_if_calls_real_cvxpy_optimizer(extended_steel_run, monkeypatch):
    """Sec 7.7: What-if questions call the real CVXPY optimizer and match live S.solve()+S.account()."""
    db, run, _ = extended_steel_run
    monkeypatch.delenv("ENERGY_COPILOT_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    old_db = store.DB_PATH
    store.DB_PATH = db
    try:
        copilot = CopilotAgent(connect_fn=make_isolated_connect(db))
        resp = copilot.answer("What if flexibility is 10%?", run)
        assert resp["mode"] == "live_optimizer"
        assert resp["number_check"]["grounded"] is True

        # Independently verify exact savings against live optimizer
        d = P.day_inputs(run)
        cfg_d = dict(run["payload"]["config"])
        cfg_d["flexible_pct"] = 10.0
        cfg = S.FacilityConfig.from_dict(cfg_d)
        s = S.day_signals(cfg, d["load"], d["price"], d["carbon"])
        r = S.solve(cfg, s)
        acc = S.account(r["x"], s["X0"], s["p"], s["c"])
        assert f"${acc['cost_savings_usd']:,.2f}" in resp["answer"]
    finally:
        store.DB_PATH = old_db


def test_copilot_handles_blocked_run_and_agent_lifecycle(extended_steel_run):
    """UI-10 & T-2: Copilot handles BLOCKED runs cleanly and implements decide/act/reward."""
    db, run, blocked_run = extended_steel_run
    assert blocked_run["status"] == "BLOCKED"
    conn = make_isolated_connect(db)
    copilot = CopilotAgent(connect_fn=conn)
    bus = InMemoryMessageBus(persist=True, connect_fn=conn)

    resp = copilot.answer("Why was this run blocked?", blocked_run)
    assert resp["mode"] == "offline_template"
    assert resp["number_check"]["grounded"] is True
    assert "BLOCKED" in resp["answer"] and blocked_run["run_id"] in resp["answer"]

    obs = Observation(run_id=run["run_id"], agent=copilot.name, context={"question": "What if flexibility is 15%?"})
    dec = copilot.decide(obs)
    assert dec.chosen.name == "route_to_optimizer_whatif"

    old_db = store.DB_PATH
    store.DB_PATH = db
    try:
        ctx = {"run_id": run["run_id"], "stored_run": run, "copilot_question": "How much CO2 is avoided?", "round": 1}
        act_res = copilot.act(dec, ctx, bus=bus)
        assert act_res.status == "SUCCESS" and act_res.data["grounded"] is True
    finally:
        store.DB_PATH = old_db

    r_good = copilot.reward({"episode_id": "EP-C1", "outputs": {"grounded": True}}, {"copilot_helpful": True})
    r_bad = copilot.reward({"episode_id": "EP-C2", "outputs": {"grounded": False}}, {"copilot_helpful": True})
    assert r_good is not None and r_good.reward == 1.0
    assert r_bad is not None and r_bad.reward == -1.0
    assert copilot.learn([]) is None
    assert extract_numbers_from_text("RUN-20260101-000000-aa11 on 2018-11-01 at 18:00 cuts CO2 by 12.5%") == [12.5]
    chk = verify_numbers_grounded("Invents 77777.0 kWh", run)
    assert chk["grounded"] is False and 77777.0 in chk["ungrounded"]

"""Phase 1 regression test against pre-refactor golden outputs (Q4a, GR-1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.product import pipeline as P
from src.product import store
from src.utils import config as C

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "phase1_baseline_steel_2018_11_01.json"
STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"
MAP = {"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"}


def test_refactored_pipeline_matches_pre_refactor_golden_baseline(tmp_path):
    """Same inputs (steel sample, 2018-11-01, default config) must reproduce pre-refactor outputs within 1e-6."""
    assert FIXTURE_PATH.exists(), "Pre-refactor golden fixture missing"
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")

    ref = json.loads(FIXTURE_PATH.read_text())
    db_path = tmp_path / "regression.db"
    old_db = store.DB_PATH
    store.DB_PATH = db_path
    try:
        res = P.run(
            P.Request(
                raw=pd.read_csv(STEEL),
                mapping=MAP,
                dataset_name="steel",
                forecast_day=ref["forecast_day"],
            )
        )
        run = store.get_run(res["run_id"])
        episodes = store.get_episodes(run_id=res["run_id"])
        messages = store.get_messages(run_id=res["run_id"])
        chain = store.verify_audit_chain()
    finally:
        store.DB_PATH = old_db

    assert run["status"] == ref["status"]
    assert run["approval_status"] == ref["approval_status"]
    assert run["dataset_hash"] == ref["dataset_hash"]

    p = run["payload"]
    fc = store.frame(p["forecast"]["forecast"])
    assert np.allclose(fc["forecast_kwh"].values, ref["forecast_kwh"], atol=1e-6)
    assert np.allclose(fc["lower_kwh"].values, ref["lower_kwh"], atol=1e-6)
    assert np.allclose(fc["upper_kwh"].values, ref["upper_kwh"], atol=1e-6)

    assert np.allclose(p["result"]["x"], ref["schedule_x"], atol=1e-6)
    assert np.allclose(p["result"]["y"], ref["schedule_y"], atol=1e-6)
    assert np.allclose(p["result"]["b"], ref["schedule_b"], atol=1e-6)
    assert p["result"]["batch_start"] == ref["batch_start"]

    for key, expected in ref["accounting"].items():
        actual = p["accounting"][key]
        if isinstance(expected, bool):
            assert actual is expected, f"accounting[{key}] mismatch"
        else:
            assert abs(float(actual) - float(expected)) <= 1e-6, f"accounting[{key}]: {actual} vs {expected}"

    if ref["measured_real"] is not None:
        for key, expected in ref["measured_real"].items():
            actual = p["measured"]["real"][key]
            if isinstance(expected, bool):
                assert actual is expected
            else:
                assert abs(float(actual) - float(expected)) <= 1e-6

    ck = store.frame(p["checks"])
    assert len(ck) == len(ref["safety_checks"])
    for got, exp in zip(ck.to_dict("records"), ref["safety_checks"], strict=True):
        assert got["constraint"] == exp["constraint"]
        assert got["status"] == exp["status"]
        assert abs(float(got["margin"]) - float(exp["margin"])) <= 1e-6

    # Also verify new Phase 1 persistence artifacts were written cleanly
    assert len(episodes) == 9
    assert len(messages) >= 9
    assert chain["ok"] is True and chain["checked"] == 1

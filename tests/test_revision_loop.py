"""Tests for the agent_assisted challenge -> revise -> recheck loop (Task 4, Ground rules 1–6)."""
from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.product import pipeline as P
from src.product import scheduler as S
from src.product import store
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"
GOLDEN = Path(__file__).resolve().parent / "fixtures" / "phase1_baseline_steel_2018_11_01.json"


@pytest.fixture()
def isolated_db(tmp_path):
    old = store.DB_PATH
    store.DB_PATH = tmp_path / "rev_loop.db"
    yield store.DB_PATH
    store.DB_PATH = old


def _synthetic_plant_df(n_days: int = 45, base_val: float = 100.0) -> pd.DataFrame:
    """Small deterministic hourly plant DataFrame (fast for unit tests)."""
    idx = pd.date_range("2020-01-01", periods=n_days * 24, freq="h")
    hrs = idx.hour.values
    # Smooth, predictable daily curve peaking around 14:00, low at night (00:00-05:00)
    load = base_val + 15.0 * np.sin(2.0 * np.pi * (hrs - 8) / 24.0)
    # Clear price spread: cheap at night (01:00-04:00), expensive in evening (17:00-20:00)
    price = np.where((hrs >= 17) & (hrs <= 20), 0.25, np.where((hrs >= 1) & (hrs <= 4), 0.04, 0.12))
    carbon = np.where((hrs >= 17) & (hrs <= 20), 500.0, np.where((hrs >= 1) & (hrs <= 4), 200.0, 350.0))
    return pd.DataFrame(
        {
            "timestamp": idx,
            "load_kwh": np.round(load, 2),
            "price_usd_kwh": price,
            "carbon_g_kwh": carbon,
        }
    )


SYNTH_MAP = {
    "time_col": "timestamp",
    "load_col": "load_kwh",
    "unit": "kWh",
    "price_col": "price_usd_kwh",
    "price_unit": "USD per kWh",
    "carbon_col": "carbon_g_kwh",
}


def _make_scenarios(load_24: np.ndarray, offsets: list[np.ndarray]) -> dict:
    """Build a frozen scenario dict from explicit hourly offset arrays."""
    sc_loads = np.array([np.clip(load_24 + off, 0.0, None) for off in offsets], dtype=float)
    return {
        "n_scenarios": len(offsets),
        "load": sc_loads,
        "price": np.tile(np.full(24, 0.12), (len(offsets), 1)),
        "carbon": np.tile(np.full(24, 350.0), (len(offsets), 1)),
    }


def _base_cfg(**overrides) -> dict:
    cfg = S.FacilityConfig(
        mode="cost",
        flexible_pct=20.0,
        energy_tolerance_pct=2.0,
        min_load_kwh=50.0,
        max_load_kwh=140.0,
        peak_cap_kwh=130.0,
        ramp_kwh=80.0,
        batch_enabled=False,
        batch_movable=False,
    ).to_dict()
    cfg.update(overrides)
    return cfg


def test_1_clean_day_single_candidate_no_fake_critique(isolated_db):
    """1. Clean day: P1 passes nominal Safety & Risk stress-test -> 1 candidate, READY_FOR_REVIEW, no CRITIQUE."""
    raw = _synthetic_plant_df()
    # Benign scenarios: tiny +-2 kWh jitter well inside [50, 130] limits
    day_load = raw.tail(24)["load_kwh"].values
    frozen = _make_scenarios(day_load, [np.full(24, (-1.0 if i % 2 == 0 else 1.0)) for i in range(10)])

    res = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_clean",
            forecast_day="2020-02-14",
            config=_base_cfg(),
            mode="agent_assisted",
            min_scenario_pass_rate=0.80,
            revision_seed=42,
            frozen_scenarios=frozen,
        )
    )
    run = store.get_run(res["run_id"])
    msgs = store.get_messages(res["run_id"])
    p = run["payload"]

    assert res["status"] == "COMPLETED"
    assert p["revision_outcome"] == "READY_FOR_REVIEW"
    assert len(p["candidates"]) == 1
    assert p["active_candidate_id"] == "P1"
    assert p["candidates"][0]["safety_verdict"]["passed"] is True
    assert p["candidates"][0]["risk_verdict"]["passed"] is True
    assert not (msgs["type"] == "CRITIQUE").any()


def test_2_risky_day_critique_revises_p1_to_p2_and_passes(isolated_db):
    """2. Risky day: P1 fails stress criterion -> CRITIQUE -> P2 tightens critiqued hours -> fresh verdicts -> READY_FOR_REVIEW."""
    raw = _synthetic_plant_df()
    day_load = raw.tail(24)["load_kwh"].values
    # Optimizer wants to shift extra load into cheap night hours 01:00-04:00 (where baseline load ~ 86-93 kWh).
    # Create frozen scenarios where 6 of 10 scenarios spike at 03:00 to 122 kWh (baseline <= 130 OK,
    # but adding +18 kWh extra load pushes 03:00 to 140 > peak_cap 130!).
    offsets = []
    for i in range(10):
        off = np.zeros(24)
        if i < 6:
            off[3] = 122.0 - day_load[3]
        offsets.append(off)
    frozen = _make_scenarios(day_load, offsets)

    res = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_risky",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=130.0, max_load_kwh=140.0),
            mode="agent_assisted",
            min_scenario_pass_rate=0.80,
            revision_seed=42,
            frozen_scenarios=frozen,
        )
    )
    run = store.get_run(res["run_id"])
    msgs = store.get_messages(res["run_id"])
    p = run["payload"]
    cands = p["candidates"]

    assert res["status"] == "COMPLETED"
    assert p["revision_outcome"] == "READY_FOR_REVIEW"
    assert len(cands) >= 2
    p1, p2 = cands[0], cands[1]
    assert p1["candidate_id"] == "P1" and p2["candidate_id"] == "P2"
    assert p2["parent_id"] == "P1"

    # CRITIQUE message exists and is linked to Optimization's P2 PROPOSAL via parent_event_id
    critiques = msgs[msgs["type"] == "CRITIQUE"]
    assert len(critiques) >= 1
    cr_payload = json.loads(critiques.iloc[0]["payload_json"])
    assert cr_payload["candidate_id"] == "P1"
    assert any(fh["hour"] == 3 for fh in cr_payload["failing_hours"])
    assert cr_payload["suggested_restriction"] is not None

    p2_props = msgs[(msgs["type"] == "PROPOSAL") & (msgs["round"] == 2)]
    assert len(p2_props) == 1
    p2_prop_payload = json.loads(p2_props.iloc[0]["payload_json"])
    assert p2_prop_payload["parent_event_id"] == cr_payload["event_id"]

    # P2 has stricter restriction and differs at critiqued hour 03:00
    assert p2["restrictions"] != p1["restrictions"]
    assert abs(p2["hourly_x"][3] - p1["hourly_x"][3]) > 0.5
    assert p2["hourly_x"][3] < p1["hourly_x"][3]

    # Fresh verdicts keyed by P2's fingerprint; P1 verdicts marked superseded
    assert p1["safety_verdict"]["superseded"] is True
    assert p1["risk_verdict"]["superseded"] is True
    assert p2["fingerprint"] != p1["fingerprint"]
    assert p2["safety_verdict"]["fingerprint"] == p2["fingerprint"] and p2["safety_verdict"]["passed"] is True
    assert p2["risk_verdict"]["fingerprint"] == p2["fingerprint"] and p2["risk_verdict"]["passed"] is True
    assert p2["risk_verdict"]["pass_rate"] >= 0.80


def test_3_persistent_risk_stops_in_hold(isolated_db):
    """3. Persistent risk (baseline itself breaches cap in >20% scenarios) -> stops cleanly in HOLD."""
    raw = _synthetic_plant_df()
    day_load = raw.tail(24)["load_kwh"].values
    # Unshifted baseline itself reaches 145 > peak_cap 130 in 6/10 scenarios at 14:00 (shifting cannot fix)
    offsets = []
    for i in range(10):
        off = np.zeros(24)
        if i < 6:
            off[14] = 145.0 - day_load[14]
        offsets.append(off)
    frozen = _make_scenarios(day_load, offsets)

    res = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_persist",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=130.0, max_load_kwh=150.0, flexible_pct=5.0),
            mode="agent_assisted",
            min_scenario_pass_rate=0.80,
            max_rounds=3,
            revision_seed=42,
            frozen_scenarios=frozen,
        )
    )
    run = store.get_run(res["run_id"])
    p = run["payload"]

    assert res["status"] == "HOLD"
    assert run["status"] == "HOLD"
    assert run["approval_status"] == "NOT_RELEASED"
    assert p["revision_outcome"] == "HOLD"
    assert len(p["candidates"]) == 1
    assert p["hold_reason"] == "Baseline itself fails stress test — shifting cannot fix this"
    assert len(p["candidates"][0]["risk_verdict"]["baseline_failures"]) >= 1
    # Fix 2: no stale PENDING Diagnosis Agent step row on HOLD runs
    steps_df = store.get_steps(res["run_id"])
    assert not (steps_df["status"] == "PENDING").any()
    assert len(steps_df[steps_df["agent"].str.startswith("Diagnosis Agent")]) == 1


def test_4_impossible_day_hold_with_binding_limit_named(isolated_db):
    """4. Impossible day (min_load > max_load) -> no feasible candidate -> HOLD naming the binding limit."""
    raw = _synthetic_plant_df()
    day_load = raw.tail(24)["load_kwh"].values
    frozen = _make_scenarios(day_load, [np.zeros(24) for _ in range(5)])

    res = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_impossible",
            forecast_day="2020-02-14",
            config=_base_cfg(min_load_kwh=200.0, max_load_kwh=120.0),
            mode="agent_assisted",
            frozen_scenarios=frozen,
        )
    )
    run = store.get_run(res["run_id"])
    p = run["payload"]

    assert res["status"] == "HOLD"
    assert run["approval_status"] == "NOT_RELEASED"
    assert p["candidates"][0]["solver_status"] == "BLOCKED"
    assert "Minimum operating load" in (p.get("hold_reason") or "")


def test_5_no_verdict_carryover_and_hold_cannot_be_approved(isolated_db):
    """5. Approving P2 with P1's fingerprint, approving superseded P1, or approving HOLD is rejected."""
    raw = _synthetic_plant_df()
    day_load = raw.tail(24)["load_kwh"].values
    offsets = [np.array([0.0] * 3 + [122.0 - day_load[3]] + [0.0] * 20) if i < 6 else np.zeros(24) for i in range(10)]
    frozen = _make_scenarios(day_load, offsets)

    res = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_nocarry",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=130.0, max_load_kwh=140.0),
            mode="agent_assisted",
            min_scenario_pass_rate=0.80,
            frozen_scenarios=frozen,
        )
    )
    run = store.get_run(res["run_id"])
    p1, p2 = run["payload"]["candidates"][0], run["payload"]["candidates"][1]

    # Trying to approve P2 with P1's fingerprint -> REJECTED!
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        store.set_approval(
            res["run_id"],
            "APPROVED",
            "attempt carryover",
            "eng",
            candidate_id="P2",
            verdict_fingerprint=p1["fingerprint"],
        )

    # Trying to approve superseded P1 -> REJECTED!
    with pytest.raises(ValueError, match="superseded"):
        store.set_approval(res["run_id"], "APPROVED", "attempt old", "eng", candidate_id="P1")

    # Approving active P2 with P2's fresh fingerprint -> SUCCEEDS!
    store.set_approval(
        res["run_id"],
        "APPROVED",
        "verified P2",
        "eng",
        candidate_id="P2",
        verdict_fingerprint=p2["fingerprint"],
    )
    assert store.get_run(res["run_id"])["approval_status"] == "APPROVED"

    # Approving a HOLD run -> REJECTED!
    res_hold = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_hold_block",
            forecast_day="2020-02-14",
            config=_base_cfg(min_load_kwh=200.0, max_load_kwh=120.0),
            mode="agent_assisted",
            frozen_scenarios=frozen,
        )
    )
    assert res_hold["status"] == "HOLD"
    with pytest.raises(ValueError, match="HOLD"):
        store.set_approval(res_hold["run_id"], "APPROVED", "try approving hold", "eng")


def test_6_revision_restrictions_only_tighten():
    """6. Ground rule 2: restrictions may only tighten — never raise flexibility, loosen caps, or remove constraints."""
    r1 = S.validate_restrictions_only_tighten({}, {"max_extra_load_kwh": {3: 12.0}, "lock_batch": True})
    assert r1 == {"max_extra_load_kwh": {3: 12.0}, "lock_batch": True}

    # Tightening further is allowed
    r2 = S.validate_restrictions_only_tighten(r1, {"max_extra_load_kwh": {3: 8.0}, "max_total_shift_kwh": 50.0})
    assert r2["max_extra_load_kwh"][3] == 8.0 and r2["lock_batch"] is True and r2["max_total_shift_kwh"] == 50.0

    # Loosening an hourly cap is forbidden
    with pytest.raises(ValueError, match="relaxation forbidden"):
        S.validate_restrictions_only_tighten(r2, {"max_extra_load_kwh": {3: 10.0}})

    # Unlocking a locked batch is forbidden
    with pytest.raises(ValueError, match="unlock"):
        S.validate_restrictions_only_tighten(r2, {"lock_batch": False})

    # Increasing max_total_shift_kwh is forbidden
    with pytest.raises(ValueError, match="relaxation forbidden"):
        S.validate_restrictions_only_tighten(r2, {"max_total_shift_kwh": 80.0})

    # Passing relaxing keys (like flexible_pct or peak_cap_kwh) is forbidden
    with pytest.raises(ValueError, match="Unsupported or relaxing"):
        S.validate_restrictions_only_tighten(r1, {"flexible_pct": 40.0})


def test_7_standard_mode_regression_matches_phase1_fixture(isolated_db):
    """7. Ground rule 1: standard mode produces exact 9-row agent_steps and matches Phase 1 golden fixture."""
    if not STEEL.exists() or not GOLDEN.exists():
        pytest.skip("steel_plant_2018.csv or Phase 1 golden fixture missing")
    gold = json.loads(GOLDEN.read_text(encoding="utf-8"))
    res = P.run(
        P.Request(
            raw=pd.read_csv(STEEL),
            mapping={"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"},
            dataset_name="steel_plant_2018.csv",
            forecast_day="2018-11-01",
            mode="standard",
        )
    )
    assert res["status"] == "COMPLETED"
    assert len(res["steps"]) == 9
    run = store.get_run(res["run_id"])
    acc = run["payload"]["accounting"]
    assert abs(acc["cost_savings_usd"] - gold["accounting"]["cost_savings_usd"]) < 1e-6
    assert abs(acc["co2_avoided_kg"] - gold["accounting"]["co2_avoided_kg"]) < 1e-6
    assert "candidates" not in run["payload"]


def test_8_determinism_same_seed_gives_identical_candidates_and_messages(isolated_db):
    """8. Determinism: same seed + frozen scenarios produce identical candidates and message sequence."""
    raw = _synthetic_plant_df()
    day_load = raw.tail(24)["load_kwh"].values
    offsets = [np.array([0.0] * 3 + [122.0 - day_load[3]] + [0.0] * 20) if i < 6 else np.zeros(24) for i in range(10)]
    frozen = _make_scenarios(day_load, offsets)

    def _run_once():
        r = P.run(
            P.Request(
                raw=raw,
                mapping=SYNTH_MAP,
                dataset_name="synth_det",
                forecast_day="2020-02-14",
                config=_base_cfg(peak_cap_kwh=130.0, max_load_kwh=140.0),
                mode="agent_assisted",
                min_scenario_pass_rate=0.80,
                revision_seed=123,
                frozen_scenarios=frozen,
            )
        )
        run = store.get_run(r["run_id"])
        msgs = store.get_messages(r["run_id"])
        return run["payload"]["candidates"], [(m.round, m.sender, m.type) for m in msgs.itertuples()]

    c1, m1 = _run_once()
    c2, m2 = _run_once()
    assert [c["fingerprint"] for c in c1] == [c["fingerprint"] for c in c2]
    assert [c["hourly_x"] for c in c1] == [c["hourly_x"] for c in c2]
    assert [c["restrictions"] for c in c1] == [c["restrictions"] for c in c2]
    assert m1 == m2

    # Also verify every updated dashboard page compiles cleanly
    for page in (
        "dashboard/product_ui.py",
        "dashboard/product/p01_overview.py",
        "dashboard/product/p02_new_analysis.py",
        "dashboard/product/p03_agent_execution.py",
        "dashboard/product/p06_safety.py",
        "dashboard/product/p07_recommendations.py",
        "dashboard/product/p10_negotiation.py",
        "dashboard/product/p12_agent_brain.py",
        "dashboard/product/p13_agent_communication.py",
        "dashboard/product/p16_how_agents_think.py",
    ):
        py_compile.compile(page, doraise=True)


def test_9_baseline_failure_excluded_from_shift_failure_and_real_steel_2018_12_30(isolated_db):
    """Fix 1 & Fix 2: Baseline-identical violations do not count as shift failures; baseline-failing day stops at P1 in HOLD."""
    raw = _synthetic_plant_df()
    day_load = raw.tail(24)["load_kwh"].values
    # 1 of 10 scenarios has unshifted baseline spike at 14:00 (145 > 130), so baseline passes 9/10 = 90% >= 80%.
    # Because that 1 violation is already in the unshifted baseline, candidate P1 passes 10/10 shift-induced checks!
    offsets = [np.array([0.0] * 14 + [145.0 - day_load[14]] + [0.0] * 9) if i == 0 else np.zeros(24) for i in range(10)]
    frozen = _make_scenarios(day_load, offsets)

    res_ok = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_base_1_of_10",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=130.0, max_load_kwh=150.0),
            mode="agent_assisted",
            min_scenario_pass_rate=0.80,
            frozen_scenarios=frozen,
        )
    )
    run_ok = store.get_run(res_ok["run_id"])
    rv_ok = run_ok["payload"]["candidates"][0]["risk_verdict"]
    assert res_ok["status"] == "COMPLETED"
    assert len(run_ok["payload"]["candidates"]) == 1
    assert rv_ok["baseline_passed_scenarios"] == 9
    assert rv_ok["passed_scenarios"] == 10
    assert len(rv_ok["baseline_failures"]) >= 1

    # Real steel 2018-12-30: unshifted baseline itself fails stress criterion -> stops immediately at P1 in HOLD
    if STEEL.exists():
        res_30 = P.run(
            P.Request(
                raw=pd.read_csv(STEEL),
                mapping={"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"},
                dataset_name="steel_plant_2018.csv",
                forecast_day="2018-12-30",
                mode="agent_assisted",
                min_scenario_pass_rate=0.80,
                revision_seed=42,
            )
        )
        run_30 = store.get_run(res_30["run_id"])
        p_30 = run_30["payload"]
        steps_30 = store.get_steps(res_30["run_id"])
        assert res_30["status"] == "HOLD"
        assert len(p_30["candidates"]) == 1
        assert p_30["hold_reason"] == "Baseline itself fails stress test — shifting cannot fix this"
        assert len(p_30["candidates"][0]["risk_verdict"]["baseline_failures"]) >= 1
        assert not (steps_30["status"] == "PENDING").any()


def test_b2_insight_risk_before_savings_cannot_be_overridden():
    """B2: Same saving with two different risk verdicts gives different headline and card order."""
    from src.agents_core.agents.insight_agent import rank_insight_cards

    learned_savings_first = [
        "cost_savings",
        "co2_reduction",
        "batch_schedule",
        "forecast_accuracy",
        "constraint_safety",
    ]

    run_clean = {
        "run_id": "RUN-CLEAN",
        "status": "COMPLETED",
        "payload": {
            "accounting": {"cost_savings_usd": 14.79, "cost_savings_pct": 4.2},
            "active_candidate_id": "P1",
            "candidates": [
                {
                    "candidate_id": "P1",
                    "accounting": {"cost_savings_usd": 14.79},
                    "safety_verdict": {"passed": True, "failed_constraints": []},
                    "risk_verdict": {"passed": True, "passed_scenarios": 18, "n_scenarios": 20, "pass_rate": 0.90},
                }
            ],
        },
    }
    run_risky = {
        "run_id": "RUN-RISKY",
        "status": "HOLD",
        "payload": {
            "accounting": {"cost_savings_usd": 14.79, "cost_savings_pct": 4.2},
            "active_candidate_id": "P1",
            "revision_outcome": "HOLD",
            "hold_reason": "Stress pass rate 25% < 80%",
            "candidates": [
                {
                    "candidate_id": "P1",
                    "accounting": {"cost_savings_usd": 14.79},
                    "safety_verdict": {"passed": True, "failed_constraints": []},
                    "risk_verdict": {"passed": False, "passed_scenarios": 5, "n_scenarios": 20, "pass_rate": 0.25},
                }
            ],
        },
    }

    r_clean = rank_insight_cards(run_clean, learned_order=learned_savings_first)
    r_risky = rank_insight_cards(run_risky, learned_order=learned_savings_first)

    assert r_clean["banner"]["headline"] != r_risky["banner"]["headline"]
    assert "Fails 15 of 20 stress cases" in r_risky["banner"]["headline"]
    assert r_risky["banner"]["risk_first"] is True
    # Learned order put cost_savings first, yet constraint_safety MUST be pinned first on risky run
    assert r_risky["card_order"][0] == "constraint_safety"
    assert r_clean["card_order"][0] == "cost_savings"

    # Revised plan shows explicit saving trade-off
    run_revised = {
        "run_id": "RUN-REV",
        "status": "COMPLETED",
        "payload": {
            "accounting": {"cost_savings_usd": 14.33},
            "active_candidate_id": "P3",
            "candidates": [
                {"candidate_id": "P1", "accounting": {"cost_savings_usd": 14.79}, "safety_verdict": {"passed": True}},
                {
                    "candidate_id": "P3",
                    "accounting": {"cost_savings_usd": 14.33},
                    "safety_verdict": {"passed": True, "failed_constraints": []},
                    "risk_verdict": {"passed": True, "passed_scenarios": 18, "n_scenarios": 20, "pass_rate": 0.90},
                },
            ],
        },
    }
    r_rev = rank_insight_cards(run_revised, learned_order=learned_savings_first)
    assert "P1 $14.79 → P3 $14.33 to pass 90% of stress cases" in r_rev["banner"]["headline"]


def test_b3_report_manifest_draft_watermark_and_superseded_refusal(isolated_db):
    """B3: Export manifest tracks candidate/fingerprint; superseded & HOLD exports are DRAFT and not current."""
    from src.product import report as R

    raw = _synthetic_plant_df()
    day_load = raw.tail(24)["load_kwh"].values
    offsets = [np.array([0.0] * 3 + [122.0 - day_load[3]] + [0.0] * 20) if i < 6 else np.zeros(24) for i in range(10)]
    frozen = _make_scenarios(day_load, offsets)

    res = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_b3",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=130.0, max_load_kwh=140.0),
            mode="agent_assisted",
            min_scenario_pass_rate=0.80,
            frozen_scenarios=frozen,
        )
    )
    run = store.get_run(res["run_id"])
    # Export P1 (superseded by P2)
    m_p1 = R.build_export_manifest(run, candidate_id="P1")
    assert m_p1["is_superseded"] is True
    assert m_p1["is_current"] is False
    assert m_p1["watermark"] == "DRAFT / NOT APPROVED"
    assert R.is_export_current(m_p1, run) is False

    # Export active P2 before approval -> still DRAFT / NOT APPROVED, but is_current is True
    m_p2_unapproved = R.build_export_manifest(run, candidate_id="P2")
    assert m_p2_unapproved["is_superseded"] is False
    assert m_p2_unapproved["is_current"] is True
    assert m_p2_unapproved["watermark"] == "DRAFT / NOT APPROVED"
    assert R.is_export_current(m_p2_unapproved, run) is True

    # Approve P2 -> APPROVED FINAL
    p2_fp = run["payload"]["candidates"][1]["fingerprint"]
    store.set_approval(res["run_id"], "APPROVED", "ok", "eng", candidate_id="P2", verdict_fingerprint=p2_fp)
    run_approved = store.get_run(res["run_id"])
    m_p2_approved = R.build_export_manifest(run_approved)
    assert m_p2_approved["watermark"] == "APPROVED FINAL"
    assert m_p2_approved["is_draft"] is False
    assert len(m_p2_approved["revision_history"]) == 2
    payload_json = json.loads(R.build_json(run_approved).decode("utf-8"))
    assert payload_json["manifest"]["candidate_id"] == "P2"
    assert payload_json["manifest"]["watermark"] == "APPROVED FINAL"

    # HOLD run -> always DRAFT / NOT APPROVED and never current
    res_hold = P.run(
        P.Request(
            raw=raw,
            mapping=SYNTH_MAP,
            dataset_name="synth_b3_hold",
            forecast_day="2020-02-14",
            config=_base_cfg(min_load_kwh=200.0, max_load_kwh=120.0),
            mode="agent_assisted",
            frozen_scenarios=frozen,
        )
    )
    run_hold = store.get_run(res_hold["run_id"])
    m_hold = R.build_export_manifest(run_hold)
    assert m_hold["watermark"] == "DRAFT / NOT APPROVED"
    assert m_hold["is_current"] is False
    assert R.is_export_current(m_hold, run_hold) is False


def test_b4_data_quality_restrict_feature_fallback_and_clean_day(isolated_db):
    """B4: Hiding yesterday 15:00 excludes lag_24; hiding weekly too uses fallback or HOLD; clean day has no retry."""
    raw_clean = _synthetic_plant_df()
    day_load = raw_clean.tail(24)["load_kwh"].values
    frozen_clean = _make_scenarios(day_load, [np.zeros(24) for _ in range(10)])

    # 1. Clean day -> RELEASE, core_14, zero retries, zero REQUEST messages
    res_clean = P.run(
        P.Request(
            raw=raw_clean,
            mapping=SYNTH_MAP,
            dataset_name="synth_b4_clean",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=150.0, max_load_kwh=160.0),
            mode="agent_assisted",
            frozen_scenarios=frozen_clean,
        )
    )
    run_clean = store.get_run(res_clean["run_id"])
    dr_clean = run_clean["payload"]["data_release"]
    msgs_clean = store.get_messages(res_clean["run_id"])
    assert dr_clean["decision"] == "RELEASE"
    assert run_clean["payload"]["feature_selection"]["selected"] == "core_14"
    assert not (msgs_clean["type"] == "REQUEST").any()

    # 2. Hide yesterday's 15:00 reading (2020-02-13 15:00) -> RESTRICT, chosen feature set excludes lag_24
    raw_yest = raw_clean.copy()
    raw_yest.loc[raw_yest["timestamp"] == "2020-02-13 15:00:00", "load_kwh"] = np.nan
    res_yest = P.run(
        P.Request(
            raw=raw_yest,
            mapping=SYNTH_MAP,
            dataset_name="synth_b4_yest",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=150.0, max_load_kwh=160.0),
            mode="agent_assisted",
            frozen_scenarios=frozen_clean,
        )
    )
    run_yest = store.get_run(res_yest["run_id"])
    dr_yest = run_yest["payload"]["data_release"]
    feat_yest = run_yest["payload"]["feature_selection"]
    assert dr_yest["decision"] == "RESTRICT"
    assert 15 in dr_yest["yesterday_estimated_hours"]
    assert "lag_24" not in feat_yest["features"]
    assert feat_yest["selected"] == "weekly_calendar_only"

    # 3. Also hide weekly history readings (2020-02-07 15:00) -> valid calendar_only fallback (excludes both lag_24 & lag_168)
    raw_both = raw_yest.copy()
    raw_both.loc[raw_both["timestamp"] == "2020-02-07 15:00:00", "load_kwh"] = np.nan
    res_both = P.run(
        P.Request(
            raw=raw_both,
            mapping=SYNTH_MAP,
            dataset_name="synth_b4_both",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=150.0, max_load_kwh=160.0),
            mode="agent_assisted",
            frozen_scenarios=frozen_clean,
        )
    )
    run_both = store.get_run(res_both["run_id"])
    feat_both = run_both["payload"]["feature_selection"]
    assert run_both["payload"]["data_release"]["decision"] == "RESTRICT"
    assert "lag_24" not in feat_both["features"] and "lag_168" not in feat_both["features"]
    assert feat_both["selected"] == "calendar_only"

    # 4. Critical unrepairable gap (>= 18 missing hours in yesterday) -> Data Quality HOLD
    raw_gap = raw_clean.copy()
    gap_hours = pd.to_datetime([f"2020-02-13 {h:02d}:00:00" for h in range(2, 22)])  # 20 hours missing in yesterday
    raw_gap.loc[pd.to_datetime(raw_gap["timestamp"]).isin(gap_hours), "load_kwh"] = np.nan
    res_gap = P.run(
        P.Request(
            raw=raw_gap,
            mapping=SYNTH_MAP,
            dataset_name="synth_b4_gap_hold",
            forecast_day="2020-02-14",
            config=_base_cfg(peak_cap_kwh=150.0, max_load_kwh=160.0),
            mode="agent_assisted",
            frozen_scenarios=frozen_clean,
        )
    )
    assert res_gap["status"] == "HOLD"
    run_gap = store.get_run(res_gap["run_id"])
    assert run_gap["payload"]["data_release"]["decision"] == "HOLD"
    assert "Data Quality HOLD" in (run_gap["payload"].get("hold_reason") or "")

    # 5. All modified B1-B4 dashboard pages compile cleanly
    for page in (
        "dashboard/product_ui.py",
        "dashboard/product/p01_overview.py",
        "dashboard/product/p02_new_analysis.py",
        "dashboard/product/p05_optimization.py",
        "dashboard/product/p07_recommendations.py",
        "dashboard/product/p08_reports.py",
        "dashboard/product/p09_learning_lab.py",
        "dashboard/product/p12_agent_brain.py",
        "dashboard/product/p14_system_health.py",
        "dashboard/product/p15_contributions.py",
    ):
        py_compile.compile(page, doraise=True)

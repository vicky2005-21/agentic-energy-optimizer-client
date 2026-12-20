"""T-4 Safety property test: 200 random configurations x every proposer (GR-2, Sec 6.6)."""
from __future__ import annotations

import numpy as np
import pytest

from src.agents_core.agents.mediator_agent import compute_pareto_front, select_nash_bargaining_point
from src.agents_core.agents.risk_agent import generate_scenarios, solve_robust
from src.agents_core.agents.rl_agent import project_to_feasible_set, rollout_raw_rl
from src.agents_core.agents.safety_agent import SafetyAgent
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.simulate import make_isolated_connect
from src.product import pipeline as P
from src.product import scheduler as S


def _random_config(rng: np.random.Generator, base_load: np.ndarray) -> S.FacilityConfig:
    """Generate diverse random configs including feasible, tight, extreme, and impossible ones."""
    lo_val = float(base_load.min())
    hi_val = float(base_load.max())
    ramp_obs = float(np.max(np.abs(np.diff(base_load))))

    # Intentionally include ~25% infeasible / borderline configurations to stress-test the guard
    if rng.random() < 0.25:
        min_load = float(rng.uniform(0.5 * hi_val, 1.3 * hi_val))
        max_load = float(rng.uniform(0.4 * hi_val, 1.1 * hi_val))
        peak_cap = float(rng.uniform(0.3 * hi_val, 1.1 * hi_val))
    else:
        min_load = float(rng.uniform(0.0, 0.95 * lo_val))
        max_load = float(rng.uniform(1.05 * hi_val, 1.6 * hi_val))
        peak_cap = float(rng.uniform(1.01 * hi_val, max_load))

    ramp = float(rng.uniform(0.4 * ramp_obs, 1.8 * ramp_obs))
    flex = float(rng.choice([0.0, 5.0, 10.0, 20.0, 30.0, 40.0]))
    tol = float(rng.choice([0.0, 1.0, 2.0, 5.0]))
    mode = str(rng.choice(["cost", "carbon", "balanced", "custom"]))
    cw = float(rng.uniform(0.0, 1.0))

    batch_en = bool(rng.random() < 0.7)
    batch_mov = bool(rng.random() < 0.7)
    batch_dur = int(rng.integers(1, 6))
    batch_pwr = float(rng.uniform(5.0, max(0.35 * hi_val, 10.0)))
    win_start = int(rng.integers(0, 12))
    win_end = int(rng.integers(win_start + 1, 25))
    unav = [int(h) for h in rng.choice(24, size=int(rng.integers(0, 5)), replace=False)]

    return S.FacilityConfig(
        mode=mode,
        cost_weight=cw,
        flexible_pct=flex,
        energy_tolerance_pct=tol,
        min_load_kwh=round(min_load, 2),
        max_load_kwh=round(max_load, 2),
        peak_cap_kwh=round(peak_cap, 2),
        ramp_kwh=round(ramp, 2),
        batch_enabled=batch_en,
        batch_movable=batch_mov,
        batch_power_kw=round(batch_pwr, 2),
        batch_duration_h=batch_dur,
        batch_usual_start=min(18, 24 - batch_dur),
        batch_earliest_start=win_start,
        batch_latest_finish=win_end,
        unavailable_hours=unav,
    )


def test_t4_200_random_configs_no_unsafe_plan_released():
    """T-4: Across 200 random configs x {Nominal LP/MILP, Robust Risk, Nash Negotiation, RL+QP}, zero violations."""
    rng = np.random.default_rng(2026)
    hrs = np.arange(24)
    base_load = 120.0 + 45.0 * np.sin(2.0 * np.pi * (hrs - 6) / 24.0)
    lo80 = base_load * 0.85
    hi80 = base_load * 1.15
    price = 0.06 + 0.05 * np.sin(2.0 * np.pi * (hrs - 14) / 24.0)
    carbon = 350.0 + 120.0 * np.cos(2.0 * np.pi * (hrs - 3) / 24.0)
    scenarios = generate_scenarios(base_load, lo80, hi80, price, carbon, n_scenarios=10, seed=42)

    released_nom = 0
    blocked_unsafe_nom = 0
    released_rob = 0
    released_neg = 0
    released_rl = 0

    def _independent_hard_limit_check(cfg: S.FacilityConfig, s: dict, res: dict) -> None:
        """Independently verify every hard limit directly from raw numeric schedule arrays."""
        x, y, b, N = np.asarray(res["x"], float), np.asarray(res["y"], float), np.asarray(res["b"], float), np.asarray(s["N"], float)
        f, tol = cfg.flexible_pct / 100.0, cfg.energy_tolerance_pct / 100.0
        eps = S.EPS * 1.5
        assert x.min() >= cfg.min_load_kwh - eps
        assert x.max() <= cfg.max_load_kwh + eps
        assert x.max() <= cfg.peak_cap_kwh + eps
        assert np.abs(np.diff(x)).max() <= cfg.ramp_kwh + eps
        assert (np.abs(y - N) <= f * N + eps).all()
        assert y.sum() <= (1.0 + tol) * N.sum() + eps
        assert y.sum() >= (1.0 - tol) * N.sum() - eps
        un = [h for h in cfg.unavailable_hours if 0 <= h < 24]
        if un:
            assert (y[un] <= N[un] + eps).all()
            assert (b[un] <= eps).all()

    for i in range(200):
        cfg = _random_config(rng, base_load)
        s = S.day_signals(cfg, base_load, price, carbon)

        # 1. Nominal LP/MILP proposer gated by deterministic Safety check
        r_nom = S.solve(cfg, s)
        if r_nom["status"] == "OPTIMAL":
            ck = S.safety_check(cfg, s, r_nom)
            applied = ck[ck.status != "N/A"]
            if (applied.status == "PASS").all():
                _independent_hard_limit_check(cfg, s, r_nom)
                released_nom += 1
            else:
                # Safety gate caught and blocked an unsafe solver schedule (e.g., fixed batch during unavailable hour)
                blocked_unsafe_nom += 1

        # 2. Robust scenario proposer (Risk Agent 7.2)
        r_rob = solve_robust(cfg, base_load, price, carbon, scenarios, risk_level=0.5)
        if r_rob["status"] == "OPTIMAL":
            ck = S.safety_check(cfg, s, r_rob)
            applied = ck[ck.status != "N/A"]
            assert (applied.status == "PASS").all(), f"Robust violation on config {i}: {ck}"
            _independent_hard_limit_check(cfg, s, r_rob)
            released_rob += 1

        # 3. Negotiation Pareto + Nash Mediator proposer (7.3)
        if i % 2 == 0:
            front = compute_pareto_front(cfg, base_load, price, carbon)
            if front:
                agreed = select_nash_bargaining_point(front, {"cost": 0.4, "carbon": 0.35, "production": 0.25})
                ck = S.safety_check(cfg, s, agreed["result"])
                applied = ck[ck.status != "N/A"]
                assert (applied.status == "PASS").all(), f"Negotiation violation on config {i}: {ck}"
                _independent_hard_limit_check(cfg, s, agreed["result"])
                released_neg += 1

        # 4. RL + QP Projection proposer (7.5, GR-2)
        r_raw_rl = rollout_raw_rl(cfg, base_load, price, carbon, q_table={})
        r_rl_proj = project_to_feasible_set(cfg, s, r_raw_rl["y"])
        if r_rl_proj["status"] == "OPTIMAL":
            ck = S.safety_check(cfg, s, r_rl_proj)
            applied = ck[ck.status != "N/A"]
            assert (applied.status == "PASS").all(), f"RL+QP violation on config {i}: {ck}"
            _independent_hard_limit_check(cfg, s, r_rl_proj)
            released_rl += 1

    # Ensure we tested plenty of feasible, infeasible, AND safety-caught cases
    assert released_nom >= 40 and released_nom < 200
    assert blocked_unsafe_nom >= 1
    assert released_rob >= 30
    assert released_neg >= 20
    assert released_rl >= 40


def test_learned_risk_monitor_cannot_override_deterministic_safety_block(tmp_path):
    """GR-2 & Sec 6.6: Extreme learned risk-monitor weights can NEVER release a rule-blocked plan."""
    conn = make_isolated_connect(tmp_path / "gr2.db")
    safety = SafetyAgent(connect_fn=conn)
    bus = InMemoryMessageBus(persist=True, connect_fn=conn)

    # Set learned monitor weights to predict ~0% risk no matter what
    pol = safety.refresh_policy()
    safety.policy_store.commit_update(
        safety.name,
        {**pol.params, "risk_weights": [-100.0, 0.0, 0.0, 0.0, 0.0]},
        {"reason": "adversarial_gr2_test"},
        default_params=safety.default_policy_params(),
    )
    safety._cached_policy = None

    # Construct a schedule that deliberately breaches peak_cap_kwh
    cfg = S.FacilityConfig(min_load_kwh=10.0, max_load_kwh=500.0, peak_cap_kwh=100.0, ramp_kwh=500.0, batch_enabled=False)
    load = np.full(24, 80.0)
    price = np.full(24, 0.10)
    carbon = np.full(24, 300.0)
    s = S.day_signals(cfg, load, price, carbon)
    bad_y = np.full(24, 150.0)  # violates peak_cap=100!
    bad_res = {"status": "OPTIMAL", "y": bad_y, "b": np.zeros(24), "x": bad_y}

    import pandas as pd

    ctx = {
        "req": P.Request(raw=pd.DataFrame(), mapping={}, dataset_name="steel", forecast_day="2018-11-01"),
        "run_id": "RUN-GR2-TEST",
        "day": pd.Timestamp("2018-11-01"),
        "cfg": cfg,
        "signals": s,
        "result": bad_res,
        "round": 1,
    }
    res, _ = safety.execute_step(bus=bus, ctx=ctx)
    assert res.status == "BLOCKED"
    assert ctx["safety_vetoed"] is True
    assert res.data["veto"] is True

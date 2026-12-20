"""Risk & Uncertainty Agent — conformal scenario generation & robust scheduling (Sec 7.2, C3).

Directly addresses the real-day limit failure root cause identified in Phase 2 diagnostic (a):
- On low-load weekend/holiday days, nominal optimization moves the batch reactor away from
  its usual evening hours (18:00–20:00) based on an over-predicted point forecast; on the
  real day, `Na_eve = clip(actual - B0, 0)` drops too low to satisfy `min_load_kwh` even at
  `+(flexible_pct)`.
- Using the Forecasting Agent's calibrated conformal intervals (80% & 95%), this agent
  generates S=20 temporally correlated scenarios and solves a scenario-aware robust schedule
  parameterized by a learned per-plant risk-aversion level `rho in [0, 1]`:
  1. Checks lower-tail load scenarios at the batch's usual hours; automatically locks the
     batch (`batch_movable=False`) whenever moving it risks breaching `min_load_kwh` on the
     lower tail.
  2. Applies conformal safety buffers to `min_load_kwh`, `max_load_kwh`/`peak_cap_kwh`, and
     `ramp_kwh` (gracefully clamped to keep the robust problem feasible).
  3. Learns the best per-plant risk-aversion arm from realised saving minus penalties for
     real-day limit corrections and near-misses (`r = realised_saving - pen * (corrections + near_misses)`).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import cvxpy as cp
import numpy as np

from src.agents_core.base import BaseAgent
from src.agents_core.bus import MessageBus
from src.agents_core.types import (
    ActionResult,
    Decision,
    MessageType,
    Observation,
    Option,
    PolicyUpdate,
    RewardRecord,
    new_id,
)
from src.product import scheduler as S

RISK_LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0]


def generate_scenarios(
    load: np.ndarray,
    lo80: np.ndarray,
    hi80: np.ndarray,
    price: np.ndarray,
    carbon: np.ndarray,
    lo95: np.ndarray | None = None,
    hi95: np.ndarray | None = None,
    n_scenarios: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate `n_scenarios` temporally correlated load/price/carbon trajectories inside conformal bounds."""
    L = np.asarray(load, dtype=float)
    l80 = np.asarray(lo80, dtype=float)
    h80 = np.asarray(hi80, dtype=float)
    l95 = np.asarray(lo95, dtype=float) if lo95 is not None else np.clip(L - 1.5 * (L - l80), 0.0, None)
    h95 = np.asarray(hi95, dtype=float) if hi95 is not None else L + 1.5 * (h80 - L)
    p = np.asarray(price, dtype=float)
    c = np.asarray(carbon, dtype=float)

    rng = np.random.default_rng(int(seed))
    n_s = max(int(n_scenarios), 5)
    load_sc = np.zeros((n_s, 24), dtype=float)
    price_sc = np.zeros((n_s, 24), dtype=float)
    carbon_sc = np.zeros((n_s, 24), dtype=float)

    # First 5 scenarios explicitly anchor the conformal envelope (nominal, 80% lo/hi, 95% lo/hi)
    anchors = [L, l80, h80, l95, h95]
    for i, anc in enumerate(anchors):
        load_sc[i] = np.clip(anc, 0.0, None)
        price_sc[i] = p
        carbon_sc[i] = c

    # Remaining scenarios: AR(1) temporally smooth draws mapped onto asymmetric conformal half-widths
    half_lo = np.maximum(L - l80, 1e-6) / 1.2816
    half_hi = np.maximum(h80 - L, 1e-6) / 1.2816
    for i in range(5, n_s):
        z = np.zeros(24, dtype=float)
        z[0] = rng.standard_normal()
        for h in range(1, 24):
            z[h] = 0.72 * z[h - 1] + math.sqrt(1.0 - 0.72**2) * rng.standard_normal()
        z = np.clip(z, -2.1, 2.1)
        delta = np.where(z >= 0, z * half_hi, z * half_lo)
        load_sc[i] = np.clip(L + delta, l95, h95)
        price_sc[i] = p * (1.0 + 0.05 * rng.standard_normal(24))
        carbon_sc[i] = np.clip(c * (1.0 + 0.05 * rng.standard_normal(24)), 5.0, None)

    return {
        "load": load_sc,
        "price": price_sc,
        "carbon": carbon_sc,
        "n_scenarios": n_s,
        "p10_load": np.quantile(load_sc, 0.10, axis=0),
        "p50_load": np.quantile(load_sc, 0.50, axis=0),
        "p90_load": np.quantile(load_sc, 0.90, axis=0),
        "p05_load": np.quantile(load_sc, 0.05, axis=0),
        "p95_load": np.quantile(load_sc, 0.95, axis=0),
    }


def _batch_move_risky(cfg: S.FacilityConfig, low_load: np.ndarray) -> bool:
    """Detect whether moving the batch away from `batch_usual_start` risks violating `min_load_kwh`."""
    if not (cfg.batch_enabled and cfg.batch_movable):
        return False
    u = int(cfg.batch_usual_start)
    d = int(cfg.batch_duration_h)
    f = float(cfg.flexible_pct) / 100.0
    eve_low = low_load[u : min(u + d, 24)]
    if len(eve_low) == 0:
        return False
    na_low = np.clip(eve_low - float(cfg.batch_power_kw), 0.0, None)
    max_achievable_without_batch = (1.0 + f) * na_low
    return bool(np.any(max_achievable_without_batch < float(cfg.min_load_kwh) + 1e-3))


def solve_robust(
    cfg: S.FacilityConfig,
    load: np.ndarray,
    price: np.ndarray,
    carbon: np.ndarray,
    scenarios: dict[str, Any],
    risk_level: float = 0.5,
    compute_pass_rate: bool = True,
) -> dict[str, Any]:
    """Solve an uncertainty-aware robust schedule parameterized by `risk_level in [0, 1]`.

    At `risk_level == 0.0`, reduces cleanly to the nominal optimizer.
    For `risk_level > 0`, protects against conformal lower-tail batch-move starvation
    (Fix a root cause) and tightens peak/min/ramp margins proportionally to conformal width.
    Always passes through deterministic `S.safety_check(cfg, ...)` against original limits (GR-2).
    """
    rho = float(np.clip(risk_level, 0.0, 1.0))
    s_nom = S.day_signals(cfg, load, price, carbon)

    if rho <= 1e-9:
        r = S.solve(cfg, s_nom)
        r["risk_level"] = 0.0
        r["batch_locked_for_risk"] = False
        r["scenario_pass_rate_pct"] = (
            _scenario_pass_rate(cfg, s_nom, r, scenarios) if (compute_pass_rate and r["status"] == "OPTIMAL") else 0.0
        )
        return r

    load_sc = np.asarray(scenarios["load"], dtype=float)
    q_low = max(0.05, 0.50 - 0.45 * rho)
    q_high = min(0.95, 0.50 + 0.45 * rho)
    low_tail = np.quantile(load_sc, q_low, axis=0)
    high_tail = np.quantile(load_sc, q_high, axis=0)

    # 1. Lower-tail batch protection (directly targets Phase 2 diagnostic Fix a)
    lock_batch = _batch_move_risky(cfg, low_tail)

    # 2. Compute conformal safety buffers on min_load, peak_cap, and ramp
    L = s_nom["L"]
    upper_err = np.maximum(high_tail - L, 0.0)
    lower_err = np.maximum(L - low_tail, 0.0)
    peak_margin = float(rho * 0.35 * np.max(upper_err))
    min_margin = float(rho * 0.25 * np.quantile(lower_err, 0.75))

    # Clamp effective margins so we never create an impossible min > max inversion on nominal load
    eff_peak = max(min(cfg.peak_cap_kwh, cfg.max_load_kwh) - peak_margin, float(L.max()) * 1.005, cfg.min_load_kwh + 1.0)
    eff_peak = min(eff_peak, cfg.peak_cap_kwh)
    eff_min = min(cfg.min_load_kwh + min_margin, float(L.min()) * 0.995, eff_peak - 1.0)
    eff_min = max(eff_min, cfg.min_load_kwh)
    eff_ramp = max(cfg.ramp_kwh * (1.0 - 0.15 * rho), float(np.max(np.abs(np.diff(L)))) * 1.01)
    eff_ramp = min(eff_ramp, cfg.ramp_kwh)

    # 3. Also shrink effective hourly flexibility slightly on high-uncertainty hours
    robust_cfg = S.FacilityConfig.from_dict(
        {
            **cfg.to_dict(),
            "min_load_kwh": eff_min,
            "peak_cap_kwh": eff_peak,
            "ramp_kwh": eff_ramp,
            "batch_movable": False if lock_batch else cfg.batch_movable,
        }
    )

    s_rob = S.day_signals(robust_cfg, load, price, carbon)
    res = S.solve(robust_cfg, s_rob)
    if res["status"] != "OPTIMAL":
        # Graceful fallback: keep only batch-lock protection with original limits (still verified by Safety!)
        fallback_cfg = S.FacilityConfig.from_dict(
            {**cfg.to_dict(), "batch_movable": False if lock_batch else cfg.batch_movable}
        )
        res = S.solve(fallback_cfg, S.day_signals(fallback_cfg, load, price, carbon))

    # Final deterministic check against the ORIGINAL plant config `cfg` (GR-2)
    if res["status"] == "OPTIMAL":
        ck = S.safety_check(cfg, s_nom, res)
        applied = ck[ck.status != "N/A"]
        if not (applied.status == "PASS").all():
            res = {"status": "BLOCKED", "reasons": ["Robust candidate failed original safety limits."], "solve_ms": res["solve_ms"], "solver": res["solver"]}

    res["risk_level"] = rho
    res["batch_locked_for_risk"] = bool(lock_batch)
    res["effective_limits"] = {"min_load_kwh": round(eff_min, 2), "peak_cap_kwh": round(eff_peak, 2), "ramp_kwh": round(eff_ramp, 2)}
    res["scenario_pass_rate_pct"] = (
        _scenario_pass_rate(cfg, s_nom, res, scenarios) if (compute_pass_rate and res["status"] == "OPTIMAL") else 0.0
    )
    return res


def _scenario_pass_rate(
    cfg: S.FacilityConfig,
    s_nom: dict[str, Any],
    res: dict[str, Any],
    scenarios: dict[str, Any],
) -> float:
    """Measure % of scenarios where applying the plan's shifts keeps all original limits feasible."""
    load_sc = np.asarray(scenarios["load"], dtype=float)
    price = s_nom["p"]
    carbon = s_nom["c"]
    ok_count = 0
    for i in range(len(load_sc)):
        m = S.apply_to_actual(cfg, s_nom, res, load_sc[i], price, carbon)
        if m is not None and m["limits_ok"]:
            ok_count += 1
    return round(ok_count / max(len(load_sc), 1) * 100.0, 2)


def stress_test_candidate(
    cfg: S.FacilityConfig,
    s_nom: dict[str, Any],
    res: dict[str, Any],
    scenarios: dict[str, Any],
    min_scenario_pass_rate: float = 0.80,
    candidate_id: str = "P1",
    fingerprint: str = "",
) -> dict[str, Any]:
    """Stress-test an EXACT candidate schedule across frozen conformal scenarios (Task 1 #2–#3).

    Applies the candidate's planned hourly shifts (`delta_y = y - N_nom`) and batch profile (`b`)
    directly to each scenario load trajectory `L_s`, records every failing `(scenario, hour, limit)`
    with worst excess kWh, separates baseline-inherent failures (which shifting cannot fix), and
    derives a concrete tightening-only suggested restriction from scenario headroom.
    """
    load_sc = np.asarray(scenarios["load"], dtype=float)
    n_sc = int(len(load_sc))
    if res.get("status") != "OPTIMAL" or n_sc == 0:
        return {
            "candidate_id": candidate_id,
            "fingerprint": fingerprint,
            "passed": False,
            "pass_rate": 0.0,
            "min_scenario_pass_rate": float(min_scenario_pass_rate),
            "n_scenarios": n_sc,
            "passed_scenarios": 0,
            "failing_hours": [],
            "baseline_failures": [],
            "baseline_only_infeasible": False,
            "suggested_restriction": None,
            "superseded": False,
            "summary": "Candidate is infeasible; stress-test skipped.",
        }

    N_nom = np.asarray(s_nom["N"], dtype=float)
    B0 = np.asarray(s_nom["B0"], dtype=float)
    y_cand = np.asarray(res["y"], dtype=float)
    b_cand = np.asarray(res["b"], dtype=float)
    delta_y = y_cand - N_nom
    eps = S.EPS

    cap_peak = float(cfg.peak_cap_kwh)
    cap_max = float(cfg.max_load_kwh)
    cap_min = float(cfg.min_load_kwh)
    cap_ramp = float(cfg.ramp_kwh)

    # Track per-(hour, limit_type) failures across scenarios.
    # A scenario counts as FAILED by the candidate ONLY for violations NOT already present
    # in the unshifted baseline for the same (scenario, hour, limit_type).
    fail_map: dict[tuple[int, str], dict[str, Any]] = {}
    base_fail_map: dict[tuple[int, str], dict[str, Any]] = {}
    passed_scenarios = 0
    baseline_passed_scenarios = 0

    for s_idx in range(n_sc):
        L_s = load_sc[s_idx]
        N_s = np.clip(L_s - B0, 0.0, None)
        x_s = N_s + delta_y + b_cand
        base_viols_s: set[tuple[int, str]] = set()
        sc_failed = False

        # 1. Check unshifted baseline L_s separately
        for h in range(S.HOURS):
            if L_s[h] > cap_peak + eps:
                base_viols_s.add((h, "peak_cap"))
                bf = base_fail_map.setdefault(
                    (h, "peak_cap"),
                    {"hour": h, "limit_type": "peak_cap", "limit_kwh": round(cap_peak, 2), "worst_actual_kwh": 0.0, "worst_excess_kwh": 0.0, "scenario_ids": []},
                )
                ex = float(L_s[h] - cap_peak)
                bf["worst_actual_kwh"] = max(bf["worst_actual_kwh"], round(float(L_s[h]), 2))
                bf["worst_excess_kwh"] = max(bf["worst_excess_kwh"], round(ex, 2))
                bf["scenario_ids"].append(s_idx)
            if L_s[h] > cap_max + eps:
                base_viols_s.add((h, "max_load"))
                bf = base_fail_map.setdefault(
                    (h, "max_load"),
                    {"hour": h, "limit_type": "max_load", "limit_kwh": round(cap_max, 2), "worst_actual_kwh": 0.0, "worst_excess_kwh": 0.0, "scenario_ids": []},
                )
                ex = float(L_s[h] - cap_max)
                bf["worst_actual_kwh"] = max(bf["worst_actual_kwh"], round(float(L_s[h]), 2))
                bf["worst_excess_kwh"] = max(bf["worst_excess_kwh"], round(ex, 2))
                bf["scenario_ids"].append(s_idx)
            if L_s[h] < cap_min - eps:
                base_viols_s.add((h, "min_load"))
                bf = base_fail_map.setdefault(
                    (h, "min_load"),
                    {"hour": h, "limit_type": "min_load", "limit_kwh": round(cap_min, 2), "worst_actual_kwh": 1e12, "worst_excess_kwh": 0.0, "scenario_ids": []},
                )
                ex = float(cap_min - L_s[h])
                bf["worst_actual_kwh"] = min(bf["worst_actual_kwh"], round(float(L_s[h]), 2))
                bf["worst_excess_kwh"] = max(bf["worst_excess_kwh"], round(ex, 2))
                bf["scenario_ids"].append(s_idx)
            if h > 0 and abs(L_s[h] - L_s[h - 1]) > cap_ramp + eps:
                base_viols_s.add((h, "ramp_limit"))
                bf = base_fail_map.setdefault(
                    (h, "ramp_limit"),
                    {"hour": h, "limit_type": "ramp_limit", "limit_kwh": round(cap_ramp, 2), "worst_actual_kwh": 0.0, "worst_excess_kwh": 0.0, "scenario_ids": []},
                )
                ramp_v = float(abs(L_s[h] - L_s[h - 1]))
                bf["worst_actual_kwh"] = max(bf["worst_actual_kwh"], round(ramp_v, 2))
                bf["worst_excess_kwh"] = max(bf["worst_excess_kwh"], round(ramp_v - cap_ramp, 2))
                bf["scenario_ids"].append(s_idx)

        if not base_viols_s:
            baseline_passed_scenarios += 1

        # 2. Check candidate-shifted scenario trajectory x_s (ONLY count violations NOT present in baseline!)
        for h in range(S.HOURS):
            if x_s[h] > cap_peak + eps and (h, "peak_cap") not in base_viols_s:
                sc_failed = True
                f = fail_map.setdefault(
                    (h, "peak_cap"),
                    {"hour": h, "limit_type": "peak_cap", "limit_kwh": round(cap_peak, 2), "worst_actual_kwh": 0.0, "worst_excess_kwh": 0.0, "scenario_ids": []},
                )
                ex = float(x_s[h] - cap_peak)
                f["worst_actual_kwh"] = max(f["worst_actual_kwh"], round(float(x_s[h]), 2))
                f["worst_excess_kwh"] = max(f["worst_excess_kwh"], round(ex, 2))
                f["scenario_ids"].append(s_idx)
            if x_s[h] > cap_max + eps and (h, "max_load") not in base_viols_s:
                sc_failed = True
                f = fail_map.setdefault(
                    (h, "max_load"),
                    {"hour": h, "limit_type": "max_load", "limit_kwh": round(cap_max, 2), "worst_actual_kwh": 0.0, "worst_excess_kwh": 0.0, "scenario_ids": []},
                )
                ex = float(x_s[h] - cap_max)
                f["worst_actual_kwh"] = max(f["worst_actual_kwh"], round(float(x_s[h]), 2))
                f["worst_excess_kwh"] = max(f["worst_excess_kwh"], round(ex, 2))
                f["scenario_ids"].append(s_idx)
            if x_s[h] < cap_min - eps and (h, "min_load") not in base_viols_s:
                sc_failed = True
                f = fail_map.setdefault(
                    (h, "min_load"),
                    {"hour": h, "limit_type": "min_load", "limit_kwh": round(cap_min, 2), "worst_actual_kwh": 1e12, "worst_excess_kwh": 0.0, "scenario_ids": []},
                )
                ex = float(cap_min - x_s[h])
                f["worst_actual_kwh"] = min(f["worst_actual_kwh"], round(float(x_s[h]), 2))
                f["worst_excess_kwh"] = max(f["worst_excess_kwh"], round(ex, 2))
                f["scenario_ids"].append(s_idx)
            if h > 0 and abs(x_s[h] - x_s[h - 1]) > cap_ramp + eps and (h, "ramp_limit") not in base_viols_s:
                sc_failed = True
                f = fail_map.setdefault(
                    (h, "ramp_limit"),
                    {"hour": h, "limit_type": "ramp_limit", "limit_kwh": round(cap_ramp, 2), "worst_actual_kwh": 0.0, "worst_excess_kwh": 0.0, "scenario_ids": []},
                )
                ramp_v = float(abs(x_s[h] - x_s[h - 1]))
                f["worst_actual_kwh"] = max(f["worst_actual_kwh"], round(ramp_v, 2))
                f["worst_excess_kwh"] = max(f["worst_excess_kwh"], round(ramp_v - cap_ramp, 2))
                f["scenario_ids"].append(s_idx)

        if not sc_failed:
            passed_scenarios += 1

    pass_rate = round(passed_scenarios / max(n_sc, 1), 4)
    baseline_pass_rate = round(baseline_passed_scenarios / max(n_sc, 1), 4)
    baseline_fails_criterion = bool(baseline_pass_rate < float(min_scenario_pass_rate) - 1e-9)
    passed = bool((not baseline_fails_criterion) and (pass_rate >= float(min_scenario_pass_rate) - 1e-9))

    failing_hours: list[dict[str, Any]] = []
    for (h, ltype), info in fail_map.items():
        bf = base_fail_map.get((h, ltype))
        info["baseline_also_fails"] = bf is not None
        info["baseline_worst_excess_kwh"] = bf["worst_excess_kwh"] if bf is not None else 0.0
        info["n_failing_scenarios"] = len(info["scenario_ids"])
        failing_hours.append(info)
    failing_hours.sort(key=lambda d: (-d["n_failing_scenarios"], -d["worst_excess_kwh"], d["hour"]))

    baseline_failures = sorted(
        [
            {**v, "n_failing_scenarios": len(v["scenario_ids"])}
            for v in base_fail_map.values()
        ],
        key=lambda d: (-d["n_failing_scenarios"], -d["worst_excess_kwh"], d["hour"]),
    )

    # Derive tightening-only suggested restriction from scenario headroom (Task 1 #3)
    suggested_extra: dict[int, float] = {}
    suggested_cut: dict[int, float] = {}
    suggest_lock_batch = False
    shift_caused_any = False

    if not passed:
        for item in failing_hours:
            h = int(item["hour"])
            ltype = item["limit_type"]
            excess = float(item["worst_excess_kwh"])
            if ltype in ("peak_cap", "max_load"):
                if b_cand[h] > eps and B0[h] <= eps:
                    suggest_lock_batch = True
                    shift_caused_any = True
                if delta_y[h] > eps:
                    cap_h = round(max(0.0, float(delta_y[h]) - excess), 2)
                    suggested_extra[h] = min(suggested_extra[h], cap_h) if h in suggested_extra else cap_h
                    shift_caused_any = True
            elif ltype == "min_load":
                if B0[h] > eps and b_cand[h] <= eps:
                    suggest_lock_batch = True
                    shift_caused_any = True
                if delta_y[h] < -eps:
                    cut_cap = round(max(0.0, float(-delta_y[h]) - excess), 2)
                    suggested_cut[h] = min(suggested_cut[h], cut_cap) if h in suggested_cut else cut_cap
                    shift_caused_any = True
            elif ltype == "ramp_limit" and h > 0:
                if abs(delta_y[h]) >= abs(delta_y[h - 1]):
                    target_h = h
                else:
                    target_h = h - 1
                if delta_y[target_h] > eps:
                    cap_h = round(max(0.0, float(delta_y[target_h]) - excess), 2)
                    suggested_extra[target_h] = min(suggested_extra[target_h], cap_h) if target_h in suggested_extra else cap_h
                    shift_caused_any = True
                elif delta_y[target_h] < -eps:
                    cut_cap = round(max(0.0, float(-delta_y[target_h]) - excess), 2)
                    suggested_cut[target_h] = min(suggested_cut[target_h], cut_cap) if target_h in suggested_cut else cut_cap
                    shift_caused_any = True
                elif (b_cand[h] != B0[h]) or (b_cand[h - 1] != B0[h - 1]):
                    suggest_lock_batch = True
                    shift_caused_any = True

    suggested_restriction: dict[str, Any] | None = None
    if not passed and not baseline_fails_criterion:
        restr_d: dict[str, Any] = {}
        if suggested_extra:
            restr_d["max_extra_load_kwh"] = dict(sorted(suggested_extra.items()))
        if suggested_cut:
            restr_d["max_load_cut_kwh"] = dict(sorted(suggested_cut.items()))
        if suggest_lock_batch:
            restr_d["lock_batch"] = True
        suggested_restriction = restr_d if restr_d else None

    baseline_only = baseline_fails_criterion or ((not passed) and (not shift_caused_any) and (len(baseline_failures) > 0))

    if passed:
        summary = (
            f"Candidate {candidate_id} passed stress-test: {passed_scenarios}/{n_sc} scenarios "
            f"({pass_rate:.0%} >= {min_scenario_pass_rate:.0%})."
        )
    elif baseline_only:
        summary = (
            f"Baseline itself fails stress test — shifting cannot fix this "
            f"(unshifted baseline passes {baseline_passed_scenarios}/{n_sc} = {baseline_pass_rate:.0%} < {min_scenario_pass_rate:.0%})."
        )
    else:
        top = failing_hours[0] if failing_hours else None
        top_txt = (
            f"Worst shift-induced failure at {top['hour']:02d}:00 ({top['limit_type']}: {top['worst_actual_kwh']:.1f} vs "
            f"limit {top['limit_kwh']:.1f} kWh, excess {top['worst_excess_kwh']:.1f} kWh in {top['n_failing_scenarios']}/{n_sc} scenarios)."
            if top
            else ""
        )
        base_txt = (
            f" ({len(baseline_failures)} hour-limit pair(s) also appear on the unshifted baseline, excluded from shift failures.)"
            if baseline_failures
            else ""
        )
        summary = (
            f"Candidate {candidate_id} failed stress-test: {passed_scenarios}/{n_sc} scenarios "
            f"({pass_rate:.0%} < {min_scenario_pass_rate:.0%}). {top_txt}{base_txt}"
        ).strip()

    return {
        "candidate_id": candidate_id,
        "fingerprint": fingerprint,
        "passed": passed,
        "pass_rate": pass_rate,
        "baseline_pass_rate": baseline_pass_rate,
        "baseline_passed_scenarios": baseline_passed_scenarios,
        "min_scenario_pass_rate": float(min_scenario_pass_rate),
        "n_scenarios": n_sc,
        "passed_scenarios": passed_scenarios,
        "failing_hours": failing_hours,
        "baseline_failures": baseline_failures,
        "baseline_only_infeasible": baseline_only,
        "suggested_restriction": suggested_restriction,
        "superseded": False,
        "summary": summary,
    }


def price_of_robustness_curve(
    cfg: S.FacilityConfig,
    load: np.ndarray,
    price: np.ndarray,
    carbon: np.ndarray,
    scenarios: dict[str, Any],
    levels: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Sweep risk levels `rho` to quantify the trade-off between promised saving and scenario compliance (UI-4, C3)."""
    s_nom = S.day_signals(cfg, load, price, carbon)
    rows = []
    for rho in (levels or RISK_LEVELS):
        r = solve_robust(cfg, load, price, carbon, scenarios, risk_level=rho)
        if r["status"] == "OPTIMAL":
            acc = S.account(r["x"], s_nom["X0"], s_nom["p"], s_nom["c"])
            rows.append(
                {
                    "risk_level": float(rho),
                    "status": "OPTIMAL",
                    "promised_cost_saving_usd": round(float(acc["cost_savings_usd"]), 3),
                    "promised_cost_saving_pct": round(float(acc["cost_savings_pct"]), 3),
                    "promised_co2_avoided_kg": round(float(acc["co2_avoided_kg"]), 2),
                    "scenario_pass_rate_pct": float(r["scenario_pass_rate_pct"]),
                    "batch_locked_for_risk": bool(r["batch_locked_for_risk"]),
                }
            )
        else:
            rows.append(
                {
                    "risk_level": float(rho),
                    "status": "BLOCKED",
                    "promised_cost_saving_usd": 0.0,
                    "promised_cost_saving_pct": 0.0,
                    "promised_co2_avoided_kg": 0.0,
                    "scenario_pass_rate_pct": 0.0,
                    "batch_locked_for_risk": bool(r.get("batch_locked_for_risk", False)),
                }
            )
    return rows


class RiskUncertaintyAgent(BaseAgent):
    """Generates conformal scenarios, learns per-plant risk aversion, and computes robust schedules."""

    name = "Risk & Uncertainty Agent"
    legacy_name = "Risk & Uncertainty Agent"
    version = "1.0.0"
    depends_on = ["Forecasting Agent"]
    role = "Generate conformal load/price/carbon scenarios and solve uncertainty-aware robust plans"
    inputs = ["24h forecast & conformal 80%/95% intervals", "market signals", "facility config"]
    outputs = ["20-scenario fan", "robust schedule", "price-of-robustness curve", "high-uncertainty request"]
    learns = True
    uses_memory = True
    reward_spec = "r = realised saving - penalty * (corrections + near_misses + 5 * limit_failure)"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "n_scenarios": 20,
            "risk_levels": list(RISK_LEVELS),
            "arm_counts": {str(r): 0 for r in RISK_LEVELS},
            "arm_rewards": {str(r): 0.0 for r in RISK_LEVELS},
            "ucb_c": 2.0,
            "correction_penalty": 4.0,
            "uncertainty_trigger_ratio": 0.30,
            "seen_episode_ids": [],
            "total_updates": 0,
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        day = ctx["day"]
        run_id = ctx["run_id"]
        req = ctx.get("req")
        plant = req.dataset_name if req is not None else "facility"
        fc_df = ctx["fc"]["forecast"]
        mean_fc = max(float(fc_df["forecast_kwh"].mean()), 1e-6)
        rel_width = float((fc_df["upper_kwh"] - fc_df["lower_kwh"]).mean() / mean_fc)
        recalled = self.memory.recall(
            similar_to={"plant_key": plant, "is_weekend": int(day.dayofweek >= 5)},
            k=5,
            before_date=str(day.date()),
            exclude_run_id=run_id,
        )
        if ctx.get("revision_mode"):
            cid = str(ctx.get("active_candidate_id", "P1"))
            min_rate = float(ctx.get("min_scenario_pass_rate", 0.80))
            return Observation(
                run_id=run_id,
                agent=self.name,
                round=int(ctx.get("round", 1)),
                context={
                    "revision_mode": True,
                    "candidate_id": cid,
                    "min_scenario_pass_rate": min_rate,
                    "rel_interval_width": rel_width,
                    "safety_vetoed": bool(ctx.get("safety_vetoed", False)),
                },
                messages=bus.inbox(run_id, self.name),
                recalled_episodes=recalled,
                facts=self.memory.facts(plant_key=plant),
                summary={
                    "plant_key": plant,
                    "forecast_date": str(day.date()),
                    "candidate_id": cid,
                    "min_scenario_pass_rate": min_rate,
                    "rel_interval_width": round(rel_width, 4),
                    "mode": "stress_test_candidate",
                },
            )
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"rel_interval_width": rel_width, "is_weekend": int(day.dayofweek >= 5)},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=recalled,
            facts=self.memory.facts(plant_key=plant),
            summary={
                "plant_key": plant,
                "forecast_date": str(day.date()),
                "is_weekend": int(day.dayofweek >= 5),
                "rel_interval_width": round(rel_width, 4),
                "recalled_count": len(recalled),
            },
        )

    def decide(self, obs: Observation) -> Decision:
        if obs.context.get("revision_mode"):
            cid = str(obs.context.get("candidate_id", "P1"))
            min_rate = float(obs.context.get("min_scenario_pass_rate", 0.80))
            opt_test = Option(
                name="stress_test_candidate",
                params={"candidate_id": cid, "min_scenario_pass_rate": min_rate},
                score=1.0,
                rationale=(
                    f"Stress-test exact candidate {cid} against frozen conformal scenarios "
                    f"(criterion: >= {min_rate:.0%} scenarios pass all hard limits)."
                ),
            )
            opt_skip = Option(
                name="skip_nominal_blocked",
                params={"candidate_id": cid},
                score=1.0 if obs.context.get("safety_vetoed") else 0.0,
                rationale=f"Skip stress-test because {cid} already failed nominal Safety or solver.",
            )
            chosen = opt_skip if obs.context.get("safety_vetoed") else opt_test
            return Decision(
                chosen=chosen,
                options=[opt_test, opt_skip],
                confidence=1.0,
                reason=chosen.rationale,
                exploratory=False,
                safety_bounds={"min_scenario_pass_rate": min_rate},
            )
        pol = self.policy.params
        levels = [float(r) for r in (pol.get("risk_levels") or RISK_LEVELS)]
        counts = pol.get("arm_counts") or {}
        sums = pol.get("arm_rewards") or {}
        total_pulls = sum(int(counts.get(str(r), 0)) for r in levels)
        ucb_c = float(pol.get("ucb_c", 2.0))
        rel_w = float(obs.context.get("rel_interval_width", 0.20))
        high_unc = rel_w >= float(pol.get("uncertainty_trigger_ratio", 0.30))

        options: list[Option] = []
        best_idx = 0
        best_score = -1e18
        greedy_idx = 0
        greedy_score = -1e18
        for idx, rho in enumerate(levels):
            n = int(counts.get(str(rho), 0))
            mean_r = float(sums.get(str(rho), 0.0)) / n if n > 0 else (0.5 if rho == 0.5 else 0.0)
            bonus = ucb_c * math.sqrt(math.log(total_pulls + 2.0) / (n + 1.0))
            # Mild prior nudge toward non-zero protection when forecast interval is wide
            unc_nudge = 0.25 * rho if high_unc else 0.0
            score = mean_r + bonus + unc_nudge
            if score > best_score:
                best_score = score
                best_idx = idx
            if (mean_r + unc_nudge) > greedy_score:
                greedy_score = mean_r + unc_nudge
                greedy_idx = idx
            options.append(
                Option(
                    name=f"risk_{rho:.2f}",
                    params={"risk_level": rho, "pulls": n, "mean_reward": round(mean_r, 4), "high_uncertainty": high_unc},
                    score=round(score, 4),
                    rationale=f"Risk aversion rho={rho:.2f} (mean reward {mean_r:.2f}, pulls={n})",
                )
            )

        exploratory = bool(total_pulls < len(levels) or best_idx != greedy_idx)
        chosen = options[best_idx]
        return Decision(
            chosen=chosen,
            options=options,
            confidence=0.85 if total_pulls >= len(levels) else 0.60,
            reason=(
                f"Selected risk aversion rho={chosen.params['risk_level']:.2f} "
                f"(interval width {rel_w:.0%}{' — high uncertainty' if high_unc else ''})."
            ),
            exploratory=exploratory,
            safety_bounds={"risk_level_range": [0.0, 1.0]},
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        if ctx.get("revision_mode"):
            return self._act_revision_stress_test(decision, ctx)
        fc_df = ctx["fc"]["forecast"]
        load = fc_df["forecast_kwh"].values.astype(float)
        lo80 = fc_df["lower_kwh"].values.astype(float)
        hi80 = fc_df["upper_kwh"].values.astype(float)
        lo95 = fc_df["lower_95_kwh"].values.astype(float) if "lower_95_kwh" in fc_df else None
        hi95 = fc_df["upper_95_kwh"].values.astype(float) if "upper_95_kwh" in fc_df else None

        day_rows = ctx["ext"][ctx["ext"]["timestamp"].dt.normalize() == ctx["day"]]
        price = ctx.get("price") if ctx.get("price") is not None else day_rows["electricity_price_usd_kwh"].values.astype(float)
        carbon = ctx.get("carbon") if ctx.get("carbon") is not None else day_rows["carbon_intensity_gco2_kwh"].values.astype(float)
        limits = ctx.get("limits") or day_rows.iloc[0][["min_load_kwh", "max_load_kwh", "peak_cap_kwh", "ramp_limit_kwh"]].to_dict()
        req = ctx.get("req")
        cfg = ctx.get("cfg") or (S.FacilityConfig.from_dict(req.config) if (req and req.config) else S.default_config(load, limits))

        n_s = int(self.policy.params.get("n_scenarios", 20))
        seed = int(ctx.get("seed", 42))
        scenarios = generate_scenarios(load, lo80, hi80, price, carbon, lo95=lo95, hi95=hi95, n_scenarios=n_s, seed=seed)
        rho = float(decision.chosen.params["risk_level"])
        robust_res = solve_robust(cfg, load, price, carbon, scenarios, risk_level=rho)
        por_curve = (
            price_of_robustness_curve(cfg, load, price, carbon, scenarios)
            if ctx.get("compute_por_curve", True)
            else []
        )

        ctx["risk_analysis"] = {
            "risk_level": rho,
            "scenarios": scenarios,
            "robust_result": robust_res,
            "price_of_robustness": por_curve,
            "high_uncertainty": bool(decision.chosen.params.get("high_uncertainty", False)),
        }

        round_num = int(ctx.get("round", 1))
        messages = [
            self.make_message(
                run_id=ctx["run_id"],
                receivers=["Optimization Agent", "Mediator Agent", "Safety Agent"],
                msg_type=MessageType.INFORM,
                payload={
                    "risk_level": rho,
                    "n_scenarios": n_s,
                    "scenario_pass_rate_pct": robust_res.get("scenario_pass_rate_pct", 0.0),
                    "batch_locked_for_risk": robust_res.get("batch_locked_for_risk", False),
                },
                round_num=round_num,
            )
        ]
        if decision.chosen.params.get("high_uncertainty"):
            messages.append(
                self.make_message(
                    run_id=ctx["run_id"],
                    receivers=["AdaptiveOrchestrator", "Optimization Agent"],
                    msg_type=MessageType.REQUEST,
                    payload={"action": "use_robust_plan", "risk_level": rho},
                    round_num=round_num,
                )
            )
        summary = (
            f"Generated {n_s} conformal scenarios (rho={rho:.2f}): "
            f"scenario limit compliance {robust_res.get('scenario_pass_rate_pct', 0.0):.0f}%"
            + ("; batch locked for lower-tail min-load safety." if robust_res.get("batch_locked_for_risk") else ".")
        )
        return ActionResult(
            status="SUCCESS",
            outputs=summary,
            data={
                "risk_level": rho,
                "scenario_pass_rate_pct": float(robust_res.get("scenario_pass_rate_pct", 0.0)),
                "batch_locked_for_risk": bool(robust_res.get("batch_locked_for_risk", False)),
            },
            messages=messages,
        )

    def _act_revision_stress_test(self, decision: Decision, ctx: dict[str, Any]) -> ActionResult:
        """Stress-test the active candidate in `agent_assisted` mode and emit ACCEPT or CRITIQUE."""
        round_num = int(ctx.get("round", 1))
        cid = str(ctx.get("active_candidate_id", f"P{round_num}"))
        candidates: list[dict[str, Any]] = ctx.setdefault("candidates", [])
        cand = next((c for c in candidates if c["candidate_id"] == cid), None)
        fp = cand["fingerprint"] if cand else ""
        parent_ev = ctx.get("last_proposal_event_id")
        ev_id = new_id("EV")
        pol_ver = self.policy.version
        min_rate = float(ctx.get("min_scenario_pass_rate", 0.80))

        if decision.chosen.name == "skip_nominal_blocked" or ctx.get("result", {}).get("status") != "OPTIMAL":
            sc_load = (ctx.get("revision_scenarios") or {}).get("load")
            n_sc = int(len(sc_load)) if sc_load is not None else 0
            verdict = {
                "candidate_id": cid,
                "fingerprint": fp,
                "passed": False,
                "pass_rate": 0.0,
                "min_scenario_pass_rate": min_rate,
                "n_scenarios": n_sc,
                "passed_scenarios": 0,
                "failing_hours": [],
                "baseline_failures": [],
                "baseline_only_infeasible": False,
                "suggested_restriction": None,
                "superseded": False,
                "summary": f"Skipped stress-test: {cid} did not pass nominal feasibility/safety.",
            }
            if cand is not None:
                cand["risk_verdict"] = verdict
            msg = self.make_message(
                run_id=ctx["run_id"],
                receivers=["AdaptiveOrchestrator", "Optimization Agent"],
                msg_type=MessageType.WARN,
                payload={
                    "event_id": ev_id,
                    "parent_event_id": parent_ev,
                    "candidate_id": cid,
                    "fingerprint": fp,
                    "policy_version": pol_ver,
                    "evidence_summary": verdict["summary"],
                    "passed": False,
                },
                round_num=round_num,
            )
            return ActionResult(
                status="BLOCKED",
                outputs=verdict["summary"],
                data={"candidate_id": cid, "fingerprint": fp, "passed": False, "pass_rate": 0.0},
                messages=[msg],
                request_replan=False,
            )

        scenarios = ctx["revision_scenarios"]
        verdict = stress_test_candidate(
            ctx["cfg"],
            ctx["signals"],
            ctx["result"],
            scenarios,
            min_scenario_pass_rate=min_rate,
            candidate_id=cid,
            fingerprint=fp,
        )
        if cand is not None:
            cand["risk_verdict"] = verdict
        ctx["last_risk_verdict"] = verdict
        ctx["last_risk_event_id"] = ev_id

        if verdict["passed"]:
            msg = self.make_message(
                run_id=ctx["run_id"],
                receivers=["AdaptiveOrchestrator", "Optimization Agent", "Audit & Memory Agent"],
                msg_type=MessageType.ACCEPT,
                payload={
                    "event_id": ev_id,
                    "parent_event_id": parent_ev,
                    "candidate_id": cid,
                    "fingerprint": fp,
                    "policy_version": pol_ver,
                    "evidence_summary": verdict["summary"],
                    "pass_rate": verdict["pass_rate"],
                    "passed_scenarios": verdict["passed_scenarios"],
                    "n_scenarios": verdict["n_scenarios"],
                    "min_scenario_pass_rate": min_rate,
                },
                round_num=round_num,
            )
            return ActionResult(
                status="SUCCESS",
                outputs=verdict["summary"],
                data={
                    "candidate_id": cid,
                    "fingerprint": fp,
                    "passed": True,
                    "pass_rate": verdict["pass_rate"],
                    "passed_scenarios": verdict["passed_scenarios"],
                    "n_scenarios": verdict["n_scenarios"],
                },
                messages=[msg],
                request_replan=False,
            )

        # Criterion failed -> publish typed CRITIQUE with evidence + tightening-only suggested restriction
        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Optimization Agent", "AdaptiveOrchestrator"],
            msg_type=MessageType.CRITIQUE,
            payload={
                "event_id": ev_id,
                "parent_event_id": parent_ev,
                "candidate_id": cid,
                "fingerprint": fp,
                "policy_version": pol_ver,
                "evidence_summary": verdict["summary"],
                "pass_rate": verdict["pass_rate"],
                "passed_scenarios": verdict["passed_scenarios"],
                "n_scenarios": verdict["n_scenarios"],
                "min_scenario_pass_rate": min_rate,
                "failing_hours": verdict["failing_hours"],
                "baseline_failures": verdict["baseline_failures"],
                "baseline_only_infeasible": verdict["baseline_only_infeasible"],
                "suggested_restriction": verdict["suggested_restriction"],
            },
            round_num=round_num,
        )
        return ActionResult(
            status="SUCCESS",
            outputs=verdict["summary"],
            data={
                "candidate_id": cid,
                "fingerprint": fp,
                "passed": False,
                "pass_rate": verdict["pass_rate"],
                "passed_scenarios": verdict["passed_scenarios"],
                "n_scenarios": verdict["n_scenarios"],
                "failing_hours": verdict["failing_hours"][:5],
                "baseline_only_infeasible": verdict["baseline_only_infeasible"],
                "suggested_restriction": verdict["suggested_restriction"],
            },
            messages=[msg],
            request_replan=True,
            replan_reason=verdict["summary"],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        realised_sav = outcome.get("realised_cost_savings_usd")
        if realised_sav is None:
            return None
        pen_w = float(self.policy.params.get("correction_penalty", 4.0))
        corrections = float(outcome.get("correction_count", 0.0))
        near_misses = float(outcome.get("near_miss_count", 0.0))
        limit_fail = 0.0 if outcome.get("limits_ok", True) else 5.0
        penalty = pen_w * (corrections + near_misses + limit_fail)
        total = float(realised_sav) - penalty
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=total,
            components={
                "realised_cost_savings_usd": float(realised_sav),
                "risk_penalty": -penalty,
                "limit_fail": limit_fail,
            },
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Update per-risk-level bandit reward statistics from delayed realised outcomes."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        seen = set(params.get("seen_episode_ids") or [])
        counts = dict(params.get("arm_counts") or {str(r): 0 for r in RISK_LEVELS})
        sums = dict(params.get("arm_rewards") or {str(r): 0.0 for r in RISK_LEVELS})
        new_count = 0
        new_seen = list(seen)
        plant_key: str | None = None

        for ep in episodes:
            ep_id = ep.get("episode_id")
            r = ep.get("reward")
            if not ep_id or ep_id in seen or r is None:
                continue
            rho = (ep.get("outputs") or {}).get("risk_level")
            if rho is None:
                rho = ((ep.get("decision") or {}).get("chosen") or {}).get("params", {}).get("risk_level")
            if rho is None:
                continue
            key = str(float(rho))
            counts[key] = int(counts.get(key, 0)) + 1
            sums[key] = round(float(sums.get(key, 0.0)) + float(r), 6)
            seen.add(ep_id)
            new_seen.append(ep_id)
            new_count += 1
            if (ep.get("observation") or {}).get("plant_key"):
                plant_key = str(ep["observation"]["plant_key"])

        if new_count == 0:
            return None

        new_params = {
            **params,
            "arm_counts": counts,
            "arm_rewards": sums,
            "seen_episode_ids": new_seen[-500:],
            "total_updates": int(params.get("total_updates", 0)) + new_count,
        }
        best_rho = max(
            (k for k in counts if counts[k] > 0),
            key=lambda k: sums[k] / max(counts[k], 1),
            default="0.5",
        )
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"episodes_processed": new_count, "best_risk_level": float(best_rho), "arm_counts": counts},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        if plant_key:
            self.memory.remember_fact(plant_key, "preferred_risk_level", float(best_rho), confidence=0.85)
        return upd

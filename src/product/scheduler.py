"""Optimization, Carbon accounting and Constraint safety for one forecast day.

Facility model (process level, simplified)
------------------------------------------
The day's load L_t (forecast) is split into
  * the batch process B0_t: an explicitly modelled batch reactor that runs at power P for D
    consecutive hours, normally starting at its usual hour;
  * the rest N_t = L_t - B0_t, of which a share f (the flexible share: storage-supported
    utilities, non-critical cleaning, material handling) may be moved and the rest
    (continuous reactors, essential cooling, safety systems, critical pumps) may not.

Decision variables: the non-batch load y_t and, when the batch may move, binary start
variables s_k (one start in the allowed window). Total load x_t = y_t + b_t.

  minimise  a * (sum p_t x_t) / P_ref  +  w * (sum c_t x_t) / C_ref
  subject to
    1 minimum operating load        x_t >= min_load
    2 maximum operating load        x_t <= max_load
    3 peak demand cap               x_t <= peak_cap
    4 ramp rate                     |x_t - x_t-1| <= ramp
    5 hourly flexibility            |y_t - N_t| <= f N_t
    6 daily energy upper limit      sum y <= (1 + tol) sum N
    7 production-preservation floor sum y >= (1 - tol) sum N
    8 batch completion              sum s = 1, start and finish inside the allowed window
    9 equipment availability        y_t <= N_t and b_t = 0 in unavailable hours

P_ref = sum(X0) * mean|p| and C_ref = sum c X0 are positive by construction, so the objective
stays well defined when wholesale prices are zero or negative. With a movable batch the model
is a mixed-integer linear program (HiGHS); otherwise a linear program (Clarabel).

The Constraint safety agent never trusts the solver: `safety_check` recomputes every limit
from the returned numbers.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd

EPS = 1e-3          # kWh tolerance for interior-point output
HOURS = 24
NIGHT = [22, 23, 0, 1, 2, 3, 4, 5]
EVENING = [17, 18, 19, 20]


@dataclass
class FacilityConfig:
    # objective
    mode: str = "balanced"                 # cost | carbon | balanced | custom
    cost_weight: float = 0.5               # used when mode == custom
    # flexibility and energy band
    flexible_pct: float = 20.0             # share of non-batch load that may move each hour
    energy_tolerance_pct: float = 2.0      # 0 = energy neutral
    # operating limits (kWh per hour); defaults are derived from the plant's own data
    min_load_kwh: float = 0.0
    max_load_kwh: float = 1e9
    peak_cap_kwh: float = 1e9
    ramp_kwh: float = 1e9
    # batch process
    batch_enabled: bool = True
    batch_movable: bool = True
    batch_power_kw: float = 0.0
    batch_duration_h: int = 3
    batch_usual_start: int = 18
    batch_earliest_start: int = 0
    batch_latest_finish: int = 24
    # equipment availability: hours in which flexible equipment is unavailable
    unavailable_hours: list = field(default_factory=list)
    # what-if signals
    price_multiplier: float = 1.0
    evening_price_multiplier: float = 1.0
    night_carbon_multiplier: float = 1.0
    forecast_perturbation_pct: float = 0.0
    # assumed composition of the non-flexible load (documentation of the assumption only)
    continuous_reactor_share: float = 0.55
    cooling_safety_share: float = 0.25
    critical_pumps_share: float = 0.20

    def weights(self) -> tuple[float, float]:
        if self.mode == "cost":
            return 1.0, 0.0
        if self.mode == "carbon":
            return 0.0, 1.0
        if self.mode == "custom":
            a = float(np.clip(self.cost_weight, 0, 1))
            return a, 1 - a
        return 0.5, 0.5

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "FacilityConfig":
        known = FacilityConfig.__dataclass_fields__
        return FacilityConfig(**{k: v for k, v in d.items() if k in known})


def default_config(day_load: np.ndarray, limits: dict) -> FacilityConfig:
    """Limits from the plant's own data; batch sized to the plant (an assumption, disclosed)."""
    mean = float(np.mean(day_load))
    return FacilityConfig(
        min_load_kwh=round(float(limits["min_load_kwh"]), 1),
        max_load_kwh=round(float(limits["max_load_kwh"]), 1),
        peak_cap_kwh=round(float(limits["peak_cap_kwh"]), 1),
        ramp_kwh=round(float(limits["ramp_limit_kwh"]), 1),
        batch_power_kw=round(max(0.15 * mean, 1.0), 1),
    )


# --------------------------------------------------------------------------- #
# day inputs                                                                   #
# --------------------------------------------------------------------------- #
def day_signals(cfg: FacilityConfig, load: np.ndarray, price: np.ndarray, carbon: np.ndarray) -> dict:
    """Apply what-if adjustments and split the load into batch and non-batch parts."""
    hours = np.arange(HOURS)
    L = np.clip(np.asarray(load, float) * (1 + cfg.forecast_perturbation_pct / 100), 0, None)
    p = np.asarray(price, float) * cfg.price_multiplier
    p = np.where(np.isin(hours, EVENING), p * cfg.evening_price_multiplier, p)
    c = np.asarray(carbon, float)
    c = np.where(np.isin(hours, NIGHT), c * cfg.night_carbon_multiplier, c)
    B0 = batch_profile(cfg, cfg.batch_usual_start) if cfg.batch_enabled else np.zeros(HOURS)
    N = np.clip(L - B0, 0, None)
    return {"L": L, "p": p, "c": c, "B0": B0, "N": N, "X0": N + B0}


def batch_profile(cfg: FacilityConfig, start: int) -> np.ndarray:
    b = np.zeros(HOURS)
    b[int(start):int(start) + int(cfg.batch_duration_h)] = cfg.batch_power_kw
    return b


def allowed_starts(cfg: FacilityConfig) -> list[int]:
    D = int(cfg.batch_duration_h)
    out = []
    for k in range(HOURS - D + 1):
        hrs = set(range(k, k + D))
        if k >= cfg.batch_earliest_start and k + D <= cfg.batch_latest_finish and not hrs & set(cfg.unavailable_hours):
            out.append(k)
    return out


# --------------------------------------------------------------------------- #
# pre-checks (configuration sanity before any solve)                           #
# --------------------------------------------------------------------------- #
def precheck(cfg: FacilityConfig) -> list[str]:
    """Operating conditions that can never be satisfied. Any entry blocks the recommendation."""
    issues = []
    if cfg.min_load_kwh > cfg.max_load_kwh:
        issues.append(f"Minimum operating load ({cfg.min_load_kwh:,.0f} kWh) is above the maximum permitted load "
                      f"({cfg.max_load_kwh:,.0f} kWh).")
    if cfg.peak_cap_kwh < cfg.min_load_kwh:
        issues.append(f"Peak demand cap ({cfg.peak_cap_kwh:,.0f} kWh) is below the minimum operating load "
                      f"({cfg.min_load_kwh:,.0f} kWh).")
    if cfg.ramp_kwh <= 0:
        issues.append("Ramp limit must be greater than zero.")
    if not 0 <= cfg.flexible_pct <= 100:
        issues.append("Flexible share must be between 0% and 100%.")
    if cfg.energy_tolerance_pct < 0:
        issues.append("Energy band cannot be negative.")
    if cfg.batch_enabled:
        if cfg.batch_duration_h < 1 or cfg.batch_duration_h > 24:
            issues.append("Batch duration must be between 1 and 24 hours.")
        if cfg.batch_latest_finish - cfg.batch_earliest_start < cfg.batch_duration_h:
            issues.append(f"The batch needs {cfg.batch_duration_h} h but its window is only "
                          f"{cfg.batch_latest_finish - cfg.batch_earliest_start} h long.")
        elif cfg.batch_movable and not allowed_starts(cfg):
            issues.append("No start time for the batch fits the window and equipment availability.")
        if cfg.batch_power_kw > min(cfg.max_load_kwh, cfg.peak_cap_kwh):
            issues.append("Batch power alone exceeds the maximum load or peak cap.")
        if not (cfg.batch_earliest_start <= cfg.batch_usual_start
                and cfg.batch_usual_start + cfg.batch_duration_h <= max(cfg.batch_latest_finish, 24)):
            pass   # the usual (baseline) start may lie outside the new window; the optimizer moves it
    return issues


# --------------------------------------------------------------------------- #
# solve (with optional tightening-only restrictions for agent_assisted mode)   #
# --------------------------------------------------------------------------- #
FAMILIES = ["min_operating_load", "max_operating_load", "peak_cap", "ramp_limit", "hourly_flexibility",
            "daily_energy_upper", "production_floor", "batch_completion", "equipment_availability"]

ALLOWED_RESTRICTION_KEYS = frozenset(
    {"max_extra_load_kwh", "max_load_cut_kwh", "lock_batch", "max_total_shift_kwh"}
)


def normalize_restrictions(restrictions: dict | None) -> dict:
    """Return a canonical, JSON-safe restriction dictionary (empty if None)."""
    if not restrictions:
        return {}
    out: dict = {}
    if restrictions.get("max_extra_load_kwh"):
        out["max_extra_load_kwh"] = {
            int(h): round(float(v), 4) for h, v in sorted(restrictions["max_extra_load_kwh"].items(), key=lambda kv: int(kv[0]))
        }
    if restrictions.get("max_load_cut_kwh"):
        out["max_load_cut_kwh"] = {
            int(h): round(float(v), 4) for h, v in sorted(restrictions["max_load_cut_kwh"].items(), key=lambda kv: int(kv[0]))
        }
    if restrictions.get("lock_batch"):
        out["lock_batch"] = True
    if restrictions.get("max_total_shift_kwh") is not None:
        out["max_total_shift_kwh"] = round(float(restrictions["max_total_shift_kwh"]), 4)
    return out


def validate_restrictions_only_tighten(
    prev_restrictions: dict | None,
    new_restrictions: dict | None,
    cfg: FacilityConfig | None = None,
) -> dict:
    """Validate that `new_restrictions` ONLY tightens constraints vs `prev_restrictions` (Ground rule 2).

    Raises `ValueError` if any unknown/relaxing key is present, any hourly cap increases,
    a locked batch is unlocked, or `max_total_shift_kwh` increases.
    """
    if new_restrictions is None:
        return normalize_restrictions(prev_restrictions)
    unknown = set(new_restrictions.keys()) - ALLOWED_RESTRICTION_KEYS
    if unknown:
        raise ValueError(f"Unsupported or relaxing restriction keys: {sorted(unknown)}")

    prev = normalize_restrictions(prev_restrictions)
    merged_extra = dict(prev.get("max_extra_load_kwh") or {})
    for h_raw, cap_raw in (new_restrictions.get("max_extra_load_kwh") or {}).items():
        h = int(h_raw)
        cap = float(cap_raw)
        if not (0 <= h < HOURS):
            raise ValueError(f"Hour {h} out of range 0..23.")
        if cap < -1e-9:
            raise ValueError(f"max_extra_load_kwh[{h}] must be >= 0 (got {cap}).")
        cap = max(0.0, cap)
        if h in merged_extra and cap > merged_extra[h] + 1e-6:
            raise ValueError(
                f"Restriction relaxation forbidden at hour {h:02d}:00 "
                f"(new max_extra_load_kwh={cap:.2f} > previous {merged_extra[h]:.2f})."
            )
        merged_extra[h] = round(min(merged_extra[h], cap) if h in merged_extra else cap, 4)

    merged_cut = dict(prev.get("max_load_cut_kwh") or {})
    for h_raw, cap_raw in (new_restrictions.get("max_load_cut_kwh") or {}).items():
        h = int(h_raw)
        cap = float(cap_raw)
        if not (0 <= h < HOURS):
            raise ValueError(f"Hour {h} out of range 0..23.")
        if cap < -1e-9:
            raise ValueError(f"max_load_cut_kwh[{h}] must be >= 0 (got {cap}).")
        cap = max(0.0, cap)
        if h in merged_cut and cap > merged_cut[h] + 1e-6:
            raise ValueError(
                f"Restriction relaxation forbidden at hour {h:02d}:00 "
                f"(new max_load_cut_kwh={cap:.2f} > previous {merged_cut[h]:.2f})."
            )
        merged_cut[h] = round(min(merged_cut[h], cap) if h in merged_cut else cap, 4)

    prev_lock = bool(prev.get("lock_batch", False))
    new_lock = bool(new_restrictions.get("lock_batch", prev_lock))
    if prev_lock and not new_lock:
        raise ValueError("Restriction relaxation forbidden: cannot unlock a locked batch.")

    prev_tot = prev.get("max_total_shift_kwh")
    new_tot = new_restrictions.get("max_total_shift_kwh")
    merged_tot = prev_tot
    if new_tot is not None:
        val_tot = float(new_tot)
        if val_tot < -1e-9:
            raise ValueError(f"max_total_shift_kwh must be >= 0 (got {val_tot}).")
        val_tot = max(0.0, val_tot)
        if prev_tot is not None and val_tot > float(prev_tot) + 1e-6:
            raise ValueError(
                f"Restriction relaxation forbidden: new max_total_shift_kwh={val_tot:.2f} > previous {float(prev_tot):.2f}."
            )
        merged_tot = round(min(float(prev_tot), val_tot) if prev_tot is not None else val_tot, 4)

    out: dict = {}
    if merged_extra:
        out["max_extra_load_kwh"] = dict(sorted(merged_extra.items()))
    if merged_cut:
        out["max_load_cut_kwh"] = dict(sorted(merged_cut.items()))
    if prev_lock or new_lock:
        out["lock_batch"] = True
    if merged_tot is not None:
        out["max_total_shift_kwh"] = merged_tot
    return out


def candidate_fingerprint(res: dict, restrictions: dict | None = None) -> str:
    """Deterministic SHA-256 fingerprint of a candidate schedule's hourly numbers and restrictions."""
    payload = {
        "status": res.get("status"),
        "x": [round(float(v), 3) for v in (res.get("x") if res.get("x") is not None else [])],
        "y": [round(float(v), 3) for v in (res.get("y") if res.get("y") is not None else [])],
        "b": [round(float(v), 3) for v in (res.get("b") if res.get("b") is not None else [])],
        "batch_start": res.get("batch_start"),
        "restrictions": normalize_restrictions(restrictions),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build(cfg: FacilityConfig, s: dict, drop: str | None = None, restrictions: dict | None = None):
    N, p, c, X0 = s["N"], s["p"], s["c"], s["X0"]
    f, tol = cfg.flexible_pct / 100, cfg.energy_tolerance_pct / 100
    restr = normalize_restrictions(restrictions)
    y = cp.Variable(HOURS)
    cons = {k: [] for k in FAMILIES}
    integer = False
    allow_batch_move = cfg.batch_enabled and cfg.batch_movable and not restr.get("lock_batch", False)
    if allow_batch_move:
        starts = allowed_starts(cfg)
        if not starts:
            return None
        z = cp.Variable(len(starts), boolean=True)
        M = np.zeros((HOURS, len(starts)))
        for j, k in enumerate(starts):
            M[k:k + cfg.batch_duration_h, j] = cfg.batch_power_kw
        b = M @ z
        cons["batch_completion"] = [cp.sum(z) == 1]
        integer = True
    else:
        b = s["B0"]
        z, starts = None, []
    x = y + b
    cons["min_operating_load"] = [x >= cfg.min_load_kwh]
    cons["max_operating_load"] = [x <= cfg.max_load_kwh]
    cons["peak_cap"] = [x <= cfg.peak_cap_kwh]
    cons["ramp_limit"] = [x[1:] - x[:-1] <= cfg.ramp_kwh, x[:-1] - x[1:] <= cfg.ramp_kwh]
    cons["hourly_flexibility"] = [y >= (1 - f) * N, y <= (1 + f) * N]
    cons["daily_energy_upper"] = [cp.sum(y) <= (1 + tol) * N.sum()]
    cons["production_floor"] = [cp.sum(y) >= (1 - tol) * N.sum()]
    un = [h for h in cfg.unavailable_hours if 0 <= h < HOURS]
    if un:
        cons["equipment_availability"] = [y[un] <= N[un]]
    if drop:
        cons[drop] = []

    extra_cons = []
    if restr:
        for h, cap in (restr.get("max_extra_load_kwh") or {}).items():
            extra_cons.append(y[int(h)] - N[int(h)] <= float(cap))
        for h, cap in (restr.get("max_load_cut_kwh") or {}).items():
            extra_cons.append(N[int(h)] - y[int(h)] <= float(cap))
        if restr.get("max_total_shift_kwh") is not None:
            d_shift = cp.Variable(HOURS, nonneg=True)
            extra_cons.extend([
                d_shift >= y - N,
                d_shift >= N - y,
                cp.sum(d_shift) <= float(restr["max_total_shift_kwh"]),
            ])

    a, w = cfg.weights()
    p_ref = max(float(X0.sum() * np.mean(np.abs(p))), 1e-9)
    c_ref = max(float(c @ X0), 1e-9)
    obj = cp.Minimize(a * (p @ x) / p_ref + w * (c @ x) / c_ref)
    prob = cp.Problem(obj, [k for v in cons.values() for k in v] + extra_cons)
    return prob, y, z, starts, integer, b


def _solve(prob, integer):
    try:
        if integer:
            prob.solve(solver=cp.HIGHS)
        else:
            prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        prob.solve(solver=cp.HIGHS if integer else cp.SCS)
    return prob.status


def solve(cfg: FacilityConfig, s: dict, restrictions: dict | None = None) -> dict:
    """Returns status OPTIMAL / BLOCKED with the schedule or the reasons it was blocked."""
    t0 = time.perf_counter()
    issues = precheck(cfg)
    if issues:
        return {"status": "BLOCKED", "reasons": issues, "solve_ms": 0.0, "solver": None}
    restr = normalize_restrictions(restrictions)
    built = _build(cfg, s, restrictions=restr if restr else None)
    if built is None:
        return {"status": "BLOCKED", "reasons": ["No start time for the batch fits the window."], "solve_ms": 0.0, "solver": None}
    prob, y, z, starts, integer, b = built
    status = _solve(prob, integer)
    ms = (time.perf_counter() - t0) * 1000
    solver = "HiGHS (mixed-integer)" if integer else "Clarabel (linear program)"
    if status not in ("optimal", "optimal_inaccurate") or y.value is None:
        return {"status": "BLOCKED", "reasons": diagnose(cfg, s), "solve_ms": ms, "solver": solver}
    yv = np.clip(np.asarray(y.value, float), 0, None)
    if z is not None:
        start = starts[int(np.argmax(z.value))]
        bv = batch_profile(cfg, start)
    else:
        start = cfg.batch_usual_start if cfg.batch_enabled else None
        bv = np.asarray(s["B0"], float)
    return {"status": "OPTIMAL", "y": yv, "b": bv, "x": yv + bv, "batch_start": start, "solve_ms": ms,
            "solver": solver, "objective": float(prob.value), "reasons": []}


LABELS = {"min_operating_load": "minimum operating load", "max_operating_load": "maximum operating load",
          "peak_cap": "peak demand cap", "ramp_limit": "ramp rate limit", "hourly_flexibility": "hourly flexibility",
          "daily_energy_upper": "daily energy upper limit", "production_floor": "production-preservation floor",
          "batch_completion": "batch completion", "equipment_availability": "equipment availability"}


def diagnose(cfg: FacilityConfig, s: dict) -> list[str]:
    """Which single limit, if removed, would make the day feasible."""
    culprits = []
    for fam in FAMILIES:
        built = _build(cfg, s, drop=fam)
        if built is None:
            continue
        prob, *_ , integer, _b = built
        if _solve(prob, integer) in ("optimal", "optimal_inaccurate"):
            culprits.append(LABELS[fam])
    X0 = s["X0"]
    msg = ["No schedule satisfies all operating limits for this day."]
    if culprits:
        msg.append("Conflicting limit(s): " + ", ".join(culprits) + ".")
    if X0.max() > min(cfg.max_load_kwh, cfg.peak_cap_kwh) * (1 + 1e-9):
        msg.append(f"The forecast load itself reaches {X0.max():,.0f} kWh, above the maximum load / peak cap.")
    if X0.min() < cfg.min_load_kwh:
        msg.append(f"The forecast load itself drops to {X0.min():,.0f} kWh, below the minimum operating load.")
    return msg


# --------------------------------------------------------------------------- #
# Constraint safety agent                                                      #
# --------------------------------------------------------------------------- #
RULES = {
    "min_operating_load": "Load stays at or above the minimum operating load",
    "max_operating_load": "Equipment capacity is not exceeded",
    "peak_cap": "Peak demand cap is respected",
    "ramp_limit": "Hour-to-hour change stays within the ramp limit",
    "hourly_flexibility": "Moved load stays within the permitted share of each hour",
    "daily_energy_upper": "Additional energy use stays within the allowance",
    "production_floor": "Modelled energy requirement is retained (production proxy)",
    "batch_completion": "Batch runs once, for its full duration, inside its window",
    "equipment_availability": "No extra load and no batch in unavailable hours",
}


def safety_check(cfg: FacilityConfig, s: dict, res: dict) -> pd.DataFrame:
    """Independent recomputation of every limit from the schedule's own numbers."""
    x, y, b, N = res["x"], res["y"], res["b"], s["N"]
    f, tol = cfg.flexible_pct / 100, cfg.energy_tolerance_pct / 100
    rows = []

    def add(key, limit, observed, margin, applies=True):
        rows.append({"constraint": key, "rule": RULES[key], "limit": limit, "observed": observed,
                     "margin": margin, "status": ("PASS" if margin >= -EPS else "FAIL") if applies else "N/A"})

    add("min_operating_load", cfg.min_load_kwh, x.min(), x.min() - cfg.min_load_kwh)
    add("max_operating_load", cfg.max_load_kwh, x.max(), cfg.max_load_kwh - x.max())
    add("peak_cap", cfg.peak_cap_kwh, x.max(), cfg.peak_cap_kwh - x.max())
    d = np.abs(np.diff(x)).max()
    add("ramp_limit", cfg.ramp_kwh, d, cfg.ramp_kwh - d)
    dev = np.abs(y - N) - f * N
    add("hourly_flexibility", f * 100, float((np.abs(y - N) / np.maximum(N, 1e-9)).max() * 100), -dev.max())
    add("daily_energy_upper", (1 + tol) * N.sum(), y.sum(), (1 + tol) * N.sum() - y.sum())
    add("production_floor", (1 - tol) * N.sum(), y.sum(), y.sum() - (1 - tol) * N.sum())
    if cfg.batch_enabled:
        on = np.where(b > EPS)[0]
        contiguous = len(on) == cfg.batch_duration_h and (len(on) == 0 or on[-1] - on[0] + 1 == len(on))
        inside = len(on) > 0 and on[0] >= (cfg.batch_earliest_start if cfg.batch_movable else 0) and \
            on[-1] + 1 <= (cfg.batch_latest_finish if cfg.batch_movable else 24)
        energy = b.sum()
        need = cfg.batch_power_kw * cfg.batch_duration_h
        ok = contiguous and inside and abs(energy - need) <= EPS * 10
        add("batch_completion", need, energy, 0.0 if ok else -abs(energy - need) - 1)
    else:
        add("batch_completion", 0, 0, 0, applies=False)
    un = [h for h in cfg.unavailable_hours if 0 <= h < HOURS]
    if un:
        extra = max(float((y[un] - N[un]).max()), float(b[un].max()))
        add("equipment_availability", 0.0, extra, -extra)
    else:
        add("equipment_availability", 0, 0, 0, applies=False)
    return pd.DataFrame(rows)


def blocked_report(cfg: FacilityConfig, reasons: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{"constraint": "configuration", "rule": "Operating conditions must be feasible",
                          "limit": None, "observed": None, "margin": None, "status": "FAIL",
                          "detail": " ".join(reasons)}])


# --------------------------------------------------------------------------- #
# Carbon accounting agent                                                      #
# --------------------------------------------------------------------------- #
def account(x: np.ndarray, X0: np.ndarray, p: np.ndarray, c: np.ndarray) -> dict:
    """C = sum L_t P_t ;  E = sum L_t I_t / 1000. Computed twice (vector and hour by hour) to reconcile."""
    b_cost, o_cost = float(X0 @ p), float(x @ p)
    b_co2, o_co2 = float(X0 @ c) / 1000, float(x @ c) / 1000
    loop_cost = sum(float(x[t]) * float(p[t]) for t in range(len(x)))
    loop_co2 = sum(float(x[t]) * float(c[t]) for t in range(len(x))) / 1000
    b_e, o_e = float(X0.sum()), float(x.sum())
    sav, co2 = b_cost - o_cost, b_co2 - o_co2
    less_cost = (b_e - o_e) * (b_cost / b_e) if b_e else 0.0
    less_co2 = (b_e - o_e) * (b_co2 / b_e) if b_e else 0.0
    return {
        "baseline_energy_kwh": b_e, "optimized_energy_kwh": o_e, "energy_change_pct": (o_e - b_e) / b_e * 100 if b_e else 0.0,
        "baseline_cost_usd": b_cost, "optimized_cost_usd": o_cost, "cost_savings_usd": sav,
        "cost_savings_pct": sav / max(abs(b_cost), 1e-9) * 100,
        "baseline_co2_kg": b_co2, "optimized_co2_kg": o_co2, "co2_avoided_kg": co2,
        "co2_reduction_pct": co2 / max(b_co2, 1e-9) * 100,
        "cost_from_shifting_usd": sav - less_cost, "cost_from_less_energy_usd": less_cost,
        "co2_from_shifting_kg": co2 - less_co2, "co2_from_less_energy_kg": less_co2,
        "reconciled": bool(abs(loop_cost - o_cost) < 1e-6 and abs(loop_co2 - o_co2) < 1e-6),
    }


def hourly_table(s: dict, res: dict) -> pd.DataFrame:
    x = res["x"] if res.get("status") == "OPTIMAL" else s["X0"]
    t = pd.DataFrame({"hour": np.arange(HOURS), "baseline_kwh": s["X0"], "optimized_kwh": x,
                      "batch_baseline_kwh": s["B0"], "batch_optimized_kwh": res.get("b", s["B0"]),
                      "price_usd_kwh": s["p"], "carbon_g_kwh": s["c"]})
    t["shift_kwh"] = t["optimized_kwh"] - t["baseline_kwh"]
    t["baseline_cost_usd"] = t["baseline_kwh"] * t["price_usd_kwh"]
    t["optimized_cost_usd"] = t["optimized_kwh"] * t["price_usd_kwh"]
    t["baseline_co2_kg"] = t["baseline_kwh"] * t["carbon_g_kwh"] / 1000
    t["optimized_co2_kg"] = t["optimized_kwh"] * t["carbon_g_kwh"] / 1000
    return t


# --------------------------------------------------------------------------- #
# measure on the real day (forecast error analysis)                            #
# --------------------------------------------------------------------------- #
def apply_to_actual(cfg: FacilityConfig, s_fc: dict, res: dict, actual, price, carbon, compute_ideal: bool = True) -> dict | None:
    """Follow the plan's kWh moves on the real load, corrected minimally so every limit holds."""
    if res.get("status") != "OPTIMAL" or actual is None or np.isnan(np.asarray(actual, float)).any():
        return None
    cfg0 = FacilityConfig.from_dict({**cfg.to_dict(), "forecast_perturbation_pct": 0.0})
    s_act = day_signals(cfg0, actual, price, carbon)
    Na, b = s_act["N"], res["b"]
    f, tol = cfg.flexible_pct / 100, cfg.energy_tolerance_pct / 100
    target = Na + (res["y"] - s_fc["N"])
    y = cp.Variable(HOURS)
    x = y + b
    cons = [y >= (1 - f) * Na, y <= (1 + f) * Na, cp.sum(y) <= (1 + tol) * Na.sum(), cp.sum(y) >= (1 - tol) * Na.sum(),
            x >= cfg.min_load_kwh, x <= cfg.max_load_kwh, x <= cfg.peak_cap_kwh,
            x[1:] - x[:-1] <= cfg.ramp_kwh, x[:-1] - x[1:] <= cfg.ramp_kwh]
    un = [h for h in cfg.unavailable_hours if 0 <= h < HOURS]
    if un:
        cons.append(y[un] <= Na[un])
    prob = cp.Problem(cp.Minimize(cp.norm1(y - target)), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        prob.solve(solver=cp.SCS)
    if y.value is None:
        return None
    real = {"status": "OPTIMAL", "y": np.clip(y.value, 0, None), "b": b}
    real["x"] = real["y"] + b
    X0a = Na + s_act["B0"]
    real_acc = account(real["x"], X0a, s_act["p"], s_act["c"])
    ideal_acc = None
    if compute_ideal:
        ideal = solve(cfg0, s_act)
        ideal_acc = account(ideal["x"], X0a, s_act["p"], s_act["c"]) if ideal["status"] == "OPTIMAL" else None
    checks = safety_check(cfg, s_act, real)
    return {"real": real_acc, "ideal": ideal_acc, "real_x": real["x"], "actual_x0": X0a,
            "limits_ok": bool((checks["status"] != "FAIL").all())}


# --------------------------------------------------------------------------- #
# sensitivity analysis                                                         #
# --------------------------------------------------------------------------- #
SENSITIVITY = [("Baseline (no optimization)", 0.0, "balanced", False),
               ("Conservative", 10.0, "balanced", True), ("Standard", 20.0, "balanced", True),
               ("High flexibility", 30.0, "balanced", True), ("Cost priority", 20.0, "cost", True),
               ("Carbon priority", 20.0, "carbon", True), ("Energy-neutral", 20.0, "balanced", True)]


def sensitivity(cfg: FacilityConfig, load, price, carbon) -> pd.DataFrame:
    rows = []
    for name, flex, mode, batch_moves in SENSITIVITY:
        c2 = FacilityConfig.from_dict({**cfg.to_dict(), "flexible_pct": flex, "mode": mode,
                                       "batch_movable": cfg.batch_movable and batch_moves,
                                       "energy_tolerance_pct": 0.0 if name == "Energy-neutral" or flex == 0 else cfg.energy_tolerance_pct})
        s = day_signals(c2, load, price, carbon)
        r = solve(c2, s)
        if r["status"] != "OPTIMAL":
            rows.append({"scenario": name, "flexible_pct": flex, "objective": mode, "status": "BLOCKED"})
            continue
        a = account(r["x"], s["X0"], s["p"], s["c"])
        ok = (safety_check(c2, s, r)["status"] != "FAIL").all()
        rows.append({"scenario": name, "flexible_pct": flex, "objective": mode, "status": "OPTIMAL",
                     "cost_saving_pct": a["cost_savings_pct"], "cost_saving_usd": a["cost_savings_usd"],
                     "co2_reduction_pct": a["co2_reduction_pct"], "co2_avoided_kg": a["co2_avoided_kg"],
                     "energy_change_pct": a["energy_change_pct"], "limits": "7/7 + process" if ok else "FAIL",
                     "solve_ms": r["solve_ms"]})
    return pd.DataFrame(rows)

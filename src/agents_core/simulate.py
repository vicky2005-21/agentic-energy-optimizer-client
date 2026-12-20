"""Closed-loop rolling-origin simulator / digital twin (AG-4.1..AG-4.4, Q3, Q4e).

Replays historical industrial days sequentially so agents can demonstrate genuine
closed-loop learning from realised outcomes and (clearly labelled) simulated engineer
feedback — always paired side-by-side against the fixed Phase 1 baseline on the exact
same days and seed (GR-10).

Strict anti-leakage protocol (GR-6):
- Operating limits and shutdown thresholds are estimated solely from the warm-up period
  (< first simulated day).
- For simulated day D, every model, conformal quantile, memory recall, calibration model,
  and preference bandit sees ONLY data and outcomes from days < D.

Retraining policy (Q3):
- During simulations, the Forecasting Agent retrains every `retrain_cadence_days` (default 7)
  AND immediately whenever Page-Hinkley detects residual drift.
- Live single-day runs from the UI always train fresh on all history < D.

Isolated database (Q4e):
- Simulations default to an isolated experiment SQLite database under
  `outputs/experiments/sim_runs/` and never modify `data/app/energy_assistant.db`.

CLI usage:
    python -m src.agents_core.simulate --plant steel --days 30 --seed 1
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.agents import custom_data as CD
from src.agents import data_agent as DA
from src.agents import forecasting_agent as FA
from src.agents_core import migrations
from src.agents_core.agents.accountability_agent import AccountabilityAgent
from src.agents_core.agents.forecasting_agent import ForecastingAgent
from src.agents_core.agents.optimization_agent import OptimizationAgent
from src.agents_core.agents.preference_agent import DEFAULT_ARMS, PreferenceLearningAgent
from src.agents_core.agents.risk_agent import generate_scenarios, solve_robust
from src.agents_core.agents.safety_agent import SafetyAgent
from src.agents_core.bus import InMemoryMessageBus
from src.agents_core.rewards import record_feedback, record_outcome, run_learning_cycle, score_run_episodes
from src.agents_core.types import new_id, utc_now
from src.product import forecast as F
from src.product import pipeline as P
from src.product import scheduler as S
from src.product import store
from src.utils import config as C

SIM_ENGINEER_CONFIG_PATH = Path(__file__).resolve().parent / "sim_engineer_config.json"

PLANTS: dict[str, tuple[str, Path]] = {
    "steel": ("Steel plant (South Korea, 2018)", C.SAMPLES_DIR / "steel_plant_2018.csv"),
    "cement_1": ("Cement plant 1 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Cement_1.csv"),
    "cement_2": ("Cement plant 2 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Cement_2.csv"),
    "forge_1": ("Forging plant 1 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Forge_1.csv"),
    "forge_2": ("Forging plant 2 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Forge_2.csv"),
    "metal_1": ("Metal plant 1 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Metal_1.csv"),
    "metal_2": ("Metal plant 2 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Metal_2.csv"),
    "metal_3": ("Metal plant 3 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Metal_3.csv"),
    "paper": ("Paper mill (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Paper.csv"),
    "steel_1": ("Steel plant 1 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Steel_1.csv"),
    "steel_2": ("Steel plant 2 (South Korea, 2019)", C.SAMPLES_DIR / "korea_factories_2019" / "Steel_2.csv"),
}


def load_engineer_config(config_path: Path = SIM_ENGINEER_CONFIG_PATH) -> dict[str, Any]:
    """Load the documented simulated-engineer preference config file."""
    return json.loads(config_path.read_text(encoding="utf-8"))


@dataclass
class SimulatedEngineer:
    """Configurable, documented synthetic engineer for closed-loop evaluation (AG-4.2).

    Clearly labelled `simulated=True` in every feedback row and UI surface.
    """

    profile_name: str
    label: str
    description: str
    max_flexible_pct: float
    max_peak_shift_pct: float
    weekday_preferred_modes: list[str]
    weekend_preferred_modes: list[str]
    min_promised_saving_pct: float
    noise_rate: float = 0.05
    simulated: bool = True

    @classmethod
    def from_config(
        cls,
        profile_name: str | None = None,
        overrides: dict[str, Any] | None = None,
        config_path: Path = SIM_ENGINEER_CONFIG_PATH,
    ) -> "SimulatedEngineer":
        raw = load_engineer_config(config_path)
        pname = profile_name or raw["default_profile"]
        if pname not in raw["profiles"]:
            raise ValueError(f"Unknown simulated engineer profile '{pname}'. Choices: {list(raw['profiles'])}")
        prof = {**raw["profiles"][pname], **(overrides or {})}
        return cls(
            profile_name=pname,
            label=str(prof["label"]),
            description=str(prof["description"]),
            max_flexible_pct=float(prof["max_flexible_pct"]),
            max_peak_shift_pct=float(prof["max_peak_shift_pct"]),
            weekday_preferred_modes=list(prof["weekday_preferred_modes"]),
            weekend_preferred_modes=list(prof["weekend_preferred_modes"]),
            min_promised_saving_pct=float(prof["min_promised_saving_pct"]),
            noise_rate=float(prof.get("noise_rate", 0.05)),
            simulated=True,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "label": self.label,
            "description": self.description,
            "max_flexible_pct": self.max_flexible_pct,
            "max_peak_shift_pct": self.max_peak_shift_pct,
            "weekday_preferred_modes": list(self.weekday_preferred_modes),
            "weekend_preferred_modes": list(self.weekend_preferred_modes),
            "min_promised_saving_pct": self.min_promised_saving_pct,
            "noise_rate": self.noise_rate,
            "simulated": True,
        }

    def approval_probability(
        self,
        flexible_pct: float,
        mode: str,
        is_weekend: bool,
        peak_shift_pct: float,
        promised_saving_pct: float,
    ) -> tuple[float, str]:
        """Compute exact clean approval probability (before decision noise) and reason."""
        if flexible_pct > self.max_flexible_pct + 1e-9:
            return 0.05, f"Rejected (simulated): flexibility {flexible_pct:.0f}% > max {self.max_flexible_pct:.0f}%."
        if peak_shift_pct > self.max_peak_shift_pct + 1e-9:
            return 0.08, f"Rejected (simulated): peak load shift {peak_shift_pct:.1f}% > max {self.max_peak_shift_pct:.0f}%."
        if promised_saving_pct < self.min_promised_saving_pct:
            return 0.25, f"Low saving (simulated): {promised_saving_pct:.2f}% < threshold {self.min_promised_saving_pct:.1f}%."
        preferred = self.weekend_preferred_modes if is_weekend else self.weekday_preferred_modes
        if mode in preferred:
            return 0.95, f"Approved (simulated): '{mode}' matches {'weekend' if is_weekend else 'weekday'} preference."
        return 0.30, f"Mode mismatch (simulated): prefers {preferred} on {'weekends' if is_weekend else 'weekdays'}."

    def effective_prob(self, clean_prob: float) -> float:
        """Apply symmetric Bernoulli label noise rate to clean approval probability."""
        n = float(np.clip(self.noise_rate, 0.0, 0.49))
        return clean_prob * (1.0 - n) + (1.0 - clean_prob) * n

    def evaluate(
        self,
        flexible_pct: float,
        mode: str,
        is_weekend: bool,
        peak_shift_pct: float,
        promised_saving_pct: float,
        uniform_draw: float,
    ) -> dict[str, Any]:
        """Evaluate one proposed schedule using a paired uniform random draw `u in [0, 1)`."""
        clean_p, reason = self.approval_probability(
            flexible_pct, mode, is_weekend, peak_shift_pct, promised_saving_pct
        )
        eff_p = self.effective_prob(clean_p)
        approved = bool(uniform_draw < eff_p)
        return {
            "approved": approved,
            "decision": "APPROVED" if approved else "REJECTED",
            "clean_prob": round(clean_p, 4),
            "effective_prob": round(eff_p, 4),
            "reason": reason,
            "simulated": True,
        }

    def oracle_best_prob(self, is_weekend: bool, arms: list[dict[str, Any]] = DEFAULT_ARMS) -> float:
        """Maximum expected approval probability among safe arms on this day type (for regret)."""
        best = 0.0
        for arm in arms:
            p, _ = self.approval_probability(
                flexible_pct=float(arm["flexible_pct"]),
                mode=str(arm["mode"]),
                is_weekend=is_weekend,
                peak_shift_pct=float(arm["flexible_pct"]) * 0.8,
                promised_saving_pct=max(self.min_promised_saving_pct + 1.0, 2.0),
            )
            best = max(best, self.effective_prob(p))
        return best


def make_isolated_connect(db_path: Path) -> Callable[[], Any]:
    """Create a SQLite connection factory isolated to `db_path` (never touches operational DB, Q4e)."""
    db_path = Path(db_path)

    @contextmanager
    def _connect():
        db_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(db_path, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        con.executescript(store.SCHEMA)
        migrations.apply_migrations(con)
        try:
            yield con
            con.commit()
        finally:
            con.close()

    return _connect


def _save_sim_run(connect_fn: Callable[[], Any], run: dict[str, Any]) -> None:
    payload_json = store._j(run.get("payload", {}))
    with connect_fn() as con:
        prev_hash = migrations.latest_chain_hash(con, exclude_run_id=run["run_id"])
        row_for_hash = {
            "run_id": run["run_id"],
            "parent_run_id": None,
            "created_utc": run["created_utc"],
            "source": run["source"],
            "dataset_name": run["dataset_name"],
            "dataset_hash": run.get("dataset_hash"),
            "dataset_days": run.get("dataset_days"),
            "forecast_date": run["forecast_date"],
            "status": run["status"],
            "status_detail": run.get("status_detail", ""),
            "model_version": run.get("model_version"),
            "payload": payload_json,
        }
        row_hash = migrations.compute_run_hash(row_for_hash, prev_hash)
        con.execute(
            """INSERT OR REPLACE INTO runs (
                run_id, parent_run_id, created_utc, source,
                dataset_name, dataset_hash, dataset_days, forecast_date,
                status, status_detail, model_version,
                approval_status, approval_note, reviewer, reviewed_utc,
                payload, prev_hash, row_hash
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run["run_id"],
                None,
                run["created_utc"],
                run["source"],
                run["dataset_name"],
                run.get("dataset_hash"),
                run.get("dataset_days"),
                run["forecast_date"],
                run["status"],
                run.get("status_detail", ""),
                run.get("model_version"),
                run.get("approval_status"),
                run.get("approval_note"),
                run.get("reviewer"),
                run.get("reviewed_utc"),
                payload_json,
                prev_hash,
                row_hash,
            ),
        )


def load_plant_series(plant: str, raw_df: pd.DataFrame | None = None) -> tuple[str, pd.DataFrame]:
    """Load hourly load + German market signals without global future-dependent scaling (GR-6)."""
    if raw_df is not None:
        label = plant
        raw = raw_df.copy()
    else:
        key = plant.lower()
        if key not in PLANTS:
            raise ValueError(f"Unknown plant '{plant}'. Available: {list(PLANTS)}")
        label, path = PLANTS[key]
        raw = pd.read_csv(path)

    hourly = CD.to_hourly(raw, "timestamp", "load_kwh", "kWh")
    # Strictly causal gap filling (forward-fill only, with bfill solely for leading NaNs) -> zero NaNs, zero future leakage
    y = hourly[C.TARGET_COL].ffill().bfill().clip(lower=0.0)
    hourly = hourly.assign(**{C.TARGET_COL: y})
    days = hourly.groupby(hourly.index.normalize()).size()
    whole = days.index[days == 24]
    hourly = hourly[hourly.index.normalize().isin(whole)].copy()

    price, carbon, _ = CD.market_signals(hourly.index)
    df = pd.DataFrame(
        {
            "timestamp": hourly.index,
            C.TARGET_COL: hourly[C.TARGET_COL].values.astype(float),
            "electricity_price_usd_kwh": np.asarray(price, dtype=float),
            "carbon_intensity_gco2_kwh": np.asarray(carbon, dtype=float),
            "production_mode": "normal",
        }
    )
    return label, df


def _derive_warmup_limits_and_calendar(
    df: pd.DataFrame,
    first_sim_day: pd.Timestamp,
) -> tuple[dict[str, float], pd.Series, float]:
    """Derive operating limits and shutdown threshold strictly from warm-up days (< first_sim_day)."""
    warm = df[df["timestamp"] < first_sim_day]
    if len(warm) < 24 * 14:
        raise ValueError("Need at least 14 warm-up days before the simulation starts.")
    y_w = warm[C.TARGET_COL].values.astype(float)
    limits = {
        "min_load_kwh": round(float(0.90 * np.quantile(y_w, 0.01)), 1),
        "max_load_kwh": round(float(1.15 * np.quantile(y_w, 0.98)), 1),
        "peak_cap_kwh": round(float(np.quantile(y_w, 0.98)), 1),
        "ramp_limit_kwh": round(float(1.05 * np.max(np.abs(np.diff(y_w)))), 1),
    }
    # Shutdown calendar threshold strictly from warm-up weekdays
    warm_daily = warm.groupby(warm["timestamp"].dt.normalize())[C.TARGET_COL].sum()
    warm_wk = warm_daily[warm_daily.index.dayofweek < 5]
    med_wk = float(warm_wk.median()) if len(warm_wk) else float(warm_daily.median())
    thresh = C.SHUTDOWN_THRESHOLD * med_wk

    # A plant knows its own planned shutdown calendar a day ahead; reconstruct using warm-up threshold only
    all_daily = df.groupby(df["timestamp"].dt.normalize())[C.TARGET_COL].sum()
    shut_by_day = ((all_daily < thresh) & (all_daily.index.dayofweek != 6)).astype(int)
    shut_col = df["timestamp"].dt.normalize().map(shut_by_day).fillna(0).astype(int)
    warm_cap = float(y_w.mean() + 6.0 * y_w.std())
    return limits, shut_col, warm_cap


def _day_wape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.abs(actual - pred).sum() / max(float(np.abs(actual).sum()), 1e-6) * 100.0)


def _solve_fast(
    cfg: S.FacilityConfig,
    load: np.ndarray,
    price: np.ndarray,
    carbon: np.ndarray,
    actual: np.ndarray,
) -> dict[str, Any]:
    """Solve schedule + deterministic safety check + accounting + apply_to_actual (no 7x sensitivity)."""
    s = S.day_signals(cfg, load, price, carbon)
    res = S.solve(cfg, s)
    if res["status"] != "OPTIMAL":
        return {
            "status": "BLOCKED",
            "signals": s,
            "result": res,
            "checks": S.blocked_report(cfg, res["reasons"]),
            "accounting": None,
            "measured": None,
            "limits_ok": False,
        }
    checks = S.safety_check(cfg, s, res)
    applied = checks[checks.status != "N/A"]
    passed = bool((applied.status == "PASS").all())
    if not passed:
        return {
            "status": "BLOCKED",
            "signals": s,
            "result": res,
            "checks": checks,
            "accounting": None,
            "measured": None,
            "limits_ok": False,
        }
    acc = S.account(res["x"], s["X0"], s["p"], s["c"])
    measured = S.apply_to_actual(cfg, s, res, actual, price, carbon)
    return {
        "status": "OPTIMAL",
        "signals": s,
        "result": res,
        "checks": checks,
        "accounting": acc,
        "measured": measured,
        "limits_ok": bool(measured["limits_ok"]) if measured else False,
    }


def run_simulation(
    plant: str = "steel",
    days: int = 30,
    warmup_days: int = 60,
    seed: int = 42,
    profile_name: str | None = None,
    engineer_overrides: dict[str, Any] | None = None,
    retrain_cadence_days: int = 7,
    use_robust_risk: bool = False,
    risk_level: float = 0.75,
    db_path: Path | None = None,
    raw_df: pd.DataFrame | None = None,
    progress_cb: Callable[[int, int, dict[str, Any]], None] | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run paired rolling-origin closed-loop simulation: Adaptive Learning vs Fixed Phase 1 Baseline."""
    t_start = time.perf_counter()
    exp_id = new_id("EXP")
    started_utc = utc_now()

    label, raw_hourly = load_plant_series(plant, raw_df=raw_df)
    unique_days = sorted(raw_hourly["timestamp"].dt.normalize().unique())
    if len(unique_days) < warmup_days + days:
        max_days = max(len(unique_days) - warmup_days, 1)
        raise ValueError(
            f"Plant '{plant}' has {len(unique_days)} days; need warmup ({warmup_days}) + days ({days}). "
            f"Max days with warmup={warmup_days} is {max_days}."
        )

    sim_days = unique_days[warmup_days : warmup_days + days]
    first_sim_day = pd.Timestamp(sim_days[0])
    limits, shut_col, warm_cap = _derive_warmup_limits_and_calendar(raw_hourly, first_sim_day)

    # Cap outliers strictly using warm-up threshold (zero future leakage, GR-6)
    ds_all = raw_hourly.copy()
    ds_all[C.TARGET_COL] = ds_all[C.TARGET_COL].clip(upper=warm_cap)
    ds_all["planned_shutdown"] = shut_col.values
    for k, v in limits.items():
        ds_all[k] = v

    # Pre-build strictly >=24h-lagged features on the full timeline (verified leak-free by T-3)
    feat_all = F.features(ds_all)

    # Isolated simulation SQLite DB (Q4e)
    out_dir = C.OUT_DIR / "experiments" / "sim_runs"
    if db_path is None:
        out_dir.mkdir(parents=True, exist_ok=True)
        db_path = out_dir / f"sim_{plant}_d{days}_s{seed}_{exp_id}.db"
    connect_fn = make_isolated_connect(db_path)

    engineer = SimulatedEngineer.from_config(profile_name=profile_name, overrides=engineer_overrides)

    # Instantiate learning agents backed by the isolated DB
    fc_agent = ForecastingAgent(connect_fn=connect_fn)
    pref_agent = PreferenceLearningAgent(connect_fn=connect_fn)
    opt_agent = OptimizationAgent(connect_fn=connect_fn)
    acc_agent = AccountabilityAgent(connect_fn=connect_fn)
    safety_agent = SafetyAgent(connect_fn=connect_fn)
    bus = InMemoryMessageBus(persist=True, connect_fn=connect_fn)

    # Configure retrain cadence on ForecastingAgent v1 policy
    fc_pol = fc_agent.refresh_policy()
    if int(fc_pol.params.get("retrain_cadence_days", 7)) != int(retrain_cadence_days):
        fc_agent.policy_store.commit_update(
            fc_agent.name,
            {**fc_pol.params, "retrain_cadence_days": int(retrain_cadence_days)},
            {"reason": "simulation_config_cadence", "retrain_cadence_days": int(retrain_cadence_days)},
            default_params=fc_agent.default_policy_params(),
        )
        fc_agent._cached_policy = None

    # Warm-up baseline XGBoost & fixed 80% holdout interval (Phase 1 fixed baseline)
    base_model = None
    base_q_lo, base_q_hi = -0.20, 0.20
    warm_feat = feat_all[feat_all["timestamp"] < first_sim_day].dropna(subset=[C.TARGET_COL])
    hold_start = first_sim_day - pd.Timedelta(days=F.HOLDOUT_DAYS)
    tr_ho = warm_feat[warm_feat["timestamp"] < hold_start]
    ho = warm_feat[warm_feat["timestamp"] >= hold_start]
    if len(tr_ho) >= 24 * 14 and len(ho) >= 24 * 3:
        m_ho = FA._xgb({**C.XGB_BASE, "n_estimators": 200}, log_target=True).fit(
            tr_ho[F.FEATURES].values, tr_ho[C.TARGET_COL].values
        )
        p_ho = np.clip(m_ho.predict(ho[F.FEATURES].values), 0.0, None)
        ratio = np.log1p(ho[C.TARGET_COL].values) - np.log1p(p_ho)
        base_q_lo, base_q_hi = [float(q) for q in np.quantile(ratio, [0.10, 0.90])]

    model_cache: dict[str, Any] = {}
    warm_mean = float(ds_all.loc[ds_all["timestamp"] < first_sim_day, C.TARGET_COL].mean())
    base_cfg_template = S.default_config(np.full(24, warm_mean), limits)

    daily_rows: list[dict[str, Any]] = []
    cum_regret_adapt = 0.0
    cum_regret_base = 0.0
    drift_dates: list[str] = []

    for idx, day_ts in enumerate(sim_days):
        day = pd.Timestamp(day_ts)
        day_str = str(day.date())
        is_weekend = bool(day.dayofweek >= 5)
        day_rng = np.random.default_rng(int(seed) * 100_003 + idx)
        u_draw = float(day_rng.random())

        # Strictly slice history < day (zero leakage, GR-6)
        day_rows = ds_all[ds_all["timestamp"].dt.normalize() == day]
        actual_D = day_rows[C.TARGET_COL].values.astype(float)
        price_D = day_rows["electricity_price_usd_kwh"].values.astype(float)
        carbon_D = day_rows["carbon_intensity_gco2_kwh"].values.astype(float)
        shutdown_D = bool(day_rows["planned_shutdown"].max())

        # Build a clean day frame with actual masked out (NaN) during decision time!
        ds_hist = ds_all[ds_all["timestamp"] < day].copy()
        day_masked = day_rows.copy()
        day_masked[C.TARGET_COL] = np.nan
        ext_day = pd.concat([ds_hist, day_masked], ignore_index=True)
        feat_day = feat_all[feat_all["timestamp"] <= day_rows["timestamp"].max()].copy()
        feat_day.loc[feat_day["timestamp"].dt.normalize() == day, C.TARGET_COL] = np.nan

        # =====================================================================
        # A. FIXED PHASE 1 BASELINE (same day, same cadence, no learning)
        # =====================================================================
        if base_model is None or (idx % max(int(retrain_cadence_days), 1) == 0):
            hist_f = feat_day[feat_day["timestamp"] < day].dropna(subset=[C.TARGET_COL])
            base_model = FA._xgb({**C.XGB_BASE, "n_estimators": 200}, log_target=True).fit(
                hist_f[F.FEATURES].values, hist_f[C.TARGET_COL].values
            )
        target_f = feat_day[feat_day["timestamp"].dt.normalize() == day]
        base_pred = np.clip(base_model.predict(target_f[F.FEATURES].values), 0.0, None)
        base_lo = np.clip(np.expm1(np.log1p(base_pred) + base_q_lo), 0.0, None)
        base_hi = np.expm1(np.log1p(base_pred) + base_q_hi)
        base_wape = _day_wape(actual_D, base_pred)
        base_mae = float(np.mean(np.abs(actual_D - base_pred)))
        base_cov80 = float(np.mean((actual_D >= base_lo) & (actual_D <= base_hi)) * 100.0)

        base_cfg = S.FacilityConfig.from_dict({**base_cfg_template.to_dict(), "mode": "balanced", "flexible_pct": 20.0})
        base_sol = _solve_fast(base_cfg, base_pred, price_D, carbon_D, actual_D)
        base_prom_usd = float(base_sol["accounting"]["cost_savings_usd"]) if base_sol["accounting"] else 0.0
        base_prom_pct = float(base_sol["accounting"]["cost_savings_pct"]) if base_sol["accounting"] else 0.0
        base_real_usd = (
            float(base_sol["measured"]["real"]["cost_savings_usd"])
            if base_sol["measured"]
            else 0.0
        )
        base_real_co2 = (
            float(base_sol["measured"]["real"]["co2_avoided_kg"])
            if base_sol["measured"]
            else 0.0
        )
        base_peak_shift = (
            float(
                np.max(np.abs(base_sol["result"]["x"] - base_sol["signals"]["X0"]))
                / max(float(base_sol["signals"]["X0"].max()), 1e-6)
                * 100.0
            )
            if base_sol["status"] == "OPTIMAL"
            else 0.0
        )
        base_fb = engineer.evaluate(
            flexible_pct=base_cfg.flexible_pct,
            mode=base_cfg.mode,
            is_weekend=is_weekend,
            peak_shift_pct=base_peak_shift,
            promised_saving_pct=base_prom_pct,
            uniform_draw=u_draw,
        )

        # =====================================================================
        # B. ADAPTIVE MULTI-AGENT SYSTEM (Forecasting 6.3 + Preference 7.4 + Accountability 6.5)
        # =====================================================================
        run_id = f"SIM-{exp_id}-{idx + 1:03d}"
        req = P.Request(
            raw=pd.DataFrame(),
            mapping={"time_col": "timestamp", "load_col": "load_kwh", "unit": "kWh"},
            dataset_name=plant,
            forecast_day=day_str,
            shutdown=shutdown_D,
            source="simulator",
            enable_extended_agents=True,
        )
        ctx: dict[str, Any] = {
            "req": req,
            "run_id": run_id,
            "ds": ds_hist,
            "day": day,
            "shutdown": shutdown_D,
            "ext": ext_day,
            "features": feat_day,
            "adaptive_forecast": True,
            "is_simulation": True,
            "model_cache": model_cache,
            "round": 1,
        }

        # 1. Forecasting Agent (5-expert Hedge ensemble + conformal + drift)
        fc_res, _ = fc_agent.execute_step(bus=bus, ctx=ctx)
        fc_df = ctx["fc"]["forecast"]
        adapt_pred = fc_df["forecast_kwh"].values.astype(float)
        adapt_lo80 = fc_df["lower_kwh"].values.astype(float)
        adapt_hi80 = fc_df["upper_kwh"].values.astype(float)
        adapt_lo95 = fc_df["lower_95_kwh"].values.astype(float)
        adapt_hi95 = fc_df["upper_95_kwh"].values.astype(float)
        adapt_wape = _day_wape(actual_D, adapt_pred)
        adapt_mae = float(np.mean(np.abs(actual_D - adapt_pred)))
        adapt_cov80 = float(np.mean((actual_D >= adapt_lo80) & (actual_D <= adapt_hi80)) * 100.0)
        adapt_cov95 = float(np.mean((actual_D >= adapt_lo95) & (actual_D <= adapt_hi95)) * 100.0)

        # 2. Preference Learning Agent (LinUCB contextual bandit)
        pref_res, _ = pref_agent.execute_step(bus=bus, ctx=ctx)
        prop = ctx["preference_proposal"]
        adapt_cfg = S.FacilityConfig.from_dict(
            {
                **base_cfg_template.to_dict(),
                "mode": prop["mode"],
                "cost_weight": prop["cost_weight"],
                "flexible_pct": prop["flexible_pct"],
                "energy_tolerance_pct": prop["energy_tolerance_pct"],
            }
        )
        req.config = adapt_cfg.to_dict()

        # 3. Optimization (+ optional Risk Agent 7.2 conformal robust plan) + Deterministic Safety + Accountability
        ctx.update(cfg=adapt_cfg, price=price_D, carbon=carbon_D, load=adapt_pred, limits=limits)
        if use_robust_risk:
            sc_day = generate_scenarios(
                adapt_pred, adapt_lo80, adapt_hi80, price_D, carbon_D, lo95=adapt_lo95, hi95=adapt_hi95, n_scenarios=12, seed=int(seed) + idx
            )
            r_rob = solve_robust(adapt_cfg, adapt_pred, price_D, carbon_D, sc_day, risk_level=risk_level)
            s_nom_a = S.day_signals(adapt_cfg, adapt_pred, price_D, carbon_D)
            if r_rob["status"] == "OPTIMAL":
                ck_a = S.safety_check(adapt_cfg, s_nom_a, r_rob)
                passed_a = bool((ck_a[ck_a.status != "N/A"].status == "PASS").all())
                if passed_a:
                    acc_a = S.account(r_rob["x"], s_nom_a["X0"], s_nom_a["p"], s_nom_a["c"])
                    meas_a = S.apply_to_actual(adapt_cfg, s_nom_a, r_rob, actual_D, price_D, carbon_D)
                    adapt_sol = {
                        "status": "OPTIMAL",
                        "signals": s_nom_a,
                        "result": r_rob,
                        "checks": ck_a,
                        "accounting": acc_a,
                        "measured": meas_a,
                        "limits_ok": bool(meas_a["limits_ok"]) if meas_a else False,
                    }
                else:
                    adapt_sol = {"status": "BLOCKED", "signals": s_nom_a, "result": r_rob, "checks": ck_a, "accounting": None, "measured": None, "limits_ok": False}
            else:
                adapt_sol = {"status": "BLOCKED", "signals": s_nom_a, "result": r_rob, "checks": S.blocked_report(adapt_cfg, r_rob.get("reasons") or []), "accounting": None, "measured": None, "limits_ok": False}
        else:
            adapt_sol = _solve_fast(adapt_cfg, adapt_pred, price_D, carbon_D, actual_D)
        ctx.update(signals=adapt_sol["signals"], result=adapt_sol["result"])

        # Execute Safety & Accountability through BaseAgent so episodes + messages persist
        saf_res, _ = safety_agent.execute_step(bus=bus, ctx=ctx)
        if saf_res.status == "SUCCESS":
            acc_res, _ = acc_agent.execute_step(bus=bus, ctx=ctx)
            acc = ctx["accounting"]
            cal = ctx["calibrated_promise"]
            adapt_raw_prom_usd = float(acc["cost_savings_usd"])
            adapt_cal_prom_usd = float(cal["calibrated_usd"])
            adapt_prom_pct = float(acc["cost_savings_pct"])
            adapt_baseline_cost = float(acc["baseline_cost_usd"])
            adapt_real_usd = (
                float(adapt_sol["measured"]["real"]["cost_savings_usd"])
                if adapt_sol["measured"]
                else 0.0
            )
            adapt_real_pct = (
                float(adapt_sol["measured"]["real"]["cost_savings_pct"])
                if adapt_sol["measured"]
                else 0.0
            )
            adapt_real_co2 = (
                float(adapt_sol["measured"]["real"]["co2_avoided_kg"])
                if adapt_sol["measured"]
                else 0.0
            )
            adapt_peak_shift = float(
                np.max(np.abs(adapt_sol["result"]["x"] - adapt_sol["signals"]["X0"]))
                / max(float(adapt_sol["signals"]["X0"].max()), 1e-6)
                * 100.0
            )
            adapt_fb = engineer.evaluate(
                flexible_pct=adapt_cfg.flexible_pct,
                mode=adapt_cfg.mode,
                is_weekend=is_weekend,
                peak_shift_pct=adapt_peak_shift,
                promised_saving_pct=adapt_prom_pct,
                uniform_draw=u_draw,
            )
            run_status = "COMPLETED"
        else:
            adapt_raw_prom_usd = 0.0
            adapt_cal_prom_usd = 0.0
            adapt_prom_pct = 0.0
            adapt_baseline_cost = float(actual_D @ price_D)
            adapt_real_usd = 0.0
            adapt_real_pct = 0.0
            adapt_real_co2 = 0.0
            adapt_peak_shift = 0.0
            adapt_fb = {
                "approved": False,
                "decision": "REJECTED",
                "clean_prob": 0.0,
                "effective_prob": 0.0,
                "reason": "Blocked by deterministic safety gate.",
                "simulated": True,
            }
            run_status = "BLOCKED"

        # Persist run, outcome, and simulated engineer feedback into isolated DB
        _save_sim_run(
            connect_fn,
            {
                "run_id": run_id,
                "created_utc": utc_now(),
                "source": "simulator",
                "dataset_name": plant,
                "forecast_date": day_str,
                "status": run_status,
                "status_detail": f"Simulated day {idx + 1}/{days}",
                "model_version": ctx["fc"]["model_version"],
                "approval_status": adapt_fb["decision"] if run_status == "COMPLETED" else "NOT_RELEASED",
                "approval_note": adapt_fb["reason"],
                "reviewer": f"SIMULATED:{engineer.profile_name}",
                "reviewed_utc": utc_now(),
                "payload": {
                    "arm": prop["arm_name"],
                    "weights": fc_res.data["weights"],
                    "calibrated_promise": ctx.get("calibrated_promise"),
                },
            },
        )
        record_outcome(
            run_id=run_id,
            forecast_date=day_str,
            actual_load=actual_D.tolist(),
            realised_cost=float(adapt_sol["measured"]["real"]["optimized_cost_usd"]) if adapt_sol["measured"] else None,
            realised_co2=float(adapt_sol["measured"]["real"]["optimized_co2_kg"]) if adapt_sol["measured"] else None,
            corrections={"limits_ok": adapt_sol["limits_ok"]},
            source="simulated",
            connect_fn=connect_fn,
        )
        record_feedback(
            run_id=run_id,
            reviewer=f"SIMULATED:{engineer.profile_name}",
            decision=adapt_fb["decision"],
            reason=adapt_fb["reason"],
            settings=adapt_cfg.to_dict(),
            simulated=True,
            connect_fn=connect_fn,
        )

        # Delayed reward scoring + learning step on all 3 learning agents (AG-1.2, AG-1.3)
        outcome_bundle = {
            "source": "simulated",
            "actual_load": actual_D.tolist(),
            "realised_cost_savings_usd": adapt_real_usd,
            "realised_cost_savings_pct": adapt_real_pct,
            "realised_co2_avoided_kg": adapt_real_co2,
            "baseline_cost_usd": adapt_baseline_cost,
            "approved": adapt_fb["approved"],
            "feedback_decision": adapt_fb["decision"],
            "rejected": not adapt_fb["approved"],
            "blocked": run_status == "BLOCKED",
        }
        learning_agents = [fc_agent, acc_agent, pref_agent]
        scored = score_run_episodes(run_id, outcome_bundle, learning_agents + [opt_agent, safety_agent], connect_fn=connect_fn)
        rew_by_agent = {}
        with connect_fn() as con:
            for rec in scored:
                r_ag = con.execute("SELECT agent FROM agent_episodes WHERE episode_id=?", (rec.episode_id,)).fetchone()
                if r_ag:
                    rew_by_agent[r_ag["agent"]] = rec.reward

        # Learn strictly from episodes up to and including day D (available before day D+1)
        run_learning_cycle(learning_agents, before_date=None, limit=500)

        fc_pol_after = fc_agent.refresh_policy()
        acc_pol_after = acc_agent.refresh_policy()
        pref_pol_after = pref_agent.refresh_policy()
        drift_today = bool(fc_pol_after.params.get("drift_detected", False))
        if drift_today:
            drift_dates.append(day_str)

        oracle_p = engineer.oracle_best_prob(is_weekend)
        inst_regret_adapt = max(0.0, oracle_p - adapt_fb["effective_prob"])
        inst_regret_base = max(0.0, oracle_p - base_fb["effective_prob"])
        cum_regret_adapt += inst_regret_adapt
        cum_regret_base += inst_regret_base

        row = {
            "day_index": idx + 1,
            "date": day_str,
            "is_weekend": int(is_weekend),
            # Forecasting metrics (Adaptive vs Fixed Phase 1 Baseline)
            "adapt_wape_pct": round(adapt_wape, 4),
            "base_wape_pct": round(base_wape, 4),
            "adapt_mae_kwh": round(adapt_mae, 4),
            "base_mae_kwh": round(base_mae, 4),
            "adapt_cov80_pct": round(adapt_cov80, 2),
            "base_cov80_pct": round(base_cov80, 2),
            "adapt_cov95_pct": round(adapt_cov95, 2),
            "retrained": int(bool(fc_res.data.get("retrained", False))),
            "drift_detected": int(drift_today),
            "weights": dict(fc_pol_after.params.get("weights", {})),
            # Accountability metrics
            "adapt_raw_promised_usd": round(adapt_raw_prom_usd, 4),
            "adapt_calibrated_promised_usd": round(adapt_cal_prom_usd, 4),
            "adapt_realised_usd": round(adapt_real_usd, 4),
            "adapt_raw_promise_err_usd": round(abs(adapt_real_usd - adapt_raw_prom_usd), 4),
            "adapt_cal_promise_err_usd": round(abs(adapt_real_usd - adapt_cal_prom_usd), 4),
            "base_promised_usd": round(base_prom_usd, 4),
            "base_realised_usd": round(base_real_usd, 4),
            "base_promise_err_usd": round(abs(base_real_usd - base_prom_usd), 4),
            "adapt_trust_factor": float(acc_pol_after.params.get("trust_factor", 1.0)),
            # Preference & Realised Savings metrics
            "chosen_arm": prop["arm_name"],
            "exploratory": int(bool(prop["exploratory"])),
            "predicted_approval_prob": float(prop["predicted_approval_prob"]),
            "adapt_approved": int(bool(adapt_fb["approved"])),
            "base_approved": int(bool(base_fb["approved"])),
            "adapt_approved_saving_usd": round(adapt_real_usd if adapt_fb["approved"] else 0.0, 4),
            "base_approved_saving_usd": round(base_real_usd if base_fb["approved"] else 0.0, 4),
            "adapt_realised_co2_kg": round(adapt_real_co2, 4),
            "base_realised_co2_kg": round(base_real_co2, 4),
            "adapt_limits_ok": int(bool(adapt_sol["limits_ok"])),
            "base_limits_ok": int(bool(base_sol["limits_ok"])),
            "inst_regret_adapt": round(inst_regret_adapt, 4),
            "cum_regret_adapt": round(cum_regret_adapt, 4),
            "cum_regret_base": round(cum_regret_base, 4),
            # Delayed rewards & policy versions
            "reward_forecasting": rew_by_agent.get(fc_agent.name),
            "reward_accountability": rew_by_agent.get(acc_agent.name),
            "reward_preference": rew_by_agent.get(pref_agent.name),
            "fc_policy_version": fc_pol_after.version,
            "acc_policy_version": acc_pol_after.version,
            "pref_policy_version": pref_pol_after.version,
        }
        daily_rows.append(row)
        if progress_cb is not None:
            progress_cb(idx + 1, days, row)

    elapsed_s = round(time.perf_counter() - t_start, 3)
    df = pd.DataFrame(daily_rows)
    half = max(days // 2, 1)

    summary = {
        "exp_id": exp_id,
        "plant": plant,
        "plant_label": label,
        "days": int(days),
        "warmup_days": int(warmup_days),
        "seed": int(seed),
        "retrain_cadence_days": int(retrain_cadence_days),
        "engineer_profile": engineer.to_dict(),
        "runtime_seconds": elapsed_s,
        "db_path": str(db_path),
        "adaptive": {
            "mean_wape_pct": round(float(df["adapt_wape_pct"].mean()), 3),
            "mean_mae_kwh": round(float(df["adapt_mae_kwh"].mean()), 3),
            "cov80_pct": round(float(df["adapt_cov80_pct"].mean()), 2),
            "cov80_err_pts": round(abs(float(df["adapt_cov80_pct"].mean()) - 80.0), 2),
            "cov95_pct": round(float(df["adapt_cov95_pct"].mean()), 2),
            "cov95_err_pts": round(abs(float(df["adapt_cov95_pct"].mean()) - 95.0), 2),
            "retrain_count": int(df["retrained"].sum()),
            "drift_events": int(df["drift_detected"].sum()),
            "drift_dates": drift_dates,
            "raw_promise_mae_usd": round(float(df["adapt_raw_promise_err_usd"].mean()), 3),
            "calibrated_promise_mae_usd": round(float(df["adapt_cal_promise_err_usd"].mean()), 3),
            "mean_realised_saving_usd": round(float(df["adapt_realised_usd"].mean()), 3),
            "mean_approved_saving_usd": round(float(df["adapt_approved_saving_usd"].mean()), 3),
            "total_approved_saving_usd": round(float(df["adapt_approved_saving_usd"].sum()), 2),
            "mean_realised_co2_kg": round(float(df["adapt_realised_co2_kg"].mean()), 3),
            "limits_ok_pct": round(float(df["adapt_limits_ok"].mean() * 100.0), 2),
            "approval_rate_pct": round(float(df["adapt_approved"].mean() * 100.0), 2),
            "approval_first_half_pct": round(float(df["adapt_approved"].iloc[:half].mean() * 100.0), 2),
            "approval_second_half_pct": round(float(df["adapt_approved"].iloc[half:].mean() * 100.0), 2),
            "cumulative_regret": round(float(cum_regret_adapt), 3),
            "final_weights": fc_agent.refresh_policy().params.get("weights", {}),
            "final_trust_factor": float(acc_agent.refresh_policy().params.get("trust_factor", 1.0)),
            "final_policy_versions": {
                "Forecasting Agent": fc_agent.refresh_policy().version,
                "Accountability Agent": acc_agent.refresh_policy().version,
                "Preference Learning Agent": pref_agent.refresh_policy().version,
            },
        },
        "baseline": {
            "mean_wape_pct": round(float(df["base_wape_pct"].mean()), 3),
            "mean_mae_kwh": round(float(df["base_mae_kwh"].mean()), 3),
            "cov80_pct": round(float(df["base_cov80_pct"].mean()), 2),
            "cov80_err_pts": round(abs(float(df["base_cov80_pct"].mean()) - 80.0), 2),
            "promise_mae_usd": round(float(df["base_promise_err_usd"].mean()), 3),
            "mean_realised_saving_usd": round(float(df["base_realised_usd"].mean()), 3),
            "mean_approved_saving_usd": round(float(df["base_approved_saving_usd"].mean()), 3),
            "total_approved_saving_usd": round(float(df["base_approved_saving_usd"].sum()), 2),
            "mean_realised_co2_kg": round(float(df["base_realised_co2_kg"].mean()), 3),
            "limits_ok_pct": round(float(df["base_limits_ok"].mean() * 100.0), 2),
            "approval_rate_pct": round(float(df["base_approved"].mean() * 100.0), 2),
            "approval_first_half_pct": round(float(df["base_approved"].iloc[:half].mean() * 100.0), 2),
            "approval_second_half_pct": round(float(df["base_approved"].iloc[half:].mean() * 100.0), 2),
            "cumulative_regret": round(float(cum_regret_base), 3),
        },
    }

    results_path = None
    if save_artifacts:
        out_dir.mkdir(parents=True, exist_ok=True)
        res_file = out_dir / f"sim_{plant}_d{days}_s{seed}_{exp_id}.json"
        res_file.write_text(json.dumps({"summary": summary, "daily": daily_rows}, indent=2), encoding="utf-8")
        results_path = str(res_file)

    finished_utc = utc_now()
    with connect_fn() as con:
        con.execute(
            "INSERT OR REPLACE INTO experiments "
            "(exp_id, name, config_json, seed, started_utc, finished_utc, results_path) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                exp_id,
                f"sim_{plant}_{days}d",
                store._j(
                    {
                        "plant": plant,
                        "days": days,
                        "warmup_days": warmup_days,
                        "seed": seed,
                        "retrain_cadence_days": retrain_cadence_days,
                        "engineer_profile": engineer.to_dict(),
                    }
                ),
                int(seed),
                started_utc,
                finished_utc,
                results_path,
            ),
        )

    return {"summary": summary, "daily": df, "results_path": results_path}


def format_summary_table(summary: dict[str, Any]) -> str:
    """Format a concise, honest CLI summary comparing Adaptive Agents vs Fixed Phase 1 Baseline."""
    a, b = summary["adaptive"], summary["baseline"]
    eng = summary["engineer_profile"]
    b_half = f"{b['approval_first_half_pct']:.0f}->{b['approval_second_half_pct']:.0f}%"
    a_half = f"{a['approval_first_half_pct']:.0f}->{a['approval_second_half_pct']:.0f}%"
    cov_raw = f"{a['cov80_pct']:.1f}% / {a['cov95_pct']:.1f}%"
    lines = [
        f"Closed-Loop Simulation · {summary['plant_label']} · {summary['days']} days (warmup {summary['warmup_days']}d) · seed={summary['seed']}",
        f"Simulated Engineer [SIMULATED]: {eng['label']} (noise={eng['noise_rate']:.0%}) · runtime={summary['runtime_seconds']:.2f}s",
        f"Retrain policy: every {summary['retrain_cadence_days']}d + immediate drift retrain (retrains={a['retrain_count']}, drifts={a['drift_events']})",
        "-" * 82,
        f"{'Metric':<34} {'Fixed Phase 1':>15} {'Adaptive Agents':>16} {'Delta':>13}",
        "-" * 82,
        f"{'Forecast WAPE (%) [lower better]':<34} {b['mean_wape_pct']:>14.2f}% {a['mean_wape_pct']:>15.2f}% {a['mean_wape_pct'] - b['mean_wape_pct']:>+12.2f}%",
        f"{'80% Coverage |cov - 80| [low]':<34} {b['cov80_err_pts']:>11.1f} pts {a['cov80_err_pts']:>12.1f} pts {a['cov80_err_pts'] - b['cov80_err_pts']:>+9.1f} pts",
        f"{'  (raw 80% / 95% coverage %)':<34} {b['cov80_pct']:>14.1f}% {cov_raw:>16} {'':>13}",
        f"{'Promise Error MAE ($/day) [low]':<34} {b['promise_mae_usd']:>15.2f} {a['calibrated_promise_mae_usd']:>16.2f} {a['calibrated_promise_mae_usd'] - b['promise_mae_usd']:>+13.2f}",
        f"{'  (Adaptive raw promise MAE $)':<34} {'':>15} {a['raw_promise_mae_usd']:>16.2f} {a['calibrated_promise_mae_usd'] - a['raw_promise_mae_usd']:>+13.2f}",
        f"{'Realised Saving, all days ($/d)':<34} {b['mean_realised_saving_usd']:>15.2f} {a['mean_realised_saving_usd']:>16.2f} {a['mean_realised_saving_usd'] - b['mean_realised_saving_usd']:>+13.2f}",
        f"{'Approved Saving ($/day) [high]':<34} {b['mean_approved_saving_usd']:>15.2f} {a['mean_approved_saving_usd']:>16.2f} {a['mean_approved_saving_usd'] - b['mean_approved_saving_usd']:>+13.2f}",
        f"{'Limits Held on Real Day (%)':<34} {b['limits_ok_pct']:>14.1f}% {a['limits_ok_pct']:>15.1f}% {a['limits_ok_pct'] - b['limits_ok_pct']:>+12.1f}%",
        f"{'Simulated Approval Rate (%)':<34} {b['approval_rate_pct']:>14.1f}% {a['approval_rate_pct']:>15.1f}% {a['approval_rate_pct'] - b['approval_rate_pct']:>+12.1f}%",
        f"{'  1st half -> 2nd half (%)':<34} {b_half:>15} {a_half:>16} {'':>13}",
        f"{'Cumulative Regret [lower better]':<34} {b['cumulative_regret']:>15.2f} {a['cumulative_regret']:>16.2f} {a['cumulative_regret'] - b['cumulative_regret']:>+13.2f}",
        "-" * 82,
        f"Policy versions: {a['final_policy_versions']}",
        f"Final ensemble weights: {a['final_weights']}",
        f"Isolated DB: {summary['db_path']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run closed-loop rolling simulation comparing Adaptive Learning Agents vs Fixed Phase 1 Baseline."
    )
    parser.add_argument("--plant", default="steel", choices=sorted(PLANTS), help="Sample plant dataset slug")
    parser.add_argument("--days", type=int, default=30, help="Number of historical days to simulate")
    parser.add_argument("--warmup", type=int, default=60, help="Warm-up days before simulation begins")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible simulated feedback")
    parser.add_argument("--profile", default=None, help="Simulated engineer profile from sim_engineer_config.json")
    parser.add_argument("--retrain-cadence", type=int, default=7, help="Scheduled retrain interval in days (Q3)")
    parser.add_argument("--no-save", action="store_true", help="Skip writing JSON summary artifact")
    args = parser.parse_args(argv)

    res = run_simulation(
        plant=args.plant,
        days=args.days,
        warmup_days=args.warmup,
        seed=args.seed,
        profile_name=args.profile,
        retrain_cadence_days=args.retrain_cadence,
        save_artifacts=not args.no_save,
    )
    print(format_summary_table(res["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

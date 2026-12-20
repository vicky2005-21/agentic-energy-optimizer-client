"""Reinforcement-Learning Scheduling Agent — tabular Q-learning + QP safety projection (Sec 7.5).

Research comparison agent (NOT the main planner; see Sec 17):
- Gymnasium-style 24-hour environment (`EnergyShiftEnv`):
  state = (hour_block, energy_budget_bucket, signal_rank_bucket, load_bucket)
  action = discrete hourly shift fraction in {-1.0, -0.5, 0.0, +0.5, +1.0} * flexible_pct
  reward = -(normalized cost + carbon) - constraint violation penalties
- Tabular Q-learning trained strictly on historical days (< D, GR-6) with fixed seed (GR-5).
- Safety guarantee (GR-2): every raw RL schedule is projected onto the exact feasible
  polytope via a small CVXPY QP (`min ||y - y_rl||_2^2`) and independently verified by
  deterministic `scheduler.safety_check()` — an unchecked RL schedule is NEVER released.
- Includes `solve_rule_of_thumb()` and `benchmark_schedulers()` comparing LP/MILP vs
  Raw RL vs RL+QP Projection vs Rule of Thumb on the same test days including runtime.
"""
from __future__ import annotations

import time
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
)
from src.product import scheduler as S

ACTIONS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=float)
N_ACTIONS = len(ACTIONS)


class EnergyShiftEnv:
    """Gymnasium-style 24-hour industrial load-shifting environment (pure NumPy, GR-8)."""

    def __init__(
        self,
        cfg: S.FacilityConfig,
        load: np.ndarray,
        price: np.ndarray,
        carbon: np.ndarray,
    ) -> None:
        self.cfg = cfg
        self.s = S.day_signals(cfg, load, price, carbon)
        self.N = self.s["N"]
        self.B0 = self.s["B0"]
        self.p = self.s["p"]
        self.c = self.s["c"]
        self.X0 = self.s["X0"]
        self.f = float(cfg.flexible_pct) / 100.0
        self.tol = float(cfg.energy_tolerance_pct) / 100.0
        self.a_w, self.w_w = cfg.weights()
        self.p_ref = max(float(self.X0.sum() * np.mean(np.abs(self.p))), 1e-6)
        self.c_ref = max(float(self.c @ self.X0), 1e-6)

        # Combined hourly signal rank (0=cheap/clean, 1=mid, 2=expensive/dirty)
        p_norm = (self.p - self.p.min()) / max(float(self.p.max() - self.p.min()), 1e-6)
        c_norm = (self.c - self.c.min()) / max(float(self.c.max() - self.c.min()), 1e-6)
        comb = self.a_w * p_norm + self.w_w * c_norm
        q33, q66 = np.quantile(comb, [0.33, 0.67])
        self.signal_rank = np.where(comb <= q33, 0, np.where(comb <= q66, 1, 2))

        self.hour = 0
        self.cum_delta = 0.0
        self.prev_x = float(self.X0[0])
        self.y_traj = np.zeros(24, dtype=float)

    def _state(self) -> tuple[int, int, int, int]:
        h = min(self.hour, 23)
        h_blk = h // 4  # 0..5
        tot_n = max(float(self.N.sum()), 1e-6)
        rel_bal = self.cum_delta / tot_n
        bal_b = 0 if rel_bal < -0.01 else (2 if rel_bal > 0.01 else 1)
        sig_b = int(self.signal_rank[h])
        cap = min(self.cfg.max_load_kwh, self.cfg.peak_cap_kwh)
        load_b = 0 if self.X0[h] < self.cfg.min_load_kwh * 1.2 else (2 if self.X0[h] > cap * 0.85 else 1)
        return (h_blk, bal_b, sig_b, load_b)

    def reset(self) -> tuple[int, int, int, int]:
        self.hour = 0
        self.cum_delta = 0.0
        self.prev_x = float(self.X0[0])
        self.y_traj = np.zeros(24, dtype=float)
        return self._state()

    def step(self, action_idx: int) -> tuple[tuple[int, int, int, int], float, bool, dict[str, Any]]:
        h = self.hour
        act = float(ACTIONS[int(action_idx)])
        y_h = max(0.0, float(self.N[h]) * (1.0 + act * self.f))
        if h in self.cfg.unavailable_hours:
            y_h = min(y_h, float(self.N[h]))
        x_h = y_h + float(self.B0[h])
        self.y_traj[h] = y_h
        self.cum_delta += y_h - float(self.N[h])

        # Normalized cost + carbon objective
        obj = self.a_w * (float(self.p[h]) * x_h) / self.p_ref + self.w_w * (float(self.c[h]) * x_h) / self.c_ref
        # Soft constraint violation penalties during RL training
        pen = 0.0
        cap = min(self.cfg.max_load_kwh, self.cfg.peak_cap_kwh)
        if x_h > cap:
            pen += 2.0 * (x_h - cap) / max(cap, 1.0)
        if x_h < self.cfg.min_load_kwh:
            pen += 2.0 * (self.cfg.min_load_kwh - x_h) / max(self.cfg.min_load_kwh, 1.0)
        if h > 0 and abs(x_h - self.prev_x) > self.cfg.ramp_kwh:
            pen += 1.5 * (abs(x_h - self.prev_x) - self.cfg.ramp_kwh) / max(self.cfg.ramp_kwh, 1.0)

        self.prev_x = x_h
        self.hour += 1
        done = self.hour >= 24

        if done:
            tot_n = max(float(self.N.sum()), 1e-6)
            dev = abs(float(self.y_traj.sum()) - tot_n) / tot_n
            if dev > self.tol:
                pen += 4.0 * (dev - self.tol)

        reward = -obj - pen
        return self._state(), float(reward), done, {"y_h": y_h, "x_h": x_h}


def train_tabular_q(
    training_days: list[tuple[S.FacilityConfig, np.ndarray, np.ndarray, np.ndarray]],
    n_episodes: int = 120,
    alpha: float = 0.20,
    gamma: float = 0.95,
    seed: int = 42,
    initial_q: dict[str, list[float]] | None = None,
) -> dict[str, list[float]]:
    """Train tabular Q-values over historical days (strictly < D, GR-6) with deterministic seed."""
    rng = np.random.default_rng(int(seed))
    q_table: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=float).copy() for k, v in (initial_q or {}).items()
    }
    if not training_days:
        return {k: v.tolist() for k, v in q_table.items()}

    for ep in range(max(int(n_episodes), 1)):
        cfg, load, price, carbon = training_days[ep % len(training_days)]
        env = EnergyShiftEnv(cfg, load, price, carbon)
        eps = max(0.05, 0.50 * (1.0 - ep / max(n_episodes, 1)))
        st = env.reset()
        done = False
        while not done:
            sk = ",".join(map(str, st))
            if sk not in q_table:
                q_table[sk] = np.zeros(N_ACTIONS, dtype=float)
            if rng.random() < eps:
                a_idx = int(rng.integers(0, N_ACTIONS))
            else:
                a_idx = int(np.argmax(q_table[sk]))
            nxt, r, done, _ = env.step(a_idx)
            nk = ",".join(map(str, nxt))
            if nk not in q_table:
                q_table[nk] = np.zeros(N_ACTIONS, dtype=float)
            td_target = r if done else (r + gamma * float(np.max(q_table[nk])))
            q_table[sk][a_idx] += alpha * (td_target - q_table[sk][a_idx])
            st = nxt

    return {k: [round(float(x), 6) for x in v] for k, v in q_table.items()}


def rollout_raw_rl(
    cfg: S.FacilityConfig,
    load: np.ndarray,
    price: np.ndarray,
    carbon: np.ndarray,
    q_table: dict[str, list[float]],
) -> dict[str, Any]:
    """Run greedy tabular Q policy to produce a raw (unprojected) 24-hour schedule."""
    t0 = time.perf_counter()
    env = EnergyShiftEnv(cfg, load, price, carbon)
    st = env.reset()
    done = False
    while not done:
        sk = ",".join(map(str, st))
        vals = q_table.get(sk)
        if vals is not None:
            a_idx = int(np.argmax(vals))
        else:
            # Sensible zero-knowledge fallback before state visited: shift out of rank-2 into rank-0
            a_idx = 4 if st[2] == 0 else (0 if st[2] == 2 else 2)
        st, _, done, _ = env.step(a_idx)
    ms = (time.perf_counter() - t0) * 1000.0
    b = np.asarray(env.B0, dtype=float)
    y = np.clip(env.y_traj, 0.0, None)
    return {
        "status": "OPTIMAL",
        "y": y,
        "b": b,
        "x": y + b,
        "batch_start": cfg.batch_usual_start if cfg.batch_enabled else None,
        "solve_ms": ms,
        "solver": "Tabular Q-Learning (raw)",
        "reasons": [],
    }


def project_to_feasible_set(
    cfg: S.FacilityConfig,
    s: dict[str, Any],
    raw_y: np.ndarray,
) -> dict[str, Any]:
    """Project an arbitrary RL non-batch schedule `raw_y` onto the exact feasible set via QP (GR-2).

    Then independently verify every hard limit with deterministic `S.safety_check()`.
    Never releases an unsafe plan.
    """
    t0 = time.perf_counter()
    issues = S.precheck(cfg)
    if issues:
        return {"status": "BLOCKED", "reasons": issues, "solve_ms": 0.0, "solver": "RL + QP projection"}

    N = s["N"]
    f, tol = cfg.flexible_pct / 100.0, cfg.energy_tolerance_pct / 100.0
    un = [h for h in cfg.unavailable_hours if 0 <= h < 24]

    # Try allowed batch starts ordered by combined cost/carbon score (fallback to usual start)
    # so QP projection succeeds whenever the feasible polytope is non-empty.
    if cfg.batch_enabled and cfg.batch_movable:
        starts = S.allowed_starts(cfg)
        if not starts:
            return {"status": "BLOCKED", "reasons": ["No valid batch start available."], "solve_ms": 0.0, "solver": "RL + QP projection"}
        a_w, w_w = cfg.weights()
        p_norm = s["p"] / max(float(np.mean(np.abs(s["p"]))), 1e-6)
        c_norm = s["c"] / max(float(np.mean(s["c"])), 1e-6)
        ordered_starts = sorted(
            starts,
            key=lambda k: float(np.sum(a_w * p_norm[k : k + cfg.batch_duration_h] + w_w * c_norm[k : k + cfg.batch_duration_h])),
        )
        # Ensure usual start is tried early if allowed
        candidates = [(k, S.batch_profile(cfg, k)) for k in ordered_starts]
    else:
        u_start = cfg.batch_usual_start if cfg.batch_enabled else None
        candidates = [(u_start, np.asarray(s["B0"], dtype=float))]

    raw_vec = np.asarray(raw_y, dtype=float)
    for best_start, b in candidates:
        if un and float(np.max(b[un])) > S.EPS:
            continue
        y = cp.Variable(24)
        x = y + b
        cons = [
            x >= cfg.min_load_kwh,
            x <= cfg.max_load_kwh,
            x <= cfg.peak_cap_kwh,
            x[1:] - x[:-1] <= cfg.ramp_kwh,
            x[:-1] - x[1:] <= cfg.ramp_kwh,
            y >= (1.0 - f) * N,
            y <= (1.0 + f) * N,
            cp.sum(y) <= (1.0 + tol) * N.sum(),
            cp.sum(y) >= (1.0 - tol) * N.sum(),
        ]
        if un:
            cons.append(y[un] <= N[un])

        prob = cp.Problem(cp.Minimize(cp.sum_squares(y - raw_vec)), cons)
        try:
            prob.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            prob.solve(solver=cp.SCS)

        if prob.status not in ("optimal", "optimal_inaccurate") or y.value is None:
            continue

        yv = np.clip(np.asarray(y.value, dtype=float), 0.0, None)
        ms = (time.perf_counter() - t0) * 1000.0
        res = {
            "status": "OPTIMAL",
            "y": yv,
            "b": b,
            "x": yv + b,
            "batch_start": best_start,
            "solve_ms": ms,
            "solver": "RL + QP projection (Clarabel)",
            "reasons": [],
        }
        # Mandatory deterministic safety verification (GR-2)
        ck = S.safety_check(cfg, s, res)
        applied = ck[ck.status != "N/A"]
        if (applied.status == "PASS").all():
            return res

    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "BLOCKED",
        "reasons": ["QP projection infeasible or failed deterministic safety_check for all allowed batch starts."],
        "solve_ms": ms,
        "solver": "RL + QP projection",
    }


def solve_rule_of_thumb(cfg: S.FacilityConfig, s: dict[str, Any]) -> dict[str, Any]:
    """Simple evening -> night shifting heuristic (baseline for EV-3 & Sec 7.5), projected to stay safe."""
    t0 = time.perf_counter()
    N = s["N"].copy()
    f = float(cfg.flexible_pct) / 100.0
    raw_y = N.copy()
    shaved = 0.0
    for h in S.EVENING:
        delta = f * N[h]
        raw_y[h] -= delta
        shaved += delta
    add_per_night = shaved / max(len(S.NIGHT), 1)
    for h in S.NIGHT:
        raw_y[h] = min(N[h] * (1.0 + f), raw_y[h] + add_per_night)
    proj = project_to_feasible_set(cfg, s, raw_y)
    proj["solve_ms"] = (time.perf_counter() - t0) * 1000.0
    proj["solver"] = "Rule of thumb (evening -> night)"
    return proj


def benchmark_schedulers(
    train_days: list[tuple[S.FacilityConfig, np.ndarray, np.ndarray, np.ndarray]],
    test_days: list[tuple[S.FacilityConfig, np.ndarray, np.ndarray, np.ndarray]],
    n_episodes: int = 160,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compare LP/MILP vs Raw RL vs RL+QP Projection vs Rule of Thumb on the same test days (Sec 7.5)."""
    q_table = train_tabular_q(train_days, n_episodes=n_episodes, seed=seed)
    methods: dict[str, list[dict[str, Any]]] = {
        "LP / MILP (exact)": [],
        "Tabular RL (raw, unchecked)": [],
        "Tabular RL + QP projection + Safety": [],
        "Rule of thumb (evening -> night)": [],
    }

    for cfg, load, price, carbon in test_days:
        s = S.day_signals(cfg, load, price, carbon)

        r_lp = S.solve(cfg, s)
        r_rl_raw = rollout_raw_rl(cfg, load, price, carbon, q_table)
        t_proj0 = time.perf_counter()
        r_rl_safe = project_to_feasible_set(cfg, s, r_rl_raw["y"])
        r_rl_safe["solve_ms"] = r_rl_raw["solve_ms"] + (time.perf_counter() - t_proj0) * 1000.0
        r_rot = solve_rule_of_thumb(cfg, s)

        for label, r in (
            ("LP / MILP (exact)", r_lp),
            ("Tabular RL (raw, unchecked)", r_rl_raw),
            ("Tabular RL + QP projection + Safety", r_rl_safe),
            ("Rule of thumb (evening -> night)", r_rot),
        ):
            if r["status"] == "OPTIMAL":
                acc = S.account(r["x"], s["X0"], s["p"], s["c"])
                ck = S.safety_check(cfg, s, r)
                ok = bool((ck[ck.status != "N/A"].status == "PASS").all())
                methods[label].append(
                    {
                        "cost_saving_pct": float(acc["cost_savings_pct"]),
                        "cost_saving_usd": float(acc["cost_savings_usd"]),
                        "co2_reduction_pct": float(acc["co2_reduction_pct"]),
                        "co2_avoided_kg": float(acc["co2_avoided_kg"]),
                        "limits_ok": 1.0 if ok else 0.0,
                        "solve_ms": float(r["solve_ms"]),
                    }
                )
            else:
                methods[label].append(
                    {
                        "cost_saving_pct": 0.0,
                        "cost_saving_usd": 0.0,
                        "co2_reduction_pct": 0.0,
                        "co2_avoided_kg": 0.0,
                        "limits_ok": 0.0,
                        "solve_ms": float(r.get("solve_ms", 0.0)),
                    }
                )

    rows = []
    for label, recs in methods.items():
        rows.append(
            {
                "method": label,
                "days": len(recs),
                "mean_cost_saving_pct": round(float(np.mean([x["cost_saving_pct"] for x in recs])), 3),
                "mean_cost_saving_usd": round(float(np.mean([x["cost_saving_usd"] for x in recs])), 3),
                "mean_co2_reduction_pct": round(float(np.mean([x["co2_reduction_pct"] for x in recs])), 3),
                "mean_co2_avoided_kg": round(float(np.mean([x["co2_avoided_kg"] for x in recs])), 2),
                "hard_limits_pass_pct": round(float(np.mean([x["limits_ok"] for x in recs]) * 100.0), 1),
                "median_runtime_ms": round(float(np.median([x["solve_ms"] for x in recs])), 2),
            }
        )
    return rows


class RLSchedulingAgent(BaseAgent):
    """Tabular Q-learning scheduling agent with mandatory QP feasibility projection & Safety gate (7.5)."""

    name = "RL Scheduling Agent"
    legacy_name = "RL Scheduling Agent"
    version = "1.0.0"
    depends_on = ["Forecasting Agent"]
    role = "Propose tabular Q-learning load-shift schedule projected onto the feasible set (research comparison)"
    inputs = ["24h forecast", "prices", "carbon intensity", "facility config", "Q-table policy"]
    outputs = ["raw RL schedule", "QP-projected feasible schedule", "Safety-verified comparison"]
    learns = True
    uses_memory = True
    reward_spec = "r = -(normalized cost + carbon) - constraint violation penalties"

    def default_policy_params(self) -> dict[str, Any]:
        return {
            "algorithm": "tabular_q_learning_qp_projection",
            "alpha": 0.20,
            "gamma": 0.95,
            "q_table": {},
            "episodes_trained": 0,
            "seen_episode_ids": [],
        }

    def perceive(self, bus: MessageBus, ctx: dict[str, Any]) -> Observation:
        run_id = ctx["run_id"]
        req = ctx.get("req")
        plant = req.dataset_name if req is not None else "facility"
        return Observation(
            run_id=run_id,
            agent=self.name,
            round=int(ctx.get("round", 1)),
            context={"plant_key": plant, "q_states": len(self.policy.params.get("q_table") or {})},
            messages=bus.inbox(run_id, self.name),
            recalled_episodes=[],
            facts=self.memory.facts(plant_key=plant),
            summary={
                "plant_key": plant,
                "forecast_date": str(ctx["day"].date()) if "day" in ctx else None,
                "q_states": len(self.policy.params.get("q_table") or {}),
            },
        )

    def decide(self, obs: Observation) -> Decision:
        n_states = int(obs.context.get("q_states", 0))
        opt = Option(
            name="tabular_q_with_qp_safety_projection",
            params={"q_states": n_states, "project_feasible": True},
            score=1.0,
            rationale="Roll out tabular Q-learning policy and project onto exact feasible set via QP (GR-2).",
        )
        return Decision(
            chosen=opt,
            options=[opt],
            confidence=0.80 if n_states >= 10 else 0.55,
            reason=f"Propose tabular Q-learning schedule ({n_states} states) + mandatory QP safety projection.",
            exploratory=False,
            safety_bounds={"qp_projection_mandatory": True},
        )

    def act(
        self,
        decision: Decision,
        ctx: dict[str, Any],
        bus: MessageBus | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> ActionResult:
        cfg: S.FacilityConfig = ctx["cfg"]
        load = ctx["load"]
        price = ctx["price"]
        carbon = ctx["carbon"]
        s = S.day_signals(cfg, load, price, carbon)
        q_table = dict(self.policy.params.get("q_table") or {})

        raw_res = rollout_raw_rl(cfg, load, price, carbon, q_table)
        raw_ck = S.safety_check(cfg, s, raw_res)
        raw_ok = bool((raw_ck[raw_ck.status != "N/A"].status == "PASS").all())

        proj_res = project_to_feasible_set(cfg, s, raw_res["y"])
        proj_acc = S.account(proj_res["x"], s["X0"], s["p"], s["c"]) if proj_res["status"] == "OPTIMAL" else None
        ctx["rl_proposal"] = {
            "raw_limits_ok": raw_ok,
            "projected_status": proj_res["status"],
            "projected_result": proj_res if proj_res["status"] == "OPTIMAL" else None,
            "projected_accounting": proj_acc,
            "solve_ms": round(float(raw_res["solve_ms"] + proj_res.get("solve_ms", 0.0)), 2),
        }

        msg = self.make_message(
            run_id=ctx["run_id"],
            receivers=["Mediator Agent", "Safety Agent"],
            msg_type=MessageType.PROPOSAL,
            payload={
                "source": "rl_qp_projection",
                "status": proj_res["status"],
                "raw_limits_ok": raw_ok,
                "cost_savings_usd": float(proj_acc["cost_savings_usd"]) if proj_acc else 0.0,
            },
            round_num=int(ctx.get("round", 1)),
        )
        summary = (
            f"RL+QP safe proposal: saves ${proj_acc['cost_savings_usd']:,.2f} ({proj_acc['cost_savings_pct']:.1f}%), "
            f"CO2 {proj_acc['co2_avoided_kg']:,.1f} kg (raw RL safe: {'yes' if raw_ok else 'NO -> projected'})."
            if proj_acc
            else "RL+QP projection blocked (infeasible limits)."
        )
        return ActionResult(
            status="SUCCESS" if proj_acc else "BLOCKED",
            outputs=summary,
            data={"raw_limits_ok": raw_ok, "projected_status": proj_res["status"]},
            messages=[msg],
        )

    def reward(self, episode: dict[str, Any], outcome: dict[str, Any]) -> RewardRecord | None:
        sav = outcome.get("realised_cost_savings_usd")
        if sav is None:
            return None
        pen = 0.0 if outcome.get("limits_ok", True) else 25.0
        return RewardRecord(
            episode_id=episode["episode_id"],
            reward=float(sav) - pen,
            components={"realised_cost_savings_usd": float(sav), "limit_penalty": -pen},
            outcome_source=str(outcome.get("source", "actual")),
        )

    def learn(self, episodes: list[dict[str, Any]]) -> PolicyUpdate | None:
        """Train tabular Q-table on historical day tuples passed via episodes or outcomes."""
        pol = self.refresh_policy()
        params = dict(pol.params)
        train_days = []
        for ep in episodes:
            day_tuple = ep.get("rl_day_tuple")
            if day_tuple is not None:
                train_days.append(day_tuple)
        if not train_days:
            return None
        new_q = train_tabular_q(
            train_days,
            n_episodes=max(40, 20 * len(train_days)),
            alpha=float(params.get("alpha", 0.20)),
            gamma=float(params.get("gamma", 0.95)),
            seed=42,
            initial_q=params.get("q_table") or {},
        )
        new_params = {
            **params,
            "q_table": new_q,
            "episodes_trained": int(params.get("episodes_trained", 0)) + max(40, 20 * len(train_days)),
        }
        upd = self.policy_store.commit_update(
            self.name,
            new_params,
            {"days_used": len(train_days), "q_states": len(new_q)},
            default_params=self.default_policy_params(),
        )
        self._cached_policy = None
        return upd

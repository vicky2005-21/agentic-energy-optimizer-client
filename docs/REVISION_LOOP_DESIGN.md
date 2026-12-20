# Revision Loop Design Note (`agent_assisted` Mode)

> **Branch:** `mtech-agents`  
> **Goal:** Implement one real, testable, deterministic **challenge → revise → recheck** loop where the Risk & Uncertainty Agent's stress-test critique causes the Optimization Agent to tighten constraints and re-solve (`P1 → P2 [→ P3]`), while keeping `standard` mode byte-for-byte identical to today and making all website labels honest.

---

## 1. Where the Loop Hooks In

- `src/product/pipeline.py`:
  - `Request` gains three backward-compatible fields:
    - `mode: Literal["standard", "agent_assisted"] = "standard"`
    - `min_scenario_pass_rate: float = 0.80` (fixed pre-run risk criterion saved in `payload["config"]` / `payload["revision_config"]`)
    - `revision_seed: int = 42` (fixed seed for deterministic scenario generation, GR-5)
    - `frozen_scenarios: dict | None = None` (optional pre-built scenario set for deterministic unit tests; never uses future data)
  - When `req.mode == "standard"` (default): execution is **byte-for-byte identical** to today — same 9-row `agent_steps` summary, same Phase 1 regression outputs (`tests/test_phase1_regression.py`), zero behavior change.
  - When `req.mode == "agent_assisted"`:
    1. Core data → features → forecasting run once (reused on studio revisions).
    2. A bounded revision loop runs via `AdaptiveOrchestrator.run_bounded_loop(...)` (reusing `max_rounds=3` and `on_replan` — **no second orchestrator**):
       - **Propose / Revise (`OptimizationAgent`):** On round 1 solves unrestricted nominal LP/MILP → candidate `P1`. On round $r \in \{2, 3\}$ reads Risk's `CRITIQUE` message from the `MessageBus`, validates that the suggested restriction only tightens, chooses an explicit response (`accept_restriction`, `smaller_shift_alternative`, or `infeasible`), and re-solves the full day with the tightened restrictions → `P2` / `P3` (child of `P{r-1}`).
       - **Nominal Verification (`SafetyAgent`):** Deterministic `scheduler.safety_check()` recomputes all 9 constraint families from the candidate's own numbers and records a fresh verdict keyed by the candidate's SHA-256 fingerprint.
       - **Accounting (`AccountabilityAgent`):** Computes fresh cost/CO₂/saving and calibrated promise keyed by the candidate's fingerprint.
       - **Stress-Test & Critique (`RiskUncertaintyAgent`):** Evaluates the exact candidate across the run's frozen conformal scenario set. If `pass_rate < min_scenario_pass_rate`, publishes a typed `CRITIQUE` message (with failing hours, limit type, worst excess kWh, scenario IDs, baseline-only failures separated, and a tightening-only suggested restriction) and sets `request_replan = True`.
    3. **Stop Rules (in `on_replan` + post-loop verdict):**
       - Nominal Safety PASS **and** Risk `pass_rate >= min_scenario_pass_rate` → `READY_FOR_REVIEW` (DB `status = "COMPLETED"`, `approval_status = "AWAITING_REVIEW"`).
       - Infeasible solver, Safety FAIL, identical candidate fingerprint to an earlier candidate, or still failing after 3 candidates (`P1`, `P2`, `P3`) → **`HOLD`** (DB `status = "HOLD"`, `approval_status = "NOT_RELEASED"`).
       - On `HOLD`, `DiagnosisAgent` runs to report the binding limit(s) and minimal fix, while **approval is strictly blocked**.
    4. Only agents that actually ran get step rows in `agent_steps` (9 core roles + Risk & Uncertainty Agent, plus Diagnosis Agent only on `HOLD`/`BLOCKED`).

---

## 2. What the Risk Agent Currently Computes vs. Candidate Stress-Test

- **Current (`src/agents_core/agents/risk_agent.py`):**
  - `generate_scenarios(load, lo80, hi80, price, carbon, lo95, hi95, n_scenarios=20, seed)` draws $S=20$ hourly load/price/carbon trajectories strictly from the Forecasting Agent's calibrated conformal intervals for that day (zero future data, GR-6).
  - `solve_robust()` builds an internal robust config; `_scenario_pass_rate()` only returned a single scalar percentage without per-hour failure attribution.
- **Addition for `agent_assisted` mode (`stress_test_candidate`):**
  - Takes the **exact candidate schedule** (`x, y, b, batch_start`, plus nominal `s_nom`) and evaluates every scenario $s \in \{0, \dots, S-1\}$ by applying the candidate's planned hourly shifts $\Delta y_t = y_t - N_t$ and batch profile $b_t$ directly to scenario load $L^{(s)}_t$ (giving scenario load $x^{(s)}_t = \max(0, L^{(s)}_t - B_{0,t}) + \Delta y_t + b_t$).
  - Checks all hard operating limits (`peak_cap`, `max_load`, `min_load`, `ramp_limit`) per scenario and per hour, recording:
    - `scenario_id`, `hour`, `limit_type`, `actual_kwh`, `limit_kwh`, `excess_kwh`.
    - **Baseline separation:** Checks whether the *unshifted* scenario load $L^{(s)}_t$ itself already violates the limit (`baseline_failures`). Hours where the baseline itself breaks the limit are reported separately because shifting cannot fix an infeasible baseline.
  - **Suggested Restriction (tightening-only, computed from scenario headroom):**
    - For failing hours caused by positive extra load (`peak_cap` / `max_load` excess): computes `max_extra_load_kwh[h] = max(0.0, current_extra_h - worst_excess_h)` (strictly tighter than current extra load).
    - For failing hours caused by load reduction (`min_load` shortfall): computes `max_load_cut_kwh[h] = max(0.0, current_cut_h - worst_shortfall_h)`.
    - If moving the batch away from `batch_usual_start` causes evening `min_load` starvation or new-window `peak_cap` excess: suggests `lock_batch = True`.
    - For ramp excess across hour `(h-1, h)`: caps the extra load/cut at the worse endpoint hour.

---

## 3. How a Restriction Reaches the Solver

- `src/product/scheduler.py`:
  - `solve(cfg, s, restrictions=None)` and `_build(cfg, s, drop=None, restrictions=None)` accept an optional `restrictions: dict | None` without altering the objective or any existing constraint family (`FAMILIES`).
  - Supported tightening-only restriction keys:
    - `max_extra_load_kwh: dict[int, float]` → adds `y[h] - N[h] <= cap` (for each `h` in dict).
    - `max_load_cut_kwh: dict[int, float]` → adds `N[h] - y[h] <= cap` (for each `h` in dict).
    - `lock_batch: bool` → disables batch relocation (`b = B0`) when `True`.
    - `max_total_shift_kwh: float` → adds auxiliary `d >= y - N`, `d >= N - y`, `sum(d) <= cap`.
  - `validate_restrictions_only_tighten(prev_restrictions, new_restrictions, cfg)` strictly verifies that:
    - No hard limit is relaxed and `flexible_pct` / `energy_tolerance_pct` are never increased.
    - Every new per-hour cap is `<=` any previous cap for that hour and `>= 0`.
    - `lock_batch` can only transition `False → True`, never `True → False`.
    - `max_total_shift_kwh` can only decrease, never increase.
  - Every candidate's final numbers are still independently verified by deterministic `scheduler.safety_check(cfg, s, res)` (GR-2).

---

## 4. Existing Tests That Must Stay Green (All 83)

All 83 existing tests across the repository must continue to pass unchanged (`GR-1`):
- `tests/test_product.py` (including 9-row `agent_steps` assertion) and `tests/test_pipeline.py` (30 tests)
- `tests/test_phase1_regression.py` (golden fixture `phase1_baseline_steel_2018_11_01.json` within `1e-6`)
- `tests/test_agents_core.py`, `tests/test_message_bus.py`, `tests/test_migrations.py`
- `tests/test_forecasting_agent.py`, `tests/test_accountability_agent.py`, `tests/test_preference_agent.py`, `tests/test_simulator.py`
- `tests/test_negotiation_and_market.py`, `tests/test_risk_and_diagnosis.py`, `tests/test_safety_property.py` (200 random configs × 4 proposers)
- `tests/test_phase4_agents.py`, `tests/test_rl_agent.py`, `tests/test_copilot_agent.py`, `tests/test_experiments.py`

---

## 5. Real Steel Plant Results (`mode="agent_assisted"`, default `min_scenario_pass_rate=0.80`, `revision_seed=42`)

All runs below use unmodified defaults on `steel_plant_2018.csv` (`max_rounds=3`, `revision_seed=42`, zero tuning).

### Post-Fix-1 Results (Baseline-Identical Violations Excluded; Baseline-Failing Days Stop at P1 in `HOLD`)

After Fix 1, a scenario counts as failed by the candidate **only** for violations not already present in the unshifted baseline for the same `(scenario, hour, limit)`. If the unshifted baseline itself passes `< 80%` of scenarios, the run stops immediately at `P1` with `HOLD` (`"Baseline itself fails stress test — shifting cannot fix this"`) and zero wasted revision rounds.

| Forecast Day | Outcome | Candidates | Baseline Pass | P1 → Final Stress Pass | P1 → Final Saving (\$/d) | P1 → Final Energy Moved (kWh) | Notes (Honest Post-Fix-1 Behavior) |
|---|---|---:|---:|---:|---:|---:|---|
| **`2018-11-05`** | `READY_FOR_REVIEW` | 1 (`P1`) | 20/20 (100%) | 20/20 (100%) | \$12.36 | 680.9 | Clean day — passes on round 1, no critique. |
| **`2018-11-02`** | `READY_FOR_REVIEW` | 2 (`P1→P2`) | 19/20 (95%) | **15/20 (75%) → 17/20 (85%)** | \$16.63 → \$16.36 | 1,000.0 → 868.8 | Real shift-induced critique on hours 09:00–11:00; P2 passes cleanly. |
| **`2018-10-25`** | `READY_FOR_REVIEW` | 3 (`P1→P3`) | 17/20 (85%) | **14/20 (70%) → 18/20 (90%)** | \$19.88 → \$19.21 | 1,055.2 → 833.8 | Multi-round P1→P2→P3 tightening on hours 10:00–15:00; P3 passes cleanly. |
| **`2018-11-01`** | `READY_FOR_REVIEW` | 1 (`P1`) | 17/20 (85%) | 16/20 (80%) | \$14.79 | 1,055.2 | Pre-Fix-1 (`RUN-20261218-110953-cd5f`): ran P1→P3 (75%→90%, \$14.79→\$14.33); after Fix 1 excluding 1 baseline-identical violation, P1 passes at 16/20 (80%). |
| **`2018-12-17`** | `HOLD` | 1 (`P1`) | **12/20 (60%)** | 16/20 shift-only | \$8.43 | 529.6 | Pre-Fix-1: ran P1→P2 (65%→85%); after Fix 1, baseline itself fails (12/20 < 80%) → stops immediately in `HOLD`. |
| **`2018-11-12`** | `HOLD` | 1 (`P1`) | **6/20 (30%)** | 11/20 shift-only | \$15.23 | 877.4 | Baseline fails stress criterion (6/20 < 80%) → immediate `HOLD`, 0 stale PENDING steps. |
| **`2018-12-03`** | `HOLD` | 1 (`P1`) | **7/20 (35%)** | 9/20 shift-only | \$10.43 | 785.5 | Baseline fails stress criterion (7/20 < 80%) → immediate `HOLD`, 0 stale PENDING steps. |
| **`2018-12-30`** | `HOLD` | 1 (`P1`) | **3/20 (15%)** | 5/20 shift-only | \$2.25 | 61.3 | Previously burned 3 rounds down to -\$0.03; after Fix 1, stops immediately at P1 in `HOLD` (`Baseline itself fails stress test — shifting cannot fix this`). |

*Stored reference run before Fix 1:* `RUN-20261218-110953-cd5f` (`2018-11-01`, P1→P3: 75%→90%, \$14.79→\$14.33). For post-Fix-1 live demos of genuine shift-induced revision, use **`2018-11-02`** (`P1→P2`, 75%→85%, \$16.63→\$16.36) or **`2018-10-25`** (`P1→P3`, 70%→90%, \$19.88→\$19.21).

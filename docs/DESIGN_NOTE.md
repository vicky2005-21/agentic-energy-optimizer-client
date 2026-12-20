# Design Note — Energy Scheduling Assistant M.Tech Upgrade

> **Phase:** 0 (Understand First — No Code Changes)  
> **Repository:** `vicky2005-21/agentic-energy-optimizer`  
> **Date:** December 11, 2026  

---

## 1. Objective & Environment Baseline

### One-Paragraph Objective (from Section 2)

> Industrial plants pay for electricity at prices and grid carbon intensities that change every hour, but run on fixed schedules. We build a **closed-loop, safety-constrained multi-agent system** that forecasts a plant's next-day load, negotiates an hourly operating schedule between cost, carbon and production objectives, **learns from what really happened and from engineer decisions**, and only releases plans that a deterministic safety layer has verified — so the plant saves money and CO₂ without reducing production or breaking any operating limit.

### Baseline Environment & Verification Results

| Check | Result |
|---|---|
| Python runtime | `.venv/bin/python` — Python `3.13.5` |
| Pinned packages (`deploy/requirements.txt`) | All exact versions present: `pandas 3.0.6`, `numpy 2.5.4`, `cvxpy 1.9.3`, `streamlit 1.65.0`, `plotly 7.1.0`, `xgboost 3.4.1`, `scikit-learn 1.9.1`, `jinja2 3.1.6`, `reportlab 5.0.1`, plus `pytest 9.1.1` |
| Existing test suite (`.venv/bin/pytest -q`) | **30 passed, 2 warnings in 7.55 s** (26 test functions across `tests/test_product.py` and `tests/test_pipeline.py`; `test_optimizer_respects_all_constraints` is parametrized over 5 scenarios) |
| Web application (`streamlit run dashboard/app.py`) | Starts cleanly via Uvicorn on `http://localhost:8501` |
| Existing SQLite DB (`data/app/energy_assistant.db`) | 3 tables (`runs`, `agent_steps`, `datasets`) containing **34 existing runs** (23 `COMPLETED`, 8 `BLOCKED`, 3 `FAILED`) — must survive migrations intact (`T-8`) |
| Available datasets (`data/samples/`) | `steel_plant_2018.csv` (8,760 h = 365 days, 2018-01-01 → 2018-12-31) + 10 Korean factories in `data/samples/korea_factories_2019/` (`Cement_1/2`, `Forge_1/2`, `Metal_1/2/3`, `Paper`, `Steel_1/2`, each 5,136 h = 214 days, 2019-03-01 → 2019-09-30) + raw German market files in `data/raw/germany_2018/` and `data/raw/germany_2019/` |
| Current Git state | Branch `docker-hosting` (1 commit `f7878cb` ahead of `main` `79ebf87`, adding `Dockerfile`, `docker-compose*.yml`, `deploy/entrypoint.sh`, `deploy/Caddyfile`, `HOSTING.md`, `RUN_WITH_DOCKER.md`), plus untracked `docs/` |

---

## 2. Current System Explained (As-Is)

The repository contains two complementary pipelines sharing utility code (`src/utils/config.py`, `src/agents/custom_data.py`, `src/agents/data_agent.py`, `src/agents/forecasting_agent.py`):

1. **Offline Research Study Pipeline (`src/agents/*`, `run_pipeline.py`)**: Batch 71-day evaluation on the 2018 steel plant with German market signals, writing CSV/JSON/figure artifacts into `outputs/` and displayed in the 18 documentation/study views (`dashboard/views/`).
2. **Live Product Pipeline (`src/product/*`, `dashboard/product/*`)**: Interactive, single-day, SQLite-backed decision-support application orchestrated by `src/product/pipeline.py`. This is the operational core we are upgrading into a true closed-loop multi-agent system.

### 2.1 Pipeline & Orchestration (`src/product/pipeline.py`)

- **Entry points:** `run(req: Request, on_update=None) -> dict` for fresh analyses and `revise(parent_run_id, config, on_update, source) -> dict` for Optimization Studio / Safety Test revisions.
- **Orchestrator design:** `Orchestrator` maintains a fixed list of 9 agent step dicts (`AGENTS`), a mutable shared dictionary `self.ctx` (an informal blackboard), and an `on_update(steps)` callback used by `dashboard/product_ui.py` to stream live HTML progress updates.
- **Execution & dependency model:** Strictly linear DAG with declared `depends_on` lists. An agent runs only if all upstream dependencies have status in `{"SUCCESS", "REUSED"}` — with one hardcoded exception: `Constraint Safety Agent` still runs when `Optimization Agent` is `BLOCKED` so that a formal `blocked_report` is generated.
- **Fault injection & revision reuse:** `Request.fail_agent` raises `InjectedFailure` inside the target step to verify cascading `SKIPPED` behavior. `revise()` invokes `_restore_parent(ctx, parent)` to hydrate the parent forecast/signals and marks Data, Feature, and Forecasting steps `REUSED`.
- **Run status resolution:** Any `FAILED` step → `FAILED`; Optimization or Safety `BLOCKED` → `BLOCKED`; otherwise `COMPLETED`. Approval status starts as `AWAITING_REVIEW` for `COMPLETED` runs and `NOT_RELEASED` for `BLOCKED`/`FAILED` runs. Audit, Dashboard, and Report agents have `depends_on=[]` (or `["Audit Log Agent"]`) so every outcome is logged and exportable.

### 2.2 The Nine Current Agents (What Each Actually Does Today)

| # | Agent | Module(s) | Current Role & Mechanics |
|---|---|---|---|
| 1 | **Data Agent** | `src/product/validation.py`, `src/agents/custom_data.py`, `src/agents/data_agent.py` | Runs ~15 PASS/WARN/FAIL checks (required columns, timestamp parsing, timezone, duplicates, numeric load, negatives, interval ≤ 1 h, hourly aggregation, ≤ 20% missing hours, unit plausibility, price/carbon sanity, ≥ 42 whole days, `mean + 6*sd` outlier capping, DST). Computes 16-char SHA-256 dataset hash, joins uploaded or German market signals (`data/processed/market_signals_germany.csv`), splits total load into trailing-24h continuous + batch components, derives operating limits and reconstructed shutdown calendar. |
| 2 | **Feature Agent** | `src/product/forecast.py` (`extend_to`, `features`) | Appends a 24 h frame for true day-ahead dates if `forecast_day` is `last_day + 1`, then builds 14 strictly leakage-free features (cyclic `hour/dow/month` sin/cos, `is_weekend`, `planned_shutdown`, `shutdown_yesterday`, `lag_24`, `lag_48`, `lag_168`, `roll_mean_24`, `roll_mean_168`). |
| 3 | **Forecasting Agent** | `src/product/forecast.py` (`run`) | Chronologically holds out the 14 days before day D, benchmarks 5 models (prev-day persistence, prev-week persistence, Linear Regression, Random Forest, log-target XGBoost), computes an empirical 80% log-ratio prediction interval from holdout residuals, retrains XGBoost on all history `< D`, and extracts exact TreeSHAP `pred_contribs` grouped by human-readable feature name. |
| 4 | **Optimization Agent** | `src/product/scheduler.py` (`default_config`, `day_signals`, `precheck`, `solve`, `diagnose`, `sensitivity`) | Splits forecast load into batch (`B0`) and non-batch (`N`), runs deterministic `precheck()`, builds a CVXPY LP (`CLARABEL`) or MILP (`HIGHS` when batch start is movable via binary `z`) minimizing normalized weighted cost + carbon (`P_ref`, `C_ref` safe for negative prices) across 9 constraint families (`min/max/peak/ramp`, hourly flexibility, daily energy upper/floor, batch completion, equipment availability). On infeasibility, drops one family at a time (`diagnose`). Also runs a 7-scenario sensitivity sweep. |
| 5 | **Carbon Accounting Agent** | `src/product/scheduler.py` (`account`, `hourly_table`, `apply_to_actual`) | Computes baseline vs optimized cost and CO₂ both vectorized and hour-by-hour (`reconciled` check), decomposes savings into time-shifting vs less-energy, creates the 24 h breakdown table, and when actuals exist solves an L1-projection LP (`apply_to_actual`) to measure realised savings and compare against a perfect-forecast oracle. |
| 6 | **Constraint Safety Agent** | `src/product/scheduler.py` (`safety_check`, `blocked_report`) | Independently recomputes all 9 constraint families directly from the returned numeric arrays (`x`, `y`, `b`, `N`) with tolerance `EPS = 1e-3`. Blocks the run if any applicable rule fails or if optimization was blocked. |
| 7 | **Audit Log Agent** | `src/product/pipeline.py`, `src/product/store.py` | Serializes `ctx` into a structured `payload` JSON blob and persists metadata + payload into SQLite `runs` (and `pipeline.run` subsequently writes `agent_steps`). |
| 8 | **Dashboard Agent** | `src/product/pipeline.py` | Returns a formatted string listing which UI tabs are available for the run's status. |
| 9 | **Report Agent** | `src/product/report.py` | Rebuilds a 9-section ReportLab PDF (including a 24 h `LinePlot`), 24-row hourly CSV, and full JSON reproducibility record directly from the stored SQLite run, tagged with `run_id`. |

### 2.3 Data Flow & Storage (`src/product/store.py`)

- **Database:** SQLite at `ENERGY_APP_DB` (default `data/app/energy_assistant.db`), created/initialized automatically in `connect()`.
- **Tables:**
  - `runs` (16 columns): `run_id` (PK), `parent_run_id`, `created_utc`, `source`, `dataset_name`, `dataset_hash`, `dataset_days`, `forecast_date`, `status`, `status_detail`, `model_version`, `approval_status`, `approval_note`, `reviewer`, `reviewed_utc`, `payload` (JSON with NumPy/DataFrame `orient="split"` serialization).
  - `agent_steps`: `(run_id, step)` PK storing execution trace (`agent`, `depends_on`, `status`, timestamps, `seconds`, `inputs`, `outputs`, `error`).
  - `datasets`: `dataset_hash` PK storing cleaned hourly DataFrames so analyses can be re-run or fault-tested without re-uploading CSVs.
- **Data flow summary:** Raw CSV → `V.validate()` + `V.assemble()` → `datasets` table → `F.features()` + `F.run()` → `S.solve()` + `S.account()` + `S.safety_check()` → `store.save_run()` + `store.save_steps()` → `R.build_pdf/csv/json()` → Dashboard reads exclusively from `store.get_run()` / `store.get_steps()`.

### 2.4 Website / UI (`dashboard/app.py`, `dashboard/product_ui.py`, `dashboard/product/p01..p08`)

- **Navigation (`dashboard/app.py`):** Streamlit `st.navigation` with three sidebar sections: *Energy Scheduling Assistant* (`p01`–`p08`), *Documentation · study results (71 test days)* (10 pages), and *Documentation · how it works* (8 pages).
- **Design system (`dashboard/product_ui.py`):** Clean light canvas (`#f5f7fa`) paired with crisp white `.card`/`.kpi` surfaces and dark slate `.panel` blocks (`#1d232b`) for live execution monitors, validation checklists, and constraint checks. Uses Inter font, semantic `.pill` badges, Plotly `plotly_white` charts, and `st.session_state["run_id"]` synchronized across pages via `U.pick_run()`.
- **Operational workflow across `p01`–`p08`:**
  - `p01_overview`: KPI bar, quick-start form, recent runs table.
  - `p02_new_analysis`: sample/CSV upload, live validation + provenance panels, 4-tab facility config, pipeline launch.
  - `p03_agent_execution`: live/stored execution monitor, Graphviz dependency DAG, step expanders, re-run & fault-injection buttons.
  - `p04_forecasting`: 24 h forecast + 80% band vs actuals, 14-day benchmark table/chart, TreeSHAP global + hourly explainability.
  - `p05_optimization`: interactive live re-solve studio, 7-slider what-if comparator, sensitivity sweep, LaTeX math tab, "Save as revision".
  - `p06_safety`: independent constraint check panel, infeasible failure demo, 6 engineering experiment tabs, proposal-target honesty table.
  - `p07_recommendations`: human review form (Approve / Reject / Request revision) + filterable SQLite audit history.
  - `p08_reports`: PDF / CSV / JSON downloads rebuilt from the stored run + documentation links.

---

## 3. Gap Analysis Against M.Tech Requirements

| Requirement Area | Current State (As-Is) | Specific Gap | Target Phase |
|---|---|---|---|
| **Base Agent Contract (`AG-1.1..1.5`)** | 9 Python closures inside `pipeline.run()`; no agent class, no decision options, no episodes, no delayed rewards, no policy versioning, no memory reads. | Need `BaseAgent` ABC (`perceive/decide/act/reward/learn/explain`), episodic + semantic `AgentMemory`, versioned `Policy` with rollback, bounded exploration flags, and delayed reward scoring. | Phase 1 |
| **Message Bus (`AG-2.1..2.3`)** | Direct mutation of shared `ctx: dict`; zero inter-agent messaging. | Need typed message bus (`REQUEST/PROPOSAL/CRITIQUE/ACCEPT/REJECT/WARN/INFORM`), swappable pub/sub interface, SQLite `agent_messages`, and sequence view (`UI-2`). | Phase 1 (core), Phase 4 (`UI-2`) |
| **Adaptive Orchestrator (`AG-3.1..3.3`)** | Fixed linear 9-step DAG; no loops, no re-planning, no agent registry/cards. | Need conditional re-planning (high risk → robust plan; safety block → diagnosis + negotiation), bounded rounds (`max_rounds=3`), and `AgentRegistry` with `AgentCard` metadata. | Phase 1 (core), Phase 3 (loops) |
| **Closed-Loop Simulator (`AG-4.1..4.4`)** | None in product pipeline (only static 71-day batch script in `src/agents/`). | Need rolling-origin digital twin replaying 120+ days with `apply_to_actual`, configurable noisy `SimulatedEngineer`, CLI (`python -m src.agents_core.simulate`), experiment logging, and live `UI-5`. | Phase 2 |
| **Upgrading Existing 9 Agents (`6.1..6.9`)** | Only Forecasting fits an offline ML model; all other 8 are stateless rules/scripts; Audit has no hash chain; Safety has no learned risk monitor. | Port all 9 to `BaseAgent` (Phase 1), then add real learning & rewards: online ensemble + conformal + drift (`6.3`), promise calibration (`6.5`), learned risk monitor (`6.6`), repair bandit + Isolation Forest (`6.1`), SHAP-driven feature selector (`6.2`), hash-chained Audit & Memory (`6.7`), adaptive Insight cards (`6.8`), role-adaptive Reports (`6.9`). | Phases 1–4 |
| **New Agents (`7.1..7.8`)** | None exist. | Add Market Signal (`7.1`), Risk & Uncertainty (`7.2`), Cost/Carbon/Production + Nash Mediator (`7.3`), Contextual Bandit Preference (`7.4`), Tabular/Projected RL (`7.5`), Slack-LP Diagnosis (`7.6`), Grounded Copilot with number-checker (`7.7`), Drift & Health Monitor (`7.8`). | Phases 2–5 |
| **Data Model (`Sec 12`)** | 3 SQLite tables (`runs`, `agent_steps`, `datasets`), no migrations. | Add 8 new tables (`agent_episodes`, `agent_rewards`, `agent_policies`, `agent_messages`, `agent_memory_facts`, `outcomes`, `feedback`, `experiments`), hash-chain columns, and non-destructive migrations. | Phase 1 |
| **Original Contributions & Eval (`C1..C5`, `EV-1..7`)** | No formal C1–C5 experiments, no multi-plant walk-forward ablations, no statistical significance tests, no related-work comparison table. | Implement reproducible `python -m experiments.run_all` across ≥ 5 plants × 5 seeds, baselines, ablations, paired Wilcoxon tests, verifiable related-work table, and `UI-6`. | Phase 6 |
| **Website Pages (`UI-1..UI-10`)** | 8 product pages; no agent brain/memory, no message view, no Pareto/negotiation, no scenario fan, no simulator, no contributions, no health page, no Copilot. | Add 7 new pages (`UI-1`–`UI-7`) and upgrade Recommendations (`UI-8`) and Agent Execution (`UI-9`) while keeping `product_ui.py` visual consistency and handling `COMPLETED`/`BLOCKED`/`FAILED` runs (`UI-10`). | Phases 2–6 |
| **Testing (`T-1..T-10`)** | 26 test functions (30 cases) covering legacy & current product. | Add per-agent unit tests (`T-2`), leakage tests for every learner (`T-3`), 200-config safety property test (`T-4`), 30-day seeded learning test (`T-5`), bus tests (`T-6`), LLM number-checker/offline tests (`T-7`), DB migration tests (`T-8`), Docker + `<10s` runtime check (`T-9`), ≥ 80% coverage (`T-10`). | Phases 1–7 |

---

## 4. Proposed Architecture for `src/agents_core`

### 4.1 System & Closed-Loop Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit UI & Headless CLI"] --> ORCH["AdaptiveOrchestrator (max_rounds = 3)"]
    SIM["Closed-Loop Simulator & SimulatedEngineer (Phase 2)"] --> ORCH

    ORCH <--> BUS["MessageBus (InMemory / Swappable Pub-Sub)"]
    ORCH --> REG["AgentRegistry & AgentCards"]

    subgraph CORE["Core Agents (Ported in Phase 1, Upgraded in Phases 2-4)"]
        DQ["Data Quality Agent"]
        FE["Feature Engineering Agent"]
        FC["Forecasting Agent (Ensemble + Conformal)"]
        OPT["Optimization Agent"]
        ACC["Accountability Agent (Promise Calibration)"]
        SAF["Safety Agent (Deterministic Core + Risk Monitor)"]
        AUD["Audit & Memory Agent (Hash Chain)"]
        INS["Insight / Dashboard Agent"]
        REP["Report Agent"]
    end

    subgraph NEW["New Agents (Phases 2-5)"]
        MKT["Market Signal Agent"]
        RSK["Risk & Uncertainty Agent"]
        PREF["Preference Bandit Agent"]
        NEG["Negotiation: Cost / Carbon / Prod + Mediator"]
        DIAG["Diagnosis Agent (Slack LP)"]
        RL["RL Scheduling Agent + QP Projection"]
        COP["Copilot Agent (RAG + Number Checker)"]
        HLT["Drift & Health Monitor Agent"]
    end

    BUS <--> CORE
    BUS <--> NEW

    SAF -- "Deterministic Gate (GR-2: Hard Limits)" --> REL{"Pass All Rules?"}
    REL -- "Yes (ACCEPT)" --> ACC
    REL -- "No (REJECT / Veto)" --> DIAG
    DIAG -- "Minimal Relaxation Proposal (round <= 3)" --> ORCH

    ACC --> AUD
    AUD --> DB[("SQLite Store (runs, steps, episodes, rewards, policies, messages, facts, outcomes, feedback, experiments)")]
    DB --> MEM["AgentMemory (Episodic Recall + Semantic Facts)"]
    MEM --> CORE
    MEM --> NEW

    OUT["Actual Load & Engineer Feedback (Real or Simulated)"] --> REW["Delayed Reward Engine (rewards.py)"]
    REW --> DB
    REW --> LRN["Agent learn() -> PolicyStore (Versioned + Rollback)"]
    LRN --> DB
```

### 4.2 Closed-Loop Execution & Delayed Learning Sequence

```mermaid
sequenceDiagram
    participant U as Engineer / Simulator
    participant O as AdaptiveOrchestrator
    participant B as MessageBus
    participant A as Agents (Forecast, Risk, Mediator, Opt)
    participant S as Safety Agent (Deterministic)
    participant D as SQLite Memory & Store
    participant R as Delayed Reward Engine

    U->>O: Submit Request (data <= D-1, config)
    O->>A: perceive(bus, ctx) -> decide(obs) -> act(decision, ctx)
    A->>B: Publish INFORM / PROPOSAL / CRITIQUE (round 1..k)
    A->>D: Log Episode (agent_episodes)
    A->>S: REQUEST(check candidate schedule)
    alt All hard rules pass (GR-2)
        S->>B: ACCEPT (plus learned risk level)
    else Hard limit violated
        S->>B: REJECT (veto + violated rules)
        O->>A: Trigger Diagnosis + re-plan (if round < max_rounds)
    end
    O->>D: Persist run, steps, messages, hash-chained audit record
    O-->>U: Return recommendation (or BLOCKED / FAILED)

    Note over U,R: Later, when day D actuals & approval arrive
    U->>R: Record actual load + engineer approve/reject (outcomes, feedback)
    R->>D: Compute apply_to_actual realised cost/CO2
    R->>A: reward(episode, outcome) -> store agent_rewards
    R->>A: learn(rewarded_episodes) -> store new version in agent_policies
```

### 4.3 Package & Module Structure (`src/agents_core/`)

```text
src/agents_core/
├── __init__.py                 # Public exports (BaseAgent, AdaptiveOrchestrator, MessageBus, etc.)
├── types.py                    # Dataclasses: Observation, Option, Decision, ActionResult, Episode,
│                               # RewardRecord, Policy, PolicyUpdate, AgentCard, Message, MessageType
├── base.py                     # BaseAgent ABC + default episode/message/exploration helpers
├── bus.py                      # MessageBus ABC + InMemoryMessageBus (persists to agent_messages)
├── memory.py                   # AgentMemory: episodic recall(similar_to, k, before_date) + semantic facts
├── policy.py                   # PolicyStore: versioned CRUD, active pointer, rollback(agent, version)
├── migrations.py               # Versioned SQLite migrations (8 new tables + audit hash columns)
├── registry.py                 # AgentRegistry + AgentCard catalog for UI-1 and UI-9
├── orchestrator.py             # AdaptiveOrchestrator (deps, statuses, fault injection, bounded rounds)
├── rewards.py                  # Delayed reward scoring + batch/online learn() trigger + outcome ingestion
├── simulate.py                 # (Phase 2) Rolling-origin digital twin + SimulatedEngineer + CLI
└── agents/                     # One module per agent (GR-9)
    ├── __init__.py
    ├── data_quality_agent.py   # Phase 1 port (upgraded in Phase 4)
    ├── feature_agent.py        # Phase 1 port (upgraded in Phase 4)
    ├── forecasting_agent.py    # Phase 1 port (upgraded in Phase 2)
    ├── optimization_agent.py   # Phase 1 port (upgraded in Phase 2/3)
    ├── accountability_agent.py # Phase 1 port (upgraded in Phase 2)
    ├── safety_agent.py         # Phase 1 port (deterministic core GR-2; risk monitor in Phase 3)
    ├── audit_memory_agent.py   # Phase 1 port (hash chain + anomaly monitor in Phase 4)
    ├── insight_agent.py        # Phase 1 port (card ranking in Phase 4)
    ├── report_agent.py         # Phase 1 port (role variants in Phase 4)
    └── ...                     # Phases 2–5: market_signal_agent.py, risk_agent.py, preference_agent.py,
                                # cost_agent.py, carbon_agent.py, production_agent.py, mediator_agent.py,
                                # diagnosis_agent.py, rl_agent.py, copilot_agent.py, drift_monitor_agent.py
```

### 4.4 Core Classes & Contracts

1. **`BaseAgent(ABC)` (`src/agents_core/base.py`)**
   - Class/instance attributes: `name: str`, `legacy_name: str`, `version: str`, `depends_on: list[str]`, `role: str`, `learns: bool`, `reward_spec: str`.
   - Runtime dependencies injected by the orchestrator/registry: `memory: AgentMemory`, `policy: Policy`, `bus: MessageBus`.
   - Core lifecycle methods (exact Section 5.1 contract):
     - `perceive(bus, ctx) -> Observation`: reads inbox messages for this agent/round, relevant blackboard keys, and `memory.recall(...)` / `memory.facts(...)` (always passing `before_date=forecast_date` to guarantee `GR-6`).
     - `decide(obs) -> Decision`: evaluates explicit `list[Option]`, picks one with `confidence`, `reason`, and `exploratory: bool` (bounded within safety envelope per `AG-1.5`).
     - `act(decision, ctx) -> ActionResult`: performs domain work (reusing `src/product/*` math/solvers), writes structured outputs to `ctx`, and publishes typed `Message` objects to `bus`.
     - `reward(episode, outcome) -> RewardRecord | None`: computes delayed scalar reward + component breakdown once actuals/feedback exist.
     - `learn(episodes_with_rewards) -> PolicyUpdate | None`: updates `self.policy` parameters when sufficient rewarded evidence exists; persists a new immutable policy version with `parent_version` and `evidence_json`.
     - `explain(decision) -> str`: returns plain-language explanation for UI and Copilot grounding.
   - `card() -> AgentCard`: returns structured metadata for `AG-3.3` / `UI-1`.

2. **`MessageBus(ABC)` & `InMemoryMessageBus` (`src/agents_core/bus.py`)**
   - `MessageType(str, Enum)`: `REQUEST`, `PROPOSAL`, `CRITIQUE`, `ACCEPT`, `REJECT`, `WARN`, `INFORM`.
   - `Message` dataclass: `msg_id`, `run_id`, `round`, `sender`, `receivers: list[str]`, `msg_type: MessageType`, `payload: dict`, `created_utc`.
   - Interface methods: `publish(msg)`, `subscribe(receiver, callback)`, `inbox(run_id, receiver, round=None)`, `history(run_id, msg_type=None, sender=None)`.
   - `InMemoryMessageBus` stores messages in memory in strict sequence order per `run_id` and persists them to `agent_messages` via `store`. Swappable for Redis/RabbitMQ by implementing the same 4 methods (`AG-2.2`).

3. **`AgentMemory` (`src/agents_core/memory.py`)**
   - **Episodic memory:** `recall(similar_to: dict, k: int = 5, before_date: str | None = None) -> list[dict]`. Queries `agent_episodes` left-joined with `agent_rewards` and `runs` for the same agent, filters strictly `runs.forecast_date < before_date` when provided (`GR-6` anti-leakage guard), and scores similarity across `(plant_key, weekday/weekend, month/season, price_spread_bucket, forecast_uncertainty_bucket)`.
   - **Semantic memory:** `facts(key: str | None = None, plant_key: str | None = None)` and `remember_fact(plant_key, fact_key, value, confidence)` backed by `agent_memory_facts`.

4. **`PolicyStore` (`src/agents_core/policy.py`)**
   - Loads the currently `active = 1` row from `agent_policies` for an agent (seeding version `v1` defaults on first use).
   - `commit_update(update: PolicyUpdate)` inserts a new monotonically incremented version (`v2`, `v3`, ...), marks previous active row `active = 0`, marks the new row `active = 1`, and stores `parent_version` + `evidence_json`.
   - `rollback(agent: str, version: str)` validates existence, switches `active = 1` to the requested version, and logs a rollback audit entry without deleting history (`AG-1.3`, `GR-5`).

5. **SQLite Data Model Additions (`src/agents_core/migrations.py`)**
   - All 8 tables from Section 12 plus a `schema_migrations(version INTEGER PRIMARY KEY, name TEXT, applied_utc TEXT)` tracker:
     - `agent_episodes(episode_id PRIMARY KEY, run_id, agent, policy_version, observation_json, options_json, decision_json, confidence, exploratory, created_utc)`
     - `agent_rewards(episode_id PRIMARY KEY, reward, components_json, outcome_source, computed_utc)`
     - `agent_policies(agent, version, params_json, parent_version, evidence_json, created_utc, active, PRIMARY KEY(agent, version))`
     - `agent_messages(msg_id PRIMARY KEY, run_id, seq, round, sender, receivers, type, payload_json, created_utc)`
     - `agent_memory_facts(agent, plant_key, fact_key, value_json, confidence, updated_utc, PRIMARY KEY(agent, plant_key, fact_key))`
     - `outcomes(run_id PRIMARY KEY, forecast_date, actual_load_json, realised_cost, realised_co2, corrections, source, recorded_utc)`
     - `feedback(feedback_id PRIMARY KEY, run_id, reviewer, decision, reason, settings_json, simulated, created_utc)`
     - `experiments(exp_id PRIMARY KEY, name, config_json, seed, started_utc, finished_utc, results_path)`
   - Plus non-destructive `ALTER TABLE runs ADD COLUMN prev_hash TEXT` and `row_hash TEXT` (only if not present) for the tamper-evident audit hash chain (`6.7`), plus indexes on `run_id`, `(agent, created_utc)`, and `(agent, active)`.
   - Every migration runs inside a transaction and preserves all 34 existing rows in `data/app/energy_assistant.db`.

6. **Simulator Blueprint (`src/agents_core/simulate.py` — Built in Phase 2)**
   - **Rolling replay (`AG-4.1`):** Given a plant dataset (≥ 180 days: 60-day warm-up + 120 simulation days) and fixed `seed`, iterates day `D = D_0 .. D_0 + N - 1`, slices history strictly `< D`, runs the `AdaptiveOrchestrator`, reveals day `D` actuals, computes realised metrics via `scheduler.apply_to_actual()`, records `outcomes`, queries `SimulatedEngineer` to record `feedback`, and invokes `rewards.compute_rewards()` + `learn()`.
   - **Simulated Engineer (`AG-4.2`):** Deterministic-seed preference profile (e.g., max acceptable peak-shift %, weekend carbon preference, minimum promised-saving threshold, plus configurable Bernoulli/Gaussian decision noise), explicitly tagged `simulated=1` in `feedback` and clearly badged in the UI.
   - **Isolation:** Each simulation runs against an isolated experiment SQLite DB (or scoped `experiment_id`) so experiments are 100% reproducible (`AG-4.4`, `T-5`) without polluting operational runs unless requested.

---

## 5. File-by-File Plan for Phase 1

**Phase 1 Goal (from Section 14):** Build the agent framework (`BaseAgent`, memory, episodes, rewards, policies, message bus, adaptive orchestrator, new SQLite tables + migrations) and port all 9 existing agents onto the framework, with `T-1`, `T-6`, and `T-8` passing (plus initial `T-2` unit tests and ≥ 80% coverage on `src/agents_core` per `T-10`).

### 5.1 New Files to Create

| File | Responsibility | Requirement IDs |
|---|---|---|
| `src/agents_core/__init__.py` | Package exports and version metadata | `AG-1`, `GR-9` |
| `src/agents_core/types.py` | Typed dataclasses & enums (`Observation`, `Option`, `Decision`, `ActionResult`, `Episode`, `RewardRecord`, `Policy`, `PolicyUpdate`, `AgentCard`, `Message`, `MessageType`) | `AG-1.1`, `AG-2.1`, `AG-3.3`, `GR-9` |
| `src/agents_core/migrations.py` | Versioned idempotent SQLite migrations for all 8 Section-12 tables + hash-chain columns on `runs` + indexes | `Sec 12`, `T-8`, `GR-1` |
| `src/agents_core/policy.py` | `PolicyStore`: seed default policies, versioned commits with `parent_version` & `evidence_json`, `rollback()`, policy history queries | `AG-1.3`, `GR-5` |
| `src/agents_core/memory.py` | `AgentMemory`: episodic `recall(similar_to, k, before_date)` with leakage cutoff, semantic `facts()` / `remember_fact()`, episode persistence | `AG-1.1`, `AG-1.4`, `GR-6` |
| `src/agents_core/bus.py` | `MessageBus` ABC + `InMemoryMessageBus` with sequence ordering, subscriber dispatch, and SQLite `agent_messages` persistence | `AG-2.1`, `AG-2.2`, `T-6` |
| `src/agents_core/base.py` | `BaseAgent` ABC implementing `perceive/decide/act/reward/learn/explain`, `card()`, bounded exploration flag, and run-episode wrapper | `AG-1.1..1.5`, `GR-9` |
| `src/agents_core/registry.py` | `AgentRegistry` storing the 9 ported agents (extensible to Phases 2–5) and returning all `AgentCard` descriptors | `AG-3.3` |
| `src/agents_core/rewards.py` | Delayed reward job (`score_run_episodes`, `run_learning_cycle`, `record_outcome`, `record_feedback`) | `AG-1.2`, `AG-1.3`, `GR-5` |
| `src/agents_core/orchestrator.py` | `AdaptiveOrchestrator` with dependency resolution, `REUSED`/`BLOCKED`/`FAILED`/`SKIPPED` semantics, `fail_agent`, message-bus wiring, episode recording, and bounded re-plan loop scaffolding (`max_rounds=3`) | `AG-3.1`, `AG-3.2`, `GR-1`, `GR-2` |
| `src/agents_core/agents/__init__.py` | Exports default 9-agent registry factory `build_default_registry()` | `AG-3.3` |
| `src/agents_core/agents/data_quality_agent.py` | Port of Data Agent wrapping `validation.validate/assemble` with episodic logging, `INFORM`/`WARN` messages, and Phase-1 baseline reward hook | `6.1`, `AG-1`, `GR-1` |
| `src/agents_core/agents/feature_agent.py` | Port of Feature Agent wrapping `forecast.extend_to/features` with episodic logging & `INFORM` message | `6.2`, `AG-1`, `GR-1` |
| `src/agents_core/agents/forecasting_agent.py` | Port of Forecasting Agent wrapping `forecast.run` with episodic logging, `INFORM(forecast, intervals)` message, and MAE/coverage reward formula | `6.3`, `AG-1`, `GR-1` |
| `src/agents_core/agents/optimization_agent.py` | Port of Optimization Agent wrapping `scheduler.solve/sensitivity` with explicit mode options, `PROPOSAL(schedule)` message, and realised-saving reward formula | `6.4`, `AG-1`, `GR-1` |
| `src/agents_core/agents/accountability_agent.py` | Port of Carbon Accounting Agent wrapping `scheduler.account/hourly_table/apply_to_actual`, `INFORM(accounting)` message, and promise-gap reward hook | `6.5`, `AG-1`, `GR-1` |
| `src/agents_core/agents/safety_agent.py` | Port of Constraint Safety Agent keeping deterministic `scheduler.safety_check` untouched (`GR-2`), emitting `ACCEPT` or `REJECT(veto)` messages | `6.6`, `AG-1`, `GR-2` |
| `src/agents_core/agents/audit_memory_agent.py` | Port of Audit Log Agent persisting `runs`, linking episodes/messages, and computing deterministic audit hash chain | `6.7`, `AG-1`, `GR-1` |
| `src/agents_core/agents/insight_agent.py` | Port of Dashboard Agent emitting view readiness & card order from policy | `6.8`, `AG-1`, `GR-1` |
| `src/agents_core/agents/report_agent.py` | Port of Report Agent wrapping `report.build_pdf/csv/json` with policy-driven variant selection (`engineering` default) | `6.9`, `AG-1`, `GR-1` |
| `tests/test_agents_core.py` | Unit tests for `BaseAgent`, `AgentMemory` (incl. `before_date` anti-leakage check), `PolicyStore` (versioning + rollback), `rewards.py`, `AdaptiveOrchestrator` (bounded rounds), and `decide/reward/learn` for all 9 ported agents | `T-2`, `T-3`, `T-10` |
| `tests/test_message_bus.py` | Delivery, per-run ordering, filtering, SQLite persistence, and bounded-round tests | `T-6` |
| `tests/test_migrations.py` | Copies real `data/app/energy_assistant.db`, runs migrations, asserts all 34 prior runs intact, idempotency, and restart persistence across all 8 new tables | `T-8` |
| `docs/TRACEABILITY.md` | Living matrix mapping every Requirement ID → Files → Tests → Status | `Sec 0`, `Sec 15` |

### 5.2 Existing Files to Modify Minimally in Phase 1

| File | Planned Change | Why (GR-1 Preservation) |
|---|---|---|
| `src/product/store.py` | Call `migrations.apply_migrations(con)` inside `connect()` (cached per DB path so it adds < 1 ms overhead); add thin read/write helper functions for the 8 new tables while leaving all existing function signatures (`save_run`, `get_run`, `save_steps`, `get_steps`, `list_runs`, `set_approval`, `counts`, `save_dataset`, `load_dataset`) unchanged. | Guarantees zero breakage for all 8 existing pages and all 30 existing tests while upgrading any existing DB automatically. |
| `src/product/pipeline.py` | Route `run()` through `AdaptiveOrchestrator` executing the 9 ported `BaseAgent` instances. Keep `Request`, `AGENTS`, `OK`, `InjectedFailure`, `new_run_id()`, `run()`, `revise()`, `day_inputs()`, and the returned dict shape (`run_id`, `status`, `detail`, `steps`) 100% backward-compatible. | Every existing page (`p01`–`p08`) and test (`test_product.py`) transparently exercises the new agent framework, logging episodes and messages on every run. |

No changes to `dashboard/product/*.py`, `src/product/validation.py`, `src/product/forecast.py`, `src/product/scheduler.py`, `src/product/report.py`, or `tests/test_product.py` / `tests/test_pipeline.py` are needed in Phase 1.

---

## 6. Risks, Assumptions & Questions for Approval

### 6.1 Key Risks & Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **Breaking `T-1` (`len(steps) == 9` in `tests/test_product.py`)** when new agents arrive in Phases 2–5 | High | Keep legacy 9-stage step summaries in `agent_steps` for backward compatibility (or gate extra agents via an orchestrator option), while storing full multi-agent execution (all 17+ agents, negotiation rounds, episodes, messages) in `agent_episodes` and `agent_messages`. |
| **Runtime budget (`GR-7`: < 10 s per live run) vs 120-day × 5-plant × 5-seed simulation runtime (`EV-2`, `EV-6`)** | High | Retraining XGBoost + RF + Linear + Quantile on every single day for 3,000 simulated days would take tens of minutes. Mitigation: (a) Forecasting Agent's policy retrains periodically (e.g., every 7 days) + immediately on drift detection (`6.3`), cutting compute ~6× while showcasing genuine drift-triggered retraining; (b) cache feature frames and reuse solver structures (`CVXPY` parameters) in the simulator. |
| **Subtle data leakage via Episodic Memory (`GR-6`)** | High | Enforce an explicit `before_date` cutoff in `AgentMemory.recall()` SQL queries so day `D` can never retrieve episodes, outcomes, or rewards from `>= D`. Verify via dedicated tampering tests (`T-3`) for every learner. |
| **Migration corrupting existing 34-run SQLite database (`T-8`)** | Medium | Never drop or recreate existing tables; use transactional `CREATE TABLE IF NOT EXISTS` and guarded `ALTER TABLE ... ADD COLUMN` checks; test on a fresh temporary copy of `data/app/energy_assistant.db`. |
| **SQLite locking during live UI simulations (`UI-5`)** | Medium | Enable `PRAGMA journal_mode=WAL` and `timeout=30` in `store.connect()`, and run simulations in an isolated experiment DB (or batch writes per simulated day) so Streamlit reads never block. |
| **Safety bypass by learned components (`GR-2`)** | Critical | `SafetyAgent.act()` always executes the unmodified deterministic `scheduler.safety_check()` as a hard gate. The learned risk monitor (Phase 3) writes only to separate `risk_level` / `risk_warnings` fields and cannot alter `status="BLOCKED"`. Enforced by the 200-configuration property test (`T-4`). |

### 6.2 Working Assumptions

1. **Existing `.venv` (Python 3.13.5)** with pinned `deploy/requirements.txt` + `pytest 9.1.1` is the canonical local environment; no new third-party dependencies are required for Phase 1 (`scipy` is already available transitively via `scikit-learn`/`cvxpy` for Phase 6 statistical tests; if `pytest-cov` is needed for `T-10`, we can either use Python's stdlib `trace` or ask before pinning `pytest-cov` in dev requirements).
2. **Offline-first (`GR-4`):** All Phase 1–4 agents run 100% locally with zero network calls or API keys; `data/processed/market_signals_germany.csv` and `data/raw/germany_2018|2019/` are already cached locally.
3. **Sample datasets suffice for `EV-1`/`EV-2`:** All 10 Korean factories have 214 days (2019-03-01 to 2019-09-30) and the steel plant has 365 days — enough for a 60-day warm-up + 120-day rolling evaluation (180 days total) across up to 11 real plants.
4. **Canonical agent names:** Each ported agent exposes both its upgraded name (e.g., `"Data Quality Agent"`, `"Accountability Agent"`) in `AgentCard` / `agent_episodes` and its legacy `step_name` (e.g., `"Data Agent"`, `"Carbon Accounting Agent"`) for `agent_steps` and `fail_agent` compatibility.

### 6.3 Approved Decisions (Team Sign-Off)

1. **Git workflow (Q1):** Fast-forward merge `docker-hosting` into local `main` (never push `main`), create branch `mtech-agents` from `main`, and commit requirements/design docs as the first commit on `mtech-agents`.
2. **`agent_steps` backward compatibility (Q2):** Keep the 9-row `agent_steps` summary by default for `P.run()` so `T-1` passes unchanged; record every agent in `agent_episodes` and `agent_messages`, and pass `enable_extended_agents=True` from the UI and simulator (Agent Execution page displays the full set of agents).
3. **Simulation retrain cadence (Q3):** During rolling simulations, the Forecasting Agent retrains on a weekly schedule plus immediately on drift detection; live single runs from the UI always train fresh on all history `< D`. Documented in experiment configs and docs.
4. **Phase 1 additions (Q4):**
   - **Regression test (Q4a):** Golden baseline captured before refactoring (`steel_plant_2018.csv`, `2018-11-01`, default config); refactored pipeline must match forecast, schedule, cost/CO₂, and safety outputs within `1e-6`.
   - **Tamper-evident hash chain (Q4b):** Backfill `prev_hash`/`row_hash` across all 34 existing runs in `created_utc` order; expose `verify_chain()` with a tamper-detection test.
   - **Honest agent cards (Q4c):** In Phase 1, only `Forecasting Agent` reports `learns=True`.
   - **Dev dependencies (Q4d):** Keep `pytest-cov` in `requirements-dev.txt`, leaving `deploy/requirements.txt` untouched.
   - **Isolated simulation DB (Q4e):** Simulations default to an isolated experiment SQLite database.

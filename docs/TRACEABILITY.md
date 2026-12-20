# Requirement Traceability Matrix — Energy Scheduling Assistant M.Tech Upgrade

> **Branch:** `mtech-agents`  
> **Last Updated:** Phase 6 complete (December 12, 2026)  

Status legend: **Done** (implemented & acceptance tests passing), **Partial** (foundation in place; later-phase behavior pending), **Pending** (scheduled for a future phase).

---

## 1. Ground Rules (Section 4)

| ID | Requirement Summary | Files | Tests | Status |
|---|---|---|---|---|
| GR-1 | Do not break existing behaviour or tests | `src/product/pipeline.py`, `src/product/store.py` | `tests/test_product.py`, `tests/test_pipeline.py`, `tests/test_phase1_regression.py` | **Done** (verified continuously) |
| GR-2 | Deterministic safety layer; no learned override | `src/agents_core/agents/safety_agent.py`, `src/product/scheduler.py` | `tests/test_product.py`, `tests/test_safety_property.py` (`T-4`: 200 random configs + adversarial monitor test) | **Done** |
| GR-3 | Human in the loop; no equipment control | `src/product/store.py`, `dashboard/product/p07_recommendations.py` | `tests/test_product.py`, `tests/test_migrations.py` | **Done** |
| GR-4 | Fully offline-capable; optional LLM with fallback | `src/agents_core/agents/copilot_agent.py`, `dashboard/product/p07_recommendations.py` | `tests/test_copilot_agent.py` (`T-7`: 20 offline questions + hallucination rejection) | **Done** |
| GR-5 | Reproducible: seeds, versioned policies, evidence log | `src/agents_core/policy.py`, `src/agents_core/migrations.py`, `src/agents_core/simulate.py`, `src/agents_core/agents/rl_agent.py` | `tests/test_agents_core.py`, `tests/test_simulator.py`, `tests/test_rl_agent.py` | **Done** |
| GR-6 | No data leakage (`< D` cutoff for all learners & memory) | `src/agents_core/memory.py`, `src/product/forecast.py`, `src/agents_core/agents/*.py` | `tests/test_agents_core.py`, `tests/test_forecasting_agent.py`, `tests/test_rl_agent.py`, `tests/test_phase4_agents.py` | **Done** |
| GR-7 | Full run < 10 s on a laptop; responsive UI | `src/product/pipeline.py` | Measured live: 1.53 s (9-agent) / 3.70 s (20-agent); Docker `T-9` in Phase 7 | **Partial** |
| GR-8 | Prefer existing stack; pin new deps; dev deps separate | `deploy/requirements.txt` (unchanged), `requirements-dev.txt` | — | **Done** |
| GR-9 | Type hints, docstrings, one module per agent, no secrets | `src/agents_core/*.py`, `src/agents_core/agents/*.py` | — | **Done** |
| GR-10 | Honest reporting (negative/neutral results + honest cards) | `src/agents_core/agents/*.py`, `docs/CONTRIBUTIONS.md`, `outputs/experiments/*` | `tests/test_agents_core.py::test_honest_agent_cards_phase5`, `tests/test_experiments.py` | **Done** |

---

## 2. Agent Framework (Section 5)

| ID | Requirement Summary | Files | Tests | Status |
|---|---|---|---|---|
| AG-1.1 | Every agent logs one episode per run in `agent_episodes` | `src/agents_core/base.py`, `src/agents_core/memory.py` | `tests/test_phase1_regression.py`, `tests/test_agents_core.py` | **Done** |
| AG-1.2 | Delayed reward job scores episodes into `agent_rewards` | `src/agents_core/rewards.py` | `tests/test_agents_core.py::test_every_ported_agent_decide_reward_learn_explain` | **Done** |
| AG-1.3 | Versioned `agent_policies` with parent, evidence, and rollback | `src/agents_core/policy.py`, `src/agents_core/rewards.py` | `tests/test_agents_core.py::test_policy_store_versioning_and_rollback` | **Done** |
| AG-1.4 | Memory API: episodic `recall(similar_to, k)` + semantic `facts(key)` | `src/agents_core/memory.py` | `tests/test_agents_core.py::test_memory_recall_similarity_and_no_leakage` | **Done** |
| AG-1.5 | Bounded, safe exploration flagged in episode records | `src/agents_core/types.py`, `src/agents_core/base.py` | `tests/test_agents_core.py::test_extended_agents_toggle_preserves_nine_steps` | **Done** (framework flag; bandit exploration in Phase 2) |
| AG-2.1 | Typed messages (`REQUEST..INFORM`) stored in `agent_messages` | `src/agents_core/types.py`, `src/agents_core/bus.py` | `tests/test_message_bus.py` | **Done** |
| AG-2.2 | Swappable pub/sub `MessageBus` ABC + `InMemoryMessageBus` | `src/agents_core/bus.py` | `tests/test_message_bus.py` | **Done** |
| AG-2.3 | Website sequence view of run message timeline | `dashboard/product/p13_agent_communication.py` (`UI-2`) | Sequence diagram, type/sender/round filters, negotiation highlight | **Done** |
| AG-3.1 | Adaptive orchestrator with conditional re-planning hooks | `src/agents_core/orchestrator.py`, `src/agents_core/agents/risk_agent.py`, `src/agents_core/agents/diagnosis_agent.py`, `src/product/pipeline.py` | `tests/test_message_bus.py`, `tests/test_risk_and_diagnosis.py`, `tests/test_product.py` | **Done** |
| AG-3.2 | Bounded re-plan/negotiation rounds (`max_rounds=3`), logged | `src/agents_core/orchestrator.py` | `tests/test_message_bus.py::test_orchestrator_bounded_replan_rounds` | **Done** |
| AG-3.3 | `AgentRegistry` with honest `AgentCard` per agent | `src/agents_core/registry.py`, `src/agents_core/agents/__init__.py`, `dashboard/product/p12_agent_brain.py` | `tests/test_agents_core.py::test_honest_agent_cards_phase5` (20 agents: 14 learning, 1 deterministic safety core) | **Done** |
| AG-4.1..4.4 | Closed-loop rolling simulator & SimulatedEngineer (isolated DB) | `src/agents_core/simulate.py`, `src/agents_core/sim_engineer_config.json`, `dashboard/product/p09_learning_lab.py` | `tests/test_simulator.py` | **Done** |

---

## 3. Existing Nine Agents Ported & Upgraded (Section 6)

| ID | Agent | Phase 1 Port File | Tests | Status |
|---|---|---|---|---|
| 6.1 | Data Quality Agent | `src/agents_core/agents/data_quality_agent.py` | `tests/test_phase4_agents.py`, `tests/test_phase1_regression.py` | **Done** (repair-method UCB bandit, Isolation Forest second opinion, 0–100 quality score, deterministic FAIL gate) |
| 6.2 | Feature Engineering Agent | `src/agents_core/agents/feature_agent.py` | `tests/test_phase4_agents.py`, `tests/test_phase1_regression.py` | **Done** (candidate >=24h library, per-plant differentiation verified across plants, leakage tested, bandit selection) |
| 6.3 | Forecasting Agent | `src/agents_core/agents/forecasting_agent.py` | `tests/test_forecasting_agent.py`, `tests/test_simulator.py`, `tests/test_phase1_regression.py` | **Done** (5-expert Hedge ensemble, conformal 80%/95% ACI, Page-Hinkley drift + weekly/drift retrain) |
| 6.4 | Optimization Agent | `src/agents_core/agents/optimization_agent.py` | `tests/test_agents_core.py`, `tests/test_phase1_regression.py` | **Partial** (ported; multi-candidate + negotiation in Phase 3) |
| 6.5 | Accountability Agent | `src/agents_core/agents/accountability_agent.py` | `tests/test_accountability_agent.py`, `tests/test_simulator.py`, `tests/test_phase1_regression.py` | **Done** (online ridge promise calibration, 80% confidence band, trust warning, shift-vs-energy split) |
| 6.6 | Safety Agent | `src/agents_core/agents/safety_agent.py` | `tests/test_safety_property.py`, `tests/test_risk_and_diagnosis.py`, `tests/test_phase1_regression.py` | **Done** (deterministic core gate untouched + separate learned risk monitor LOW/MEDIUM/HIGH) |
| 6.7 | Audit & Memory Agent | `src/agents_core/agents/audit_memory_agent.py`, `src/agents_core/migrations.py` | `tests/test_migrations.py`, `tests/test_phase4_agents.py` | **Done** (SHA-256 hash chain + `verify_chain()`, shared memory query API, run anomaly scorer + threshold learning) |
| 6.8 | Insight / Dashboard Agent | `src/agents_core/agents/insight_agent.py` | `tests/test_phase4_agents.py`, `tests/test_phase1_regression.py` | **Done** (adaptive insight-card ranking + one-setting `set_fixed_order(True)` restore) |
| 6.9 | Report Agent | `src/agents_core/agents/report_agent.py`, `src/product/report.py`, `dashboard/product/p08_reports.py` | `tests/test_phase4_agents.py`, `tests/test_product.py` | **Done** (engineering PDF/CSV/JSON, 1-page executive PDF, hash-chained audit pack JSON + role preference learning) |

---

## 4. New Agents (Section 7)

| ID | Agent | Target Phase | Status |
|---|---|---|---|
| 7.1 | Market Signal Agent | Phase 3 | **Done** (`src/agents_core/agents/market_signal_agent.py`, `tests/test_negotiation_and_market.py`) |
| 7.2 | Risk & Uncertainty Agent | Phase 3 | **Done** (`src/agents_core/agents/risk_agent.py`, `tests/test_risk_and_diagnosis.py`, `tests/test_safety_property.py`) |
| 7.3 | Negotiation Agents (Cost, Carbon, Production, Mediator) | Phase 3 | **Done** (`cost_agent.py`, `carbon_agent.py`, `production_agent.py`, `mediator_agent.py`, `tests/test_negotiation_and_market.py`) |
| 7.4 | Preference Learning Agent (Contextual Bandit) | Phase 2 | **Done** (`src/agents_core/agents/preference_agent.py`, `tests/test_preference_agent.py`, `tests/test_simulator.py`) |
| 7.5 | Reinforcement-Learning Scheduling Agent + QP Projection | Phase 5 | **Done** (`src/agents_core/agents/rl_agent.py`, `tests/test_rl_agent.py`, `tests/test_safety_property.py`, `outputs/experiments/phase5_rl_comparison.csv`) |
| 7.6 | Diagnosis Agent (Slack LP) | Phase 3 | **Done** (`src/agents_core/agents/diagnosis_agent.py`, `tests/test_risk_and_diagnosis.py`) |
| 7.7 | Copilot / Explanation Agent (RAG + Number Checker) | Phase 5 | **Done** (`src/agents_core/agents/copilot_agent.py`, `tests/test_copilot_agent.py`, `dashboard/product/p07_recommendations.py`) |
| 7.8 | Drift & Health Monitor Agent | Phase 4 | **Done** (`src/agents_core/agents/drift_monitor_agent.py`, `tests/test_phase4_agents.py`, `dashboard/product/p14_system_health.py`) |

---

## 5. Contributions, Evaluation, Website & Data Model (Sections 9–12)

| ID | Area | Files | Tests | Status |
|---|---|---|---|---|
| C1–C5 | Five original contributions + verified 12-paper related-work table | `experiments/run_all.py`, `docs/CONTRIBUTIONS.md`, `outputs/experiments/*` | `tests/test_experiments.py` (C1–C5 CSVs, JSON manifest, 6 PNG figures) | **Done** |
| EV-1..EV-7 | 5-plant × 5-seed × 120-day rolling eval, baselines, ablations, paired Wilcoxon | `experiments/run_all.py`, `outputs/experiments/ev3_baselines.csv`, `ev5_ablations.csv`, `ev6_wilcoxon_stats.csv` | `tests/test_experiments.py`, reproduced via `python -m experiments.run_all` | **Done** |
| UI-1 | Agent brain (new) | `dashboard/product/p12_agent_brain.py`, `dashboard/app.py` | Cards, memory (episodes + facts), policy version/params, reward history, one-click rollback | **Done** |
| UI-2 | Agent communication (new) | `dashboard/product/p13_agent_communication.py`, `dashboard/app.py` | Sequence diagram, type/sender/round filters, negotiation highlighting | **Done** |
| UI-3 | Negotiation & trade-offs (new) | `dashboard/product/p10_negotiation.py`, `dashboard/app.py` | Pareto front, Nash point, transcript, Safety veto, Diagnosis fixes on BLOCKED runs | **Done** |
| UI-4 | Risk & uncertainty (new) | `dashboard/product/p11_risk_uncertainty.py`, `dashboard/app.py` | 20-scenario fan, nominal vs robust, price-of-robustness curve, risk monitor | **Done** |
| UI-5 | Learning lab / simulator (new) | `dashboard/product/p09_learning_lab.py`, `dashboard/app.py`, `src/agents_core/sim_engineer_config.json` | Approved saving, saving vs approval trade-off, `|cov - 80|`, `test_simulator.py` | **Done** |
| UI-7 | System health (new) | `dashboard/product/p14_system_health.py`, `dashboard/app.py` | PSI drift, failure rates, solver latency, hash-chain verification, active policies | **Done** |
| UI-9 | Agent execution (update) | `dashboard/product/p03_agent_execution.py` | Dependency + dashed MessageBus edges, round labels, honest learning/memory/reward table | **Done** |
| UI-8 | Recommendations (update: calibrated promise, adaptive cards, preference suggestion, grounded Copilot) | `dashboard/product/p07_recommendations.py`, `dashboard/product/p01_overview.py` | `tests/test_copilot_agent.py`, `py_compile`, works on COMPLETED/BLOCKED/FAILED (`UI-10`) | **Done** |
| UI-6 | Contributions page (new: C1–C5, baselines, Wilcoxon, ablations, RL, verified related work) | `dashboard/product/p15_contributions.py`, `dashboard/app.py` | `tests/test_experiments.py` (`py_compile`), reads directly from `outputs/experiments/experiment_summary.json` | **Done** |
| Sec 12 | 8 new SQLite tables + non-destructive migrations + hash chain | `src/agents_core/migrations.py`, `src/product/store.py` | `tests/test_migrations.py` | **Done** |

---

## 6. Testing & Acceptance Criteria (Section 13 + Phase 1 Additions)

| ID | Acceptance Criterion | Test File(s) | Status |
|---|---|---|---|
| T-1 | All existing tests pass unchanged | `tests/test_product.py`, `tests/test_pipeline.py` (30 passed) | **Done** |
| T-2 | Unit tests for `decide()`, `reward()`, `learn()` per agent | `tests/test_agents_core.py`, `tests/test_forecasting_agent.py`, `tests/test_accountability_agent.py`, `tests/test_preference_agent.py`, `tests/test_risk_and_diagnosis.py`, `tests/test_negotiation_and_market.py`, `tests/test_phase4_agents.py`, `tests/test_rl_agent.py`, `tests/test_copilot_agent.py` | **Done** (all 20/20 agents tested) |
| T-3 | Leakage tests for every learner & episodic memory | `tests/test_agents_core.py`, `tests/test_forecasting_agent.py`, `tests/test_accountability_agent.py`, `tests/test_preference_agent.py`, `tests/test_simulator.py`, `tests/test_negotiation_and_market.py`, `tests/test_phase4_agents.py`, `tests/test_rl_agent.py` | **Done** (all learners & memory verified `< D`) |
| T-4 | Safety property test (200 random configs × every proposer) | `tests/test_safety_property.py` (Nominal LP/MILP, Robust Risk, Nash Negotiation, RL+QP + adversarial GR-2 monitor test) | **Done** (0 violations across all 4 proposers) |
| T-5 | Seeded 30-day learning test (policy changes, non-decreasing trend, reproducibility) | `tests/test_simulator.py` | **Done** (Phase 2 learners) |
| T-6 | Message bus delivery, per-run ordering, persistence, bounded rounds | `tests/test_message_bus.py` | **Done** |
| T-7 | LLM number-checker & offline fallback tests | `tests/test_copilot_agent.py` (20 offline questions grounded + hallucinating LLM rejected + live CVXPY what-if) | **Done** |
| T-8 | Migration on copy of current DB + restart persistence on all new tables | `tests/test_migrations.py` | **Done** |
| T-9 | Docker build, health check, full run < 10 s | Planned: Phase 7 | **Pending** |
| T-10 | Coverage >= 80% for `src/agents_core` and new agents | Verified via `pytest --cov=src/agents_core` (94% total across 4,298 stmts; every module >= 80%) | **Done** |
| Q4a | Pre-refactor regression test (steel, `2018-11-01`, within `1e-6`) | `tests/test_phase1_regression.py` | **Done** |
| Q4b | Hash-chain backfill across 34 runs + `verify_chain()` tamper detection | `tests/test_migrations.py` | **Done** |
| Q4c | Honest agent cards (`learns=True` only for Forecasting in Phase 1) | `tests/test_agents_core.py` | **Done** |
| Q4d | `pytest-cov` pinned in `requirements-dev.txt`, not `deploy/requirements.txt` | `requirements-dev.txt`, `deploy/requirements.txt` | **Done** |

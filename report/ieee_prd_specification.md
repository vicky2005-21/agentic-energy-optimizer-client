# Product Requirements Document (PRD): Industrial Energy Optimization System

**Document Standard:** ISO/IEC/IEEE 29148:2018 / IEEE Std 830-1998  
**Document Identifier:** PRD-ENGR295A-AIEO-V2.0  
**Project Title:** AI-Driven Day-Ahead Energy Scheduling, Multi-Objective Decarbonization, and Binding-Constraint Attribution  
**Author / Principal Investigator:** Avinash (@vignesh)  
**Organization / Industry Partner:** Vertex Digital Solutions  
**Academic Course:** Graduate Master's Project (ENGR 295A)  
**Status:** Approved / Conference Baseline  
**Date:** October 13, 2026  

---

## 1. Executive Summary & Purpose

This document specifies the system, functional, and non-functional requirements for the **AI-Based Industrial Energy Optimization System (Version 2.0)**. 

The software system provides day-ahead electrical load forecasting and multi-objective schedule optimization for energy-intensive industrial process plants (specifically continuous and batch chemical manufacturing facilities). The core objective is to shift flexible electrical load away from peak-tariff and high-carbon hours into cheaper, cleaner periods, subject to seven strict physical, contractual, and policy operating limits.

The software is designed as a **supervisory decision-support system (human-in-the-loop)**. It does not exert direct autonomous control over plant PLCs or distributed control systems (DCS), but outputs mathematically verified schedules for engineering review and audit.

---

## 2. Scope and Boundaries

### 2.1 In-Scope Capabilities
* Day-ahead (24-hour horizon) hourly load forecasting without temporal feature leakage.
* Convex multi-objective linear programming minimizing normalized cost and Scope 2 carbon emissions.
* Independent post-optimization safety verification enforcing seven operational constraint families.
* Automated binding-constraint attribution using linear programming duality theory and counterfactual relaxations.
* Decomposition of cost and emissions savings into true temporal shifting benefits versus energy reduction benefits.
* Immutable, cryptographic audit logging with SHA-256 parameter fingerprinting.
* Interactive 8-page Streamlit dashboard for operator review, manual override, and scenario analysis.
* Comprehensive empirical evaluation over 34,589 hours of data and 285 test days.

### 2.2 Out-of-Scope (Non-Goals)
* **Direct Closed-Loop Equipment Modulation:** The system recommends; certified human operators approve.
* **Autonomous LLM Agents:** The 9 pipeline "agents" are modular, deterministic software modules passing artifacts, not stochastic Large Language Model agents.
* **Proprietary Plant SCADA Claims:** The base electrical load uses empirical telemetry rescaled to plant capacity, while chemical process layers and tariffs are simulated for benchmark reproducibility.

---

## 3. User Personas and Stakeholder Requirements

| Persona | Role | Primary Objective | Critical System Requirement |
| :--- | :--- | :--- | :--- |
| **Plant Energy Scheduler** | Operations | Generate tomorrow's hour-by-hour equipment schedule. | Interactive date selection, weight adjustment ($\alpha, \beta$), immediate visual schedules, and $< 100$ ms solve latency. |
| **Process Safety Engineer** | Safety / Compliance | Guarantee equipment limits are never breached. | Independent verification agent, clear safety margins (kW), zero false negatives on violations. |
| **Plant General Manager** | Management | Justify energy flexibility investments and buffer sizing. | Binding-constraint attribution showing dollar and carbon savings unlocked by relaxing specific limits. |
| **Sustainability / ESG Auditor** | Compliance | Audit reported Scope 2 emissions abatement. | Honest accounting isolating shifting from volume reduction; tamper-evident SHA-256 audit log. |
| **Academic Supervisor / Examiner**| Evaluation | Verify scientific reproducibility and theoretical novelty. | One-command pipeline re-execution (`python run_pipeline.py`), 15 automated unit tests, open reporting of met/unmet targets. |

---

## 4. System Architecture & 9-Stage Modular Pipeline

The system adopts a decoupled, artifact-driven pipeline architecture:

```
[ Raw / Scaled UCI Signal ]
            │
            ▼
   (1) Data Agent          ──► Builds clean dataset (34,589 hours)
            │
            ▼
   (2) Feature Agent       ──► Builds lag/rolling features (>= 24 h; zero leakage)
            │
            ▼
   (3) Forecasting Agent   ──► Walk-forward cross-validation; trains XGBoost & LR
            │
            ▼
   (4) Optimization Agent  ──► Solves 24-h LP; computes duals & counterfactual relaxations
            │
            ▼
   (5) Constraint Safety   ──► Independent re-verification of all 7 operating limits
            │                      └─── [FAIL: Retry with reduced shift fraction (<= 3)]
            ▼
   (6) Carbon Accounting   ──► Decomposes shifting savings vs. energy reduction savings
            │
            ▼
   (7) Audit Log Agent     ──► Immutable append-only log with cryptographic input hash
            │
            ▼
   (8) Dashboard Agent     ──► Interactive 8-page Streamlit review interface
            │
            ▼
   (9) Report Agent        ──► Automated generation of results, figures, and summaries
```

---

## 5. Functional Requirements Specification (IEEE 29148 Standard)

| Req ID | Component | Requirement Description | Verification Method |
| :--- | :--- | :--- | :--- |
| **FR-01** | **Data Ingestion** | The system shall ingest the raw UCI power dataset from `data/raw/household_power_consumption.txt` if present, clean missing/duplicate timestamps, resample to hourly intervals, and rescale the mean load to facility capacity ($900\text{ kWh/h}$). If absent, it shall generate synthetic base load curves. | Test & Inspection (`test_dataset_is_clean`) |
| **FR-02** | **Simulated Layers** | The system shall generate diurnal ambient temperature, 3-state production modes, continuous/batch load decompositions, TOU tariffs ($0.065 to $0.185/kWh), and grid carbon curves (120 to 470 $\text{g } CO_2/\text{kWh}$). | Analysis |
| **FR-03** | **Anti-Leakage Features**| All lag features ($t-24, t-48, t-168$) and rolling mean statistics must use observations at least 24 hours old. Contemporaneous process variables shall be excluded. | Test (`test_no_feature_leakage`) |
| **FR-04** | **Walk-Forward ML** | The system shall train Linear Regression and XGBoost models using expanding-window walk-forward validation (5 folds) strictly within the 80% training set. | Test (`test_xgboost_beats_baselines`) |
| **FR-05** | **Multi-Objective LP** | The solver shall minimize $J(\mathbf{x}) = \alpha \frac{C(\mathbf{x})}{C_{\text{base}}} + \beta \frac{E(\mathbf{x})}{E_{\text{base}}}$, where $\alpha, \beta \ge 0$ and $\alpha + \beta = 1$. | Analysis & Demonstration |
| **FR-06** | **Operating Limits** | The schedule $\mathbf{x}$ must satisfy all 7 constraints: min operating load, max operating load, peak cap, ramp limit, shiftable load share ($20\%$), daily energy budget ($+2\%$), and production preservation ($-2\%$). | Test (`test_optimizer_respects_all_constraints`) |
| **FR-07** | **Safety Verification** | An independent safety agent must evaluate schedule feasibility using raw arrays. If any check fails, it shall scale down $f_{\text{shift}}$ by 20% and retry up to 3 times. | Test (`test_checker_catches_a_bad_schedule`) |
| **FR-08** | **Duality Attribution** | For each constraint, the engine shall compute mathematical duals ($\lambda$) and calculate counterfactual savings from a 10% relaxation step (1% for daily energy bands). Spurious degeneracy noise must be zeroed. | Test (`test_duals_match_counterfactuals`) |
| **FR-09** | **Honest Accounting** | The system shall decompose gross savings into temporal shifting savings versus energy reduction savings, and compute a strict energy-neutral benchmark ($\delta = 0.0$). | Test (`test_savings_decomposition_adds_up`) |
| **FR-10** | **Immutable Audit Log**| Every execution shall append an immutable record to `outputs/audit_logs/audit_log.csv` containing a real-clock UTC ID, SHA-256 input hash, seed, parameters, and constraint verdicts. | Test (`test_audit_log_is_append_only`) |
| **FR-11** | **Multi-Day Study** | The system shall evaluate all 285 test days across 5 weightings, the energy-neutral case, and a rule-based peak-shaving heuristic. | Demonstration |
| **FR-12** | **Reporting Engine** | The system shall programmatically generate markdown summaries and diagnostic plots directly from CSV artifacts. | Inspection |

---

## 6. Non-Functional Requirements (NFR)

* **NFR-01: Performance & Latency:** The optimization solver must solve the 24-hour linear program in less than 100 milliseconds per day. *(Observed: 3.41 ms with HiGHS; 5.0 ms with Clarabel).*
* **NFR-02: Safety Reliability:** Under all validated operating conditions, the solver must produce zero constraint violations across 100% of test days. *(Observed: 100.0% clean pass rate).*
* **NFR-03: Deterministic Reproducibility:** Fixed random seeds (`seed=42`) must guarantee identical outputs for identical inputs across platforms.
* **NFR-04: Explainability:** The system must provide human-interpretable shadow prices and financial attributions for every active limit.
* **NFR-05: Portability:** The software must run seamlessly across standard POSIX environments (macOS Apple Silicon, Linux, Docker).

---

## 7. Mathematical Model and Constraint Bounds

$$\min_{\mathbf{x} \in \mathbb{R}^{24}_{\ge 0}} \quad J(\mathbf{x}) = \alpha \cdot \frac{\mathbf{p}^T \mathbf{x}}{\mathbf{p}^T \mathbf{b}} + \beta \cdot \frac{\mathbf{e}^T \mathbf{x}}{\mathbf{e}^T \mathbf{b}}$$

Subject to:
1. $\mathbf{x} \ge \mathbf{L}_{\min}$ (Minimum operating threshold: $0.90 \cdot P_{01}$)
2. $\mathbf{x} \le \mathbf{L}_{\max}$ (Maximum electrical capacity: $1.15 \cdot P_{98}$)
3. $\mathbf{x} \le P_{\text{cap}} \cdot \mathbf{1}$ (Contractual demand cap: $P_{98}$)
4. $|x_t - x_{t-1}| \le \Delta R_{\max} \quad \forall t \in \{2, \dots, 24\}$ (Equipment ramp limit: $1.05 \cdot \text{max historical ramp}$)
5. $(1 - f_{\text{shift}}) \mathbf{b} \le \mathbf{x} \le (1 + f_{\text{shift}}) \mathbf{b}$ (Shiftable capacity: $f_{\text{shift}} = 0.20$)
6. $\mathbf{1}^T \mathbf{x} \le (1 + \delta) \mathbf{1}^T \mathbf{b}$ (Daily energy budget ceiling: $\delta = 0.02$)
7. $\mathbf{1}^T \mathbf{x} \ge (1 - \delta) \mathbf{1}^T \mathbf{b}$ (Production preservation floor: $\delta = 0.02$)

---

## 8. Dashboard Specification & Visual Placement Guide

The Streamlit web application comprises eight dedicated pages. When preparing the project report, academic paper, or presentation slides, use the following visual mapping:

| Figure # | Dashboard Page | Recommended Screenshot Content | Key Visual Features to Highlight |
| :---: | :--- | :--- | :--- |
| **Figure 1** | **Page 1: Project Overview** | Pipeline Process Flow & Readiness Table | The 9-stage sequence, artifact status flags, and data provenance disclaimer. |
| **Figure 2** | **Page 2: Dataset Overview** | Hourly Load & Pricing Profiles | The diurnal solar dip in carbon intensity vs. evening peak electricity tariff curves. |
| **Figure 3** | **Page 3: Forecasting Results** | Actual vs. Predicted Time Series | XGBoost tracking peak load over a 7-day test window and feature importance bar chart. |
| **Figure 4** | **Page 4: Optimization Recommendation** | Baseline vs. Optimized Schedule | Blue baseline load vs. green optimized schedule with color-coded price/carbon heatmap strips. |
| **Figure 5** | **Page 4 (Bottom View)** | Binding Constraints & Conference Extensions | Dual shadow prices, counterfactual savings table, shiftable share sensitivity, and HiGHS solver benchmark. |
| **Figure 6** | **Page 5: Carbon Accounting** | Accounting Decomposition Card | Shifting cost/CO2 savings cleanly isolated from volume reduction savings. |
| **Figure 7** | **Page 6: Constraint Safety** | Constraint Safety Verification Matrix | Green PASS badges across all 7 checks with observed values and safety margins. |
| **Figure 8** | **Page 7: Audit Log** | Immutable Audit Log & Run Details | Real-clock UTC Run IDs, SHA-256 cryptographic input hashes, and filterable history. |
| **Figure 9** | **Page 8: Final Summary** | Headline Scorecard & Scenario Comparison | Grouped bar chart comparing the 7 scenarios against rule-based peak shaving. |
| **Figure 10**| **Page 8 (Bottom View)** | Proposal Target Evaluation Matrix | Honest reporting of Met vs. Not Met targets against academic literature benchmarks. |

---

## 9. Verification & Traceability Matrix

| Requirement | Test Function in `tests/test_pipeline.py` | Primary Output Artifact | Status |
| :--- | :--- | :--- | :---: |
| FR-01, FR-02 | `test_dataset_is_clean()` | `data/processed/final_energy_process_dataset.csv` | **PASS** |
| FR-03 | `test_no_feature_leakage()` | `data/processed/model_features.csv` | **PASS** |
| FR-04 | `test_test_set_is_after_training_set()`, `test_xgboost_beats_baselines()` | `outputs/metrics/model_metrics.csv` | **PASS** |
| FR-05, FR-06 | `test_optimizer_respects_all_constraints()` | `outputs/optimization/optimized_schedule.csv` | **PASS** |
| FR-07 | `test_checker_catches_a_bad_schedule()` | `outputs/optimization/constraint_report.csv` | **PASS** |
| FR-08 | `test_duals_match_counterfactuals()` | `outputs/optimization/binding_constraint_attribution.csv` | **PASS** |
| FR-09 | `test_savings_decomposition_adds_up()`, `test_energy_neutral_mode_conserves_energy()` | `outputs/optimization/carbon_accounting_summary.csv` | **PASS** |
| FR-10 | `test_audit_log_is_append_only()` | `outputs/audit_logs/audit_log.csv` | **PASS** |
| FR-11 | Integration via `run_pipeline.py` | `outputs/optimization/multi_day_results.csv` | **PASS** |
| FR-12 | `report_agent.write_summary()` | `report/results_summary.md` | **PASS** |

---

## 10. Conclusion and Approval Sign-Off

The system satisfies all functional, architectural, safety, and traceability requirements specified in this document. All 15 unit tests pass deterministically. The software is certified ready for graduate project examination (ENGR 295A) and IEEE conference paper submission.

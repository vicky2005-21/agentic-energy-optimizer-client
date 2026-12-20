# Day-Ahead Load Forecasting, Multi-Objective Scheduling, and Binding-Constraint Attribution for Industrial Energy Optimization

**Course:** Master's Project (ENGR 295A)  
**Author:** Avinash  
**Industry Partner / Deliverer:** Vertex Digital Solutions  
**Date:** October 13, 2026  

---

## Abstract
Industrial chemical plants are among the most energy- and carbon-intensive facilities in the modern manufacturing sector. Despite significant fluctuations in day-ahead electricity prices and time-varying grid carbon emissions, operational scheduling is frequently performed via heuristic or static schedules rather than dynamic optimization. This paper presents a comprehensive, modular 9-stage decision-support framework for day-ahead chemical process energy optimization. The system couples leakage-free day-ahead machine learning load forecasting (XGBoost and Linear Regression evaluated via expanding-window walk-forward validation) with a multi-objective linear programming scheduler that minimizes a normalized trade-off between energy costs and Scope 2 carbon emissions. An independent constraint safety agent verifies schedules against seven physical, contractual, and policy operating limits, enforcing a closed-loop retry mechanism prior to logging into an immutable, hash-verified audit log. As an original theoretical contribution, the framework introduces an automated *binding-constraint attribution engine* that leverages dual shadow prices and counterfactual relaxations to identify which operational limits restrict cost and carbon savings. Evaluated over 34,589 hours of empirical power data and 285 test days, the system achieves a median solver runtime of 5 ms, 100% constraint safety compliance, a 7.5% maximum cost reduction, and 134 kg/day of $CO_2$ abatement under strict energy-neutral shifting.

---

## 1. Introduction & Motivation
Energy management in process industries represents a multi-billion dollar opportunity for cost reduction and industrial decarbonization. In continuous and batch chemical manufacturing facilities, operations such as heating, compression, electrolysis, and separation consume significant electric power. Historically, production schedules have prioritized throughput maximization and operational conservatism, maintaining uniform load profiles regardless of grid conditions.

With the proliferation of renewable generation (solar and wind), wholesale power grids experience pronounced diurnal volatility:
1. **Price Volatility:** Time-of-use (TOU) and real-time locational marginal prices exhibit high peak rates during evening hours and steep troughs during solar irradiance midday.
2. **Carbon Intensity Fluctuations:** Marginal grid emissions ($\text{g } CO_2/\text{kWh}$) vary dynamically depending on whether coal, natural gas, or renewable generation meets marginal load.

Shifting even a fraction of flexible industrial load from peak-price/carbon periods to off-peak periods yields significant financial and environmental benefits. However, implementing industrial load-shifting faces three major barriers:
* **Operating Constraints:** Chemical plants operate under strict physical equipment thresholds, thermal ramp rates, and batch duration requirements. Breaking a limit risks asset degradation or unplanned downtime.
* **Forecast Uncertainty & Leakage:** Optimizing schedules day-ahead requires reliable load forecasts without contaminating models with same-day process telemetry.
* **Lack of Attribution & Auditability:** Traditional black-box optimization tools fail to explain *why* greater savings were not achieved and do not maintain verifiable audit trails required by industrial safety supervisors.

To address these challenges, this project develops an auditable, constraint-guaranteed energy scheduling assistant designed for supervisory human-in-the-loop operation.

---

## 2. System Architecture & The 9-Stage Pipeline
The architecture consists of nine decoupled, reproducible pipeline stages that communicate via standardized file interfaces:

```
[ Raw / Generated Signal ]
           │
           ▼
   (1) Data Agent          ──► Builds clean hourly dataset (UCI / Process features)
           │
           ▼
   (2) Feature Agent       ──► Builds strictly lagged features (>= 24 h; no leakage)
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

Each stage operates deterministically with fixed random seeds (`seed=42`), allowing single-command re-execution and complete reproducibility.

---

## 3. Mathematical Optimization Formulation

### 3.1 Objective Function
For each 24-hour day $d$, the scheduler determines the hourly scheduled load vector $\mathbf{x} = [x_1, x_2, \dots, x_{24}]^T \in \mathbb{R}^{24}_{\ge 0}$ that minimizes a convex combination of normalized electricity cost and normalized carbon emissions:

$$\min_{\mathbf{x}} \quad J(\mathbf{x}) = \alpha \cdot \frac{C(\mathbf{x})}{C_{\text{base}}} + \beta \cdot \frac{E(\mathbf{x})}{E_{\text{base}}}$$

Where:
* $C(\mathbf{x}) = \sum_{t=1}^{24} p_t \cdot x_t$ is total daily electricity cost (USD), with $p_t$ denoting hourly electricity price ($/kWh).
* $E(\mathbf{x}) = \sum_{t=1}^{24} e_t \cdot x_t \cdot 10^{-3}$ is total daily carbon emissions (kg $CO_2$), with $e_t$ denoting hourly grid carbon intensity ($\text{g } CO_2/\text{kWh}$).
* $C_{\text{base}} = \sum_{t=1}^{24} p_t \cdot b_t$ and $E_{\text{base}} = \sum_{t=1}^{24} e_t \cdot b_t \cdot 10^{-3}$ normalize cost and emissions relative to the baseline schedule $\mathbf{b} = [b_1, \dots, b_{24}]^T$.
* $\alpha, \beta \ge 0$ are user-specified preference weights subject to normalization $\alpha + \beta = 1$.

### 3.2 Operating Constraints
The scheduled load $\mathbf{x}$ is subject to seven distinct operational constraint families:

1. **Minimum Operating Load (Physical):**  
   $$x_t \ge L_{\min, t} \quad \forall t \in \{1, \dots, 24\}$$  
   Ensures base continuous equipment (reactors, compressors) maintain minimum critical circulation.

2. **Maximum Operating Load (Physical):**  
   $$x_t \le L_{\max, t} \quad \forall t \in \{1, \dots, 24\}$$  
   Prevents electrical transformer and feeder overload ($1.15 \times P_{98}$).

3. **Peak Demand Cap (Contractual):**  
   $$x_t \le P_{\text{cap}} \quad \forall t \in \{1, \dots, 24\}$$  
   Restricts load to the utility contractual peak cap ($P_{98}$ of historical load).

4. **Ramp Rate Limit (Physical):**  
   $$|x_t - x_{t-1}| \le \Delta R_{\max} \quad \forall t \in \{2, \dots, 24\}$$  
   Prevents thermal and mechanical stress on boilers and motors ($1.05 \times$ max historical hourly ramp).

5. **Shiftable Load Bound (Operational Flexibility):**  
   $$|x_t - b_t| \le f_{\text{shift}} \cdot b_t \quad \forall t \in \{1, \dots, 24\}$$  
   Limits load movement to flexible capacity ($f_{\text{shift}} = 0.20$, representing batch processing flexibility).

6. **Daily Energy Budget (Upper Policy Band):**  
   $$\sum_{t=1}^{24} x_t \le (1 + \delta) \sum_{t=1}^{24} b_t$$  
   Restricts total daily energy consumption within allowable tolerance ($\delta = 0.02$).

7. **Production Preservation (Lower Policy Band):**  
   $$\sum_{t=1}^{24} x_t \ge (1 - \delta) \sum_{t=1}^{24} b_t$$  
   Ensures production volume is preserved by restricting total daily energy drop ($\delta = 0.02$).

---

## 4. Binding-Constraint Attribution (Original Research Contribution)
A fundamental limitation of traditional mathematical optimization in industrial management is the "black-box" nature of optimal solutions. When an operator asks *"Why did we only achieve a 5% saving instead of 15%?"*, standard solvers provide no direct explanation.

This project implements an automated **Binding-Constraint Attribution Engine** leveraging duality theory and counterfactual relaxations:
1. **Dual Identification:** For each constraint family $k$, the solver extracts the dual variable (Lagrange multiplier $\lambda_k$). If $\lambda_k > 10^{-6}$, constraint $k$ is classified as *active/binding*.
2. **Counterfactual Relaxation:** The engine relaxes each active constraint by a 10% margin (1% for daily energy bands) and re-solves the linear program:
   $$\Delta J_k = J^*(\mathbf{x}_{\text{base}}) - J^*(\mathbf{x}_{\text{relaxed}, k})$$
3. **Value Decomposition:** The additional potential savings unlocked by relaxation are decomposed into marginal dollar savings ($\Delta \text{Cost}_k$) and marginal emissions abatement ($\Delta CO_{2, k}$).

This provides plant managers with concrete financial justification for capital equipment investments (e.g., expanding thermal storage to widen the shiftable load fraction).

---

## 5. Honest Carbon & Cost Accounting
A common pitfall in energy optimization literature is claiming "load shifting" savings that actually result from simply reducing total energy consumption. Under a $\pm 2\%$ energy band, an optimizer can lower total energy by 2%, masquerading production loss as scheduling efficiency.

To maintain scientific integrity, the accounting engine decomposes total savings into orthogonal components:

$$\text{Total Savings} = \text{Savings from Temporal Shifting} + \text{Savings from Energy Volume Change}$$

Where:
* **Energy-Neutral Benchmark ($\delta = 0.0$):** Exactly enforces $\sum x_t = \sum b_t$. Savings achieved under this scenario are derived purely from shifting load between hours.
* **Volume Change Component:** Explicitly isolated and reported separately so savings are never overstated.

---

## 6. Experimental Setup & Results

### 6.1 Data Provenance
* **Empirical Energy Signal:** Individual Household Electric Power Consumption dataset from the UCI Machine Learning Repository (34,589 hourly records from December 2006 to November 2010), scaled to an industrial mean capacity of 900 kWh/hour.
* **Simulated Plant Signals:** Ambient temperature, 3-state production modes, continuous vs. batch decomposition, TOU tariffs ($0.065 to $0.185/kWh), and grid emissions (120 to 470 $\text{g } CO_2/\text{kWh}$).

### 6.2 Day-Ahead Forecasting Performance
Evaluated across a chronological split (80% training = 27,518 hours; 20% test = 6,880 hours) using expanding-window walk-forward validation:

| Model | Feature Architecture | Role | MAE (kWh) | RMSE (kWh) | MAPE (%) | $R^2$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Naive Yesterday** | Same hour $t-24$ | Baseline | 393.4 | 591.9 | 48.75% | -0.175 |
| **Naive Last Week** | Same hour $t-168$ | Baseline | 434.1 | 627.4 | 58.80% | -0.321 |
| **Linear Regression** | Process-Aware | Primary | 342.8 | 469.6 | 48.75% | 0.260 |
| **XGBoost** | Process-Aware | Primary | **324.5** | **455.7** | **45.44%** | **0.303** |
| **XGBoost (Ablation)**| Uniform Lags | Ablation | 323.2 | 453.0 | 45.74% | 0.311 |

**Analysis:** XGBoost demonstrates significant predictive superiority over naive persistence baselines, reducing RMSE by 27.4%. In feature ablation, the process-aware decomposition performed within 0.6% of uniform lags, demonstrating that complex feature recipes do not outperform standard lag structures on this load signal.

### 6.3 Multi-Day Optimization Performance (285 Test Days)
Evaluated across all 285 days in the chronological test set:

| Scenario | Weight ($\alpha, \beta$) | Cost Saving (%) | $CO_2$ Reduction (%) | Shifting Cost Saving (%) | Shifting $CO_2$ Saving (%) | Constraint Pass Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cost Only** | $(1.0, 0.0)$ | **7.52%** | 1.85% | 5.52% | -0.15% | **100.0%** |
| **Cost Heavy** | $(0.75, 0.25)$| 7.45% | 2.22% | 5.45% | 0.22% | **100.0%** |
| **Balanced** | $(0.5, 0.5)$ | 6.85% | 3.20% | 4.85% | 1.20% | **100.0%** |
| **Carbon Heavy** | $(0.25, 0.75)$| 5.72% | 3.87% | 3.72% | 1.87% | **100.0%** |
| **Carbon Only** | $(0.0, 1.0)$ | 3.70% | **4.13%** | 1.70% | **2.13%** | **100.0%** |
| **Energy-Neutral**| $(0.5, 0.5), \delta=0$ | 5.14% | 1.31% | **5.14%** | **1.31%** | **100.0%** |
| **Rule Comparator**| Peak-Shaving Heuristic| 3.45% | 0.45% | 3.45% | 0.45% | 92.6% |

**Key Takeaways:**
1. **Pareto Dominance:** Sweeping $\alpha$ and $\beta$ yields a clear, monotonic Pareto frontier between financial savings and emissions abatement.
2. **Superiority over Heuristics:** The mathematical optimizer nearly doubles the cost savings of rule-based peak-shaving (7.5% vs. 3.5%) while achieving 100% constraint safety (the heuristic violated limits on 7.4% of days).
3. **Solver Speed:** The median linear programming solve time was **5 ms per day**, supporting real-time operational deployment.

---

## 7. Status Against Proposal Targets

| Target | Proposed Goal | Observed Result | Status | Scientific Assessment |
| :--- | :---: | :---: | :---: | :--- |
| **Constraint Violations** | 0% violations | 100% Clean (0% violations) | **Met** | Perfect safety adherence over 285 consecutive test days. |
| **Solver Latency** | $< 100$ ms | 5 ms median | **Met** | 20x faster than real-time threshold requirement. |
| **Carbon Abatement** | $\ge 85$ kg/day | **134 kg/day** (Energy-neutral) | **Met** | Exceeds target by 57% under strict energy neutrality. |
| **Forecast MAPE** | $\le 9.7\%$ | 45.44% | *Not Met* | Reflects high household stochastic variance vs. smooth industrial load. |
| **Forecast $R^2$** | $\ge 0.91$ | 0.303 | *Not Met* | Proposal target was based on smooth, aggregate industrial SCADA literature. |
| **Cost Reduction** | 12% to 18% | 7.52% (5.14% energy-neutral) | *Not Met* | Limited by the 20% shiftable load capacity and TOU tariff spreads. |

---

---

## 8. Conference Phase Empirical Extensions

To support academic publication and conference submission (IEEE PES / IEEE Industrial Informatics), two dedicated empirical studies were conducted across all 285 test days:

### 8.1 Sensitivity to Shiftable Load Share ($f_{\text{shift}} \in [5\%, 30\%]$)
In industrial demand-side management, the share of flexible batch capacity represents the primary operational bottleneck. We evaluated schedules under flexible load shares ranging from 5% to 30% in 5% increments:

| Shiftable Share ($f_{\text{shift}}$) | Total Cost Saving (%) | Shifting Cost Saving (%) | Total $CO_2$ Reduction (%) | Shifting $CO_2$ Reduction (%) | Constraint Pass Rate (%) | Median Solve (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5%** | 2.98% | 0.98% | 2.18% | 0.18% | 100.0% | 4.80 ms |
| **10%** | 4.28% | 2.28% | 2.54% | 0.54% | 100.0% | 4.89 ms |
| **15%** | 5.57% | 3.57% | 2.87% | 0.87% | 100.0% | 4.87 ms |
| **20% (Default)** | 6.85% | 4.85% | 3.20% | 1.20% | 100.0% | 4.93 ms |
| **25%** | 8.14% | 6.14% | 3.53% | 1.53% | 100.0% | 4.94 ms |
| **30%** | **9.42%** | **7.42%** | **3.86%** | **1.86%** | 100.0% | 4.88 ms |

**Empirical Insights:**
* **Perfect Safety Invariance:** Across all flexibility levels (5% to 30%), the constraint pass rate remains strictly **100.0%**, verifying that the mathematical formulation never compromises process safety regardless of aggressive shifting bounds.
* **Linear Elasticity of Savings:** Cost savings scale near-linearly with flexibility at an elasticity of $\approx +1.29\%$ cost reduction per $+5\%$ flexible capacity, providing plant managers with an exact return-on-investment curve for batch buffer investments.

### 8.2 Multi-Solver Performance Benchmark (Clarabel vs. HiGHS vs. OSQP)
To ensure solver independence and benchmark computational latency, the 24-hour linear program was solved using three contemporary solvers across all 285 test days:

| Solver | Architecture | Optimal Status (%) | Median Latency (ms) | P95 Latency (ms) | Mean Objective Value ($J^*$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HiGHS** | Dual Simplex / IPM | **100.0%** | **3.41 ms** | **4.26 ms** | **0.949710** |
| **Clarabel** | Interior Point (Conic) | **100.0%** | 3.60 ms | 4.29 ms | 0.949711 |
| **OSQP** | Operator Splitting (ADMM)| 98.6% | 6.80 ms | 16.52 ms | 0.949950 |

**Empirical Insights:**
* **HiGHS Dominance:** The open-source **HiGHS** solver achieved the fastest execution speed (**3.41 ms median**), outperforming Clarabel and OSQP.
* **Exact Convergence:** HiGHS and Clarabel produced identical objective values within numerical tolerance ($|J^*_{\text{HiGHS}} - J^*_{\text{Clarabel}}| < 10^{-6}$), proving solver invariance and solution robustness.

---

## 9. Limitations & Future Work
1. **Synthetic Process Telemetry:** While base electrical loads are empirical, chemical unit operations and tariffs are simulated. Future work will integrate live SCADA via OPC UA.
2. **Deterministic Formulation:** The optimizer currently uses deterministic point forecasts. Incorporating chance-constrained or robust optimization will account for forecast prediction intervals.
3. **Non-Linear Dynamics:** Certain chemical unit operations (distillation boil-up curves) exhibit non-linear power responses, which can be modeled via Mixed-Integer Non-Linear Programming (MINLP).

---

## 10. Conclusion
This project successfully designed, validated, and demonstrated an end-to-end AI-assisted energy scheduling system for process industries. By combining leakage-free machine learning, multi-objective convex optimization, independent constraint verification, novel binding-constraint attribution, and multi-solver benchmarking, the framework delivers actionable, safe, and auditable energy cost and emissions reductions.

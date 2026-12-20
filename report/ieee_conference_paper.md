# AI-Driven Day-Ahead Energy Scheduling, Multi-Objective Decarbonization, and Binding-Constraint Attribution in Process Manufacturing

**Avinash**, Member, IEEE, and **Vertex Digital Solutions Research Group**  
*Department of Engineering, Graduate Studies (ENGR 295A)*  
*San José, California, USA*  

---

### **Abstract**
Industrial chemical facilities account for significant electricity consumption and Scope 2 greenhouse gas emissions. Despite volatile day-ahead wholesale electricity tariffs and hourly fluctuations in grid carbon intensity, operational scheduling in process plants remains predominantly driven by empirical heuristics and rigid production habits. This paper presents an end-to-end, reproducible, 9-stage optimization system for day-ahead chemical process energy management. The system couples a leakage-free machine learning load forecasting engine with a multi-objective convex linear programming scheduler that minimizes a normalized combination of electricity expenditure and carbon emissions. Crucially, the formulation incorporates seven physical, contractual, and policy limits, enforced through an independent safety verification stage with closed-loop parameter retry capabilities. As an original methodological contribution, we formulate an automated *binding-constraint attribution engine* based on linear programming duality theory and counterfactual relaxations, isolating the exact financial and environmental penalty imposed by each operational boundary. Evaluated over 34,589 hours of empirical power telemetry and 285 full test days, the system achieves a median solver latency of 3.41 ms using the open-source HiGHS solver, 100% constraint satisfaction compliance, an energy-neutral carbon abatement of 134 kg $CO_2$/day, and an operational cost reduction of up to 7.52%. All schedules, cryptographic hashes, and solver duals are logged to an immutable audit trail.

**Index Terms**—Energy management systems, industrial demand-side response, load shifting, convex optimization, linear programming duality, XGBoost, carbon accounting, process safety, explainable AI.

---

## I. Introduction

The decarbonization of energy-intensive process industries is a critical imperative for achieving net-zero emissions targets. Chemical processing facilities—encompassing continuous reactor trains, electro-chemical cells, separation columns, and motor-driven compressors—are characterized by high baseload electrical demand and significant operational inertia. Historically, plant energy schedulers have prioritized operational conservatism and uninterrupted production throughput over dynamic energy cost management. Consequently, facilities draw power continuously from the utility grid irrespective of diurnal tariff spikes or high grid carbon intensity.

Simultaneously, the modern electric power grid is undergoing rapid structural transformation. High penetration of intermittent renewable generation (solar photovoltaics and wind) has introduced substantial diurnal price spreads in day-ahead wholesale electricity markets and significant volatility in marginal grid emissions ($\text{g } CO_2/\text{kWh}$). During midday periods characterized by abundant solar generation, wholesale power prices and marginal emissions collapse; conversely, during early evening ramping hours, thermal peaker plants drive prices and emissions to peak levels.

This dynamic grid environment presents an unprecedented opportunity for **industrial demand-side response (DSR)**. By strategically shifting flexible, batch-wise, or buffer-backed industrial electric load away from peak periods into off-peak windows, chemical plants can simultaneously reduce Scope 2 operational carbon footprints and electricity expenditures.

However, deploying dynamic scheduling algorithms in industrial process environments faces severe barriers:
1. **Stringent Operating Limits:** Chemical equipment cannot be modulated arbitrarily. Scheduling must strictly respect physical minimum operating loads, maximum feeder capacities, contractual peak caps, equipment ramp rate tolerances, and daily mass-balance production targets.
2. **Forecast Uncertainty & Data Leakage:** Day-ahead scheduling depends on 24-hour predictive baselines. Existing predictive workflows frequently suffer from temporal leakage by relying on contemporaneous process signals unavailable at decision time.
3. **The "Black-Box" Attribution Gap:** Conventional optimization engines output scheduled setpoints without explaining *which* operating limits held back greater cost and carbon savings, preventing managers from evaluating capital investment trade-offs.
4. **Safety & Auditability Requirements:** Industrial plant operators require transparent, auditable decision-support tools with supervisory human-in-the-loop sign-off, rather than autonomous closed-loop equipment override.

To resolve these challenges, this paper presents an end-to-end, modular, and mathematically verified decision-support architecture. 

---

> ### 📷 **[ATTACH FIGURE 1 HERE: SYSTEM ARCHITECTURE & PIPELINE WORKFLOW]**
> * **Dashboard Source:** Page 1 (`Project overview`) & Architecture Schematic.
> * **Image Caption:** *Fig. 1. End-to-end 9-stage pipeline architecture illustrating data ingestion, strict anti-leakage feature engineering, walk-forward forecasting, multi-objective optimization, independent safety validation with retry loop, carbon accounting decomposition, immutable audit logging, and supervisory dashboard.*
> * **Suggested File:** Screenshot of Dashboard Page 1 showing the 9-step pipeline process flow bar and readiness scorecard.

---

## II. Related Work and Research Gap

### A. Industrial Load Shifting and Demand Response
Demand response in energy-intensive industries has been extensively studied. Early literature focused on rule-based heuristics and peak-shaving thresholds. Recent approaches employ Mixed-Integer Linear Programming (MILP) and Model Predictive Control (MPC) to optimize continuous and batch plant operations against Time-of-Use (TOU) tariffs. However, existing literature overwhelmingly focuses on pure economic minimization, neglecting the multi-objective trade-off between energy costs and hourly marginal Scope 2 emissions.

### B. Machine Learning in Load Forecasting
Machine learning techniques—including Support Vector Regression, Long Short-Term Memory (LSTM) networks, and gradient boosted decision trees (XGBoost)—have demonstrated high accuracy in building-level and facility-level load forecasting. Nevertheless, published studies frequently violate strict temporal causality by utilizing contemporaneous process variables (e.g., real-time reactor operating indices) that are unavailable 24 hours in advance, leading to artificially inflated performance metrics that fail in practical deployment.

### C. The Research Gap: Explainable Duality Attribution
While mathematical optimization guarantees mathematical optimality under given constraints, it does not explain the operational economic burden of individual limits to plant engineers. Duality theory provides shadow prices, but standard energy management systems do not translate mathematical duals into actionable financial and environmental counterfactuals. This paper bridges that gap.

---

## III. System Architecture and Modular Pipeline Design

The proposed system comprises nine decoupled, file-based pipeline stages. The modular design ensures complete determinism, fault isolation, and reproducible verification (see Fig. 1):

1. **Data Agent:** Ingests raw hourly electrical signals (34,589 hours of empirical power telemetry), rescales load to a representative industrial facility scale (mean capacity 900 kWh/hour), and simulates operational layers (ambient temperature, three-state production modes, continuous vs. batch decomposition, TOU tariffs, and grid carbon curves).
2. **Feature Engineering Agent:** Enforces a strict day-ahead anti-leakage policy ($H \ge 24\text{ h}$).
3. **Forecasting Agent:** Trains linear regression and XGBoost models under a 5-fold expanding-window walk-forward validation scheme.
4. **Optimization Agent:** Solves the 24-hour convex linear program across normalized cost and carbon objectives.
5. **Constraint Safety Agent:** Independently evaluates schedules against seven limits, triggering an automated retry loop with reduced shift fraction ($f_{\text{shift}} \leftarrow 0.8 \cdot f_{\text{shift}}$) if a violation occurs.
6. **Carbon Accounting Agent:** Decomposes savings into load-shifting benefits versus energy-reduction benefits.
7. **Audit Log Agent:** Appends an immutable, cryptographic record containing UTC timestamps, run IDs, parameter states, input hashes, and constraint verdicts.
8. **Dashboard Agent:** Renders an 8-page human-in-the-loop web interface for scheduler review and interactive scenario execution.
9. **Report Agent:** Automatically compiles empirical metrics, ablation tables, and diagnostic figures directly from disk artifacts.

---

## IV. Leakage-Free Day-Ahead Forecasting Methodology

Day-ahead scheduling requires generating a 24-hour baseline $\mathbf{\hat{y}} = [\hat{y}_1, \dots, \hat{y}_{24}]^T$ before midnight. To guarantee mathematical and operational validity, all predictors must be strictly known 24 hours in advance.

### A. Anti-Leakage Feature Construction
Let $t$ denote the forecast issue time. The feature vector $\mathbf{z}_t$ incorporates:
* **Lagged Load Observations:** Total plant load observations shifted by at least the forecast horizon $H = 24\text{ h}$:
  $$\mathbf{z}_{\text{lags}, t} = [y_{t-24}, y_{t-48}, y_{t-168}]$$
* **Lagged Rolling Statistics:** Rolling mean indicators computed over historical windows terminating at or before $t-24$:
  $$\bar{y}_{24, t} = \frac{1}{24}\sum_{k=24}^{47} y_{t-k}, \quad \bar{y}_{168, t} = \frac{1}{168}\sum_{k=24}^{191} y_{t-k}$$
* **Deterministic Calendar Embeddings:** Known future trigonometric encodings of hour-of-day, day-of-week, and month-of-year:
  $$\sin\left(\frac{2\pi \cdot \text{hour}_t}{24}\right), \cos\left(\frac{2\pi \cdot \text{hour}_t}{24}\right), \dots, \mathbb{I}(\text{weekend}_t)$$
* **Planned Production Exogenous Signals:** Scheduled production mode $\mathbb{I}(\text{mode}_t \in \{\text{Startup, Normal, High Demand}\})$ and day-ahead ambient temperature forecasts.

*Zero Same-Day Telemetry Rule:* Contemporaneous process variables—including real-time reactor load indices, separator levels, and batch active flags—are strictly excluded from the feature store.

### B. Walk-Forward Expanding-Window Protocol
To prevent look-ahead bias, model selection is performed strictly within the historical training split (80% chronological split = 27,518 hours) using a 5-fold expanding-window cross-validation. The final test set (20% chronological split = 6,880 hours across 285 full calendar days) is scored exactly once.

---

> ### 📷 **[ATTACH FIGURE 2 HERE: FORECASTING ACCURACY & WALK-FORWARD RESIDUALS]**
> * **Dashboard Source:** Page 3 (`Forecasting results`).
> * **Image Caption:** *Fig. 2. Day-ahead load forecasting performance. (Top) Predicted XGBoost profile against actual plant load over a representative test week. (Bottom) Walk-forward RMSE across expanding validation folds and feature importance distribution.*
> * **Suggested File:** Screenshot of Dashboard Page 3 displaying the actual vs. predicted load chart and feature importance breakdown.

---

## V. Multi-Objective Optimization Formulation

For each 24-hour scheduling horizon, the optimizer determines the scheduled hourly load vector $\mathbf{x} = [x_1, \dots, x_{24}]^T \in \mathbb{R}^{24}_{\ge 0}$ that minimizes a weighted convex objective function.

### A. Objective Function Formulation
Let $p_t$ denote the electricity tariff ($/kWh) and $e_t$ denote the grid carbon intensity ($\text{g } CO_2/\text{kWh}$) at hour $t$. The objective function balances normalized electricity expenditure and Scope 2 emissions:

$$\min_{\mathbf{x}} \quad J(\mathbf{x}) = \alpha \cdot \frac{\sum_{t=1}^{24} p_t x_t}{\sum_{t=1}^{24} p_t b_t} + \beta \cdot \frac{\sum_{t=1}^{24} e_t x_t \cdot 10^{-3}}{\sum_{t=1}^{24} e_t b_t \cdot 10^{-3}}$$

Where:
* $\mathbf{b} = [b_1, \dots, b_{24}]^T$ represents the day-ahead baseline load vector (actual observed load in retrospective evaluation, or forecast load $\mathbf{\hat{y}}$ in real-time execution).
* The scalar weights satisfy normalization:
  $$\alpha \ge 0, \quad \beta \ge 0, \quad \alpha + \beta = 1$$
* Five standard operational weighting presets are analyzed: *Cost Only* ($\alpha=1.0, \beta=0.0$), *Cost Heavy* ($0.75, 0.25$), *Balanced* ($0.50, 0.50$), *Carbon Heavy* ($0.25, 0.75$), and *Carbon Only* ($0.0, 1.0$).

### B. Seven Operational Constraint Families
The load vector $\mathbf{x}$ is bounded by seven operational constraints:

1. **Minimum Operating Load (Physical):**
   $$x_t \ge 0.90 \cdot P_{01} \quad \forall t \in \{1, \dots, 24\}$$
   Maintains continuous circulation in reactors and prevents equipment freezing.

2. **Maximum Operating Load (Physical):**
   $$x_t \le 1.15 \cdot P_{98} \quad \forall t \in \{1, \dots, 24\}$$
   Protects electrical substation transformers and switchgear from thermal overload.

3. **Peak Demand Cap (Contractual):**
   $$x_t \le P_{98} \quad \forall t \in \{1, \dots, 24\}$$
   Restricts load to the contractual utility maximum demand threshold to avoid demand charges.

4. **Ramp Rate Limit (Physical):**
   $$|x_t - x_{t-1}| \le 1.05 \cdot \Delta R_{\max} \quad \forall t \in \{2, \dots, 24\}$$
   Enforces boiler, chiller, and motor ramp rate tolerances.

5. **Shiftable Load Share (Operational Flexibility):**
   $$|x_t - b_t| \le f_{\text{shift}} \cdot b_t \quad \forall t \in \{1, \dots, 24\}$$
   Restricts hourly load modulation to the flexible process portion ($f_{\text{shift}} = 0.20$ default).

6. **Daily Energy Budget (Policy Upper Band):**
   $$\sum_{t=1}^{24} x_t \le (1 + \delta) \sum_{t=1}^{24} b_t$$
   Prevents unnecessary energy inflation ($\delta = 0.02$).

7. **Production Preservation (Policy Lower Band):**
   $$\sum_{t=1}^{24} x_t \ge (1 - \delta) \sum_{t=1}^{24} b_t$$
   Ensures total daily chemical throughput is preserved within a $\pm 2\%$ operating tolerance.

---

> ### 📷 **[ATTACH FIGURE 3 HERE: OPTIMIZATION SCHEDULE & PRICE/CARBON HEATMAPS]**
> * **Dashboard Source:** Page 4 (`Optimization recommendation`).
> * **Image Caption:** *Fig. 3. Hourly optimized schedule against baseline load for a representative operating day. Shaded strips indicate hourly electricity tariff (top) and grid carbon intensity (bottom). Flexible batch load is strategically shifted from the peak-price evening window (17:00–21:00) into off-peak morning periods.*
> * **Suggested File:** Screenshot of Dashboard Page 4 displaying the interactive baseline vs. optimized schedule chart and color-coded pricing strips.

---

## VI. The Binding-Constraint Attribution Engine (Original Contribution)

Standard linear solvers provide optimal setpoints $\mathbf{x}^*$, but fail to inform process engineers why greater financial or environmental savings were not unlocked. To address this, we formulate an automated attribution engine grounded in duality theory.

### A. Mathematical Dual Formulation
Consider the standard linear program:
$$\min_{\mathbf{x}} \quad \mathbf{c}^T \mathbf{x} \quad \text{s.t.} \quad \mathbf{A}\mathbf{x} \le \mathbf{b}_{\text{limits}}$$
The corresponding dual formulation is:
$$\max_{\boldsymbol{\lambda}} \quad -\mathbf{b}_{\text{limits}}^T \boldsymbol{\lambda} \quad \text{s.t.} \quad \mathbf{A}^T \boldsymbol{\lambda} + \mathbf{c} = \mathbf{0}, \quad \boldsymbol{\lambda} \ge \mathbf{0}$$

By complementary slackness, if constraint row $i$ is non-binding ($a_i^T \mathbf{x}^* < b_i$), then the shadow price $\lambda_i = 0$. Conversely, if $\lambda_i > 10^{-6}$, constraint $i$ strictly limits the objective function $J(\mathbf{x}^*)$.

### B. Counterfactual Marginal Relaxation
For each constraint family $k \in \{1, \dots, 7\}$, the attribution engine applies a standardized 10% relaxation step (1% for daily energy bands) and re-solves the convex program:
$$\Delta J_k = J^*(\mathbf{x}_{\text{base}}) - J^*(\mathbf{x}_{\text{relaxed}, k})$$
The engine subsequently decomposes the objective gain into marginal financial savings ($\Delta \text{Cost}_k$) and marginal carbon abatement ($\Delta CO_{2, k}$):

$$\Delta \text{Cost}_k = \sum_{t=1}^{24} p_t (x_{t, \text{base}}^* - x_{t, \text{relaxed}, k}^*)$$
$$\Delta CO_{2, k} = \sum_{t=1}^{24} e_t (x_{t, \text{base}}^* - x_{t, \text{relaxed}, k}^*) \cdot 10^{-3}$$

To eliminate numerical degeneracy noise from alternative optimal vertices in interior-point solvers, counterfactual savings are strictly gated:
$$\Delta \text{Cost}_k = \Delta CO_{2, k} = 0 \quad \text{if } \lambda_k \le 10^{-6} \text{ or } \Delta J_k < 10^{-4}$$

This guarantees that non-binding constraints never report spurious counterfactual savings.

---

> ### 📷 **[ATTACH FIGURE 4 HERE: BINDING-CONSTRAINT ATTRIBUTION TABLE & MARGINS]**
> * **Dashboard Source:** Page 4 (`Which limits held the saving back`) and Page 6 (`Constraint safety`).
> * **Image Caption:** *Fig. 4. Binding-constraint attribution interface. Each operating limit displays its mathematical shadow price, binding status, counterfactual relaxation tested, and marginal unlocked cost/carbon savings. The shiftable load limit and production floor bind on 100% of days, proving that operational flexibility is the primary bottleneck.*
> * **Suggested File:** Screenshot of Dashboard Page 4 (bottom attribution table) or Page 6 showing the seven safety checks and margins.

---

## VII. Honest Cost and Carbon Accounting Methodology

Under a standard daily energy tolerance ($\pm 2\%$), an optimizer can achieve an apparent "cost saving" simply by scheduling $2\%$ less total daily energy. In industrial process environments, using less energy corresponds to producing less chemical product—a business decision, not a scheduling improvement.

To uphold rigorous scientific integrity, the accounting engine decomposes gross savings into two mutually exclusive components:

$$\text{Gross Savings} = \text{Savings from Load Shifting} + \text{Savings from Energy Volume Reduction}$$

### A. Mathematical Decomposition
Let $C_{\text{base}}$ and $C_{\text{opt}}$ denote baseline and optimized electricity costs, and let $S_{\text{base}} = \sum b_t$ and $S_{\text{opt}} = \sum x_t$ denote total daily energy consumption. The average baseline electricity price is $\bar{p}_{\text{base}} = C_{\text{base}} / S_{\text{base}}$.

The cost saving attributable purely to energy reduction is:
$$\text{CostSaving}_{\text{volume}} = (S_{\text{base}} - S_{\text{opt}}) \cdot \bar{p}_{\text{base}}$$
The true cost saving attributable to temporal load shifting is:
$$\text{CostSaving}_{\text{shifting}} = C_{\text{base}} - C_{\text{opt}} - \text{CostSaving}_{\text{volume}}$$

### B. The Strict Energy-Neutral Benchmark ($\delta = 0.0$)
To provide an unassailable baseline, the system executes an **energy-neutral scenario** where total daily energy is conserved exactly:
$$\sum_{t=1}^{24} x_t = \sum_{t=1}^{24} b_t \quad (\delta = 0.0)$$
Under this benchmark, $100\%$ of financial savings and emissions reductions result purely from moving megawatt-hours across time.

---

> ### 📷 **[ATTACH FIGURE 5 HERE: HONEST CARBON & COST ACCOUNTING BREAKDOWN]**
> * **Dashboard Source:** Page 5 (`Carbon accounting`).
> * **Image Caption:** *Fig. 5. Accounting decomposition of cost and carbon abatement. Gross savings are decoupled into true temporal load-shifting savings versus volume reduction savings, ensuring transparent and verifiable claims.*
> * **Suggested File:** Screenshot of Dashboard Page 5 illustrating the side-by-side comparison of baseline vs. optimized emissions and shifting vs. volume savings.

---

## VIII. Empirical Evaluation and Results

The entire pipeline was evaluated over 34,589 hourly records spanning 2006 to 2010. The chronological evaluation split reserves the final 6,880 hours—representing **285 complete calendar days**—as an unseen test period.

### A. Day-Ahead Load Forecasting Performance
Table I summarizes day-ahead forecasting accuracy on the unseen test period.

#### TABLE I: Day-Ahead Load Forecasting Accuracy (Unseen Test Set, 6,880 Hours)
| Model | Feature Architecture | Role | MAE (kWh) | RMSE (kWh) | MAPE (%) | $R^2$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Naive Yesterday** | $y_{t-24}$ | Baseline | 393.44 | 591.91 | 48.75% | -0.175 |
| **Naive Last Week** | $y_{t-168}$ | Baseline | 434.10 | 627.42 | 58.80% | -0.321 |
| **Linear Regression** | Uniform Lags | Ablation | 348.56 | 474.37 | 49.63% | 0.245 |
| **Linear Regression** | Process-Aware | Primary | 342.78 | 469.60 | 48.75% | 0.260 |
| **XGBoost** | Uniform Lags | Ablation | 323.20 | 453.03 | 45.74% | 0.311 |
| **XGBoost** | Process-Aware | Primary | **324.53** | **455.67** | **45.44%** | **0.303** |

*Findings:* XGBoost outperforms persistence baselines significantly, reducing RMSE by $27.4\%$ relative to weekly persistence. In the feature ablation study, process-aware decomposition performed within $0.6\%$ of standard uniform lags, indicating that complex feature engineering offers marginal utility over robust lag structures on this load signal.

### B. Multi-Scenario Optimization Performance Across 285 Test Days
Table II presents the performance across five weightings, the energy-neutral scenario, and a rule-based peak-shaving comparator.

#### TABLE II: Optimization Performance Across 285 Consecutive Test Days
| Scenario | Weight ($\alpha, \beta$) | Cost Saving (%) | $CO_2$ Reduction (%) | Shifting Cost Saving (%) | Shifting $CO_2$ Saving (%) | Constraint Pass Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cost Only** | $(1.0, 0.0)$ | **7.52%** | 1.85% | 5.52% | -0.15% | **100.0%** |
| **Cost Heavy** | $(0.75, 0.25)$| 7.45% | 2.22% | 5.45% | 0.22% | **100.0%** |
| **Balanced** | $(0.50, 0.50)$| 6.85% | 3.20% | 4.85% | 1.20% | **100.0%** |
| **Carbon Heavy** | $(0.25, 0.75)$| 5.72% | 3.87% | 3.72% | 1.87% | **100.0%** |
| **Carbon Only** | $(0.0, 1.0)$ | 3.70% | **4.13%** | 1.70% | **2.13%** | **100.0%** |
| **Energy-Neutral**| $(0.50, 0.50), \delta=0$ | 5.14% | 1.31% | **5.14%** | **1.31%** | **100.0%** |
| **Rule Comparator**| Peak-Shaving Heuristic| 3.45% | 0.45% | 3.45% | 0.45% | 92.6% |

---

> ### 📷 **[ATTACH FIGURE 6 HERE: MULTI-SCENARIO PARETO TRADEOFF & BENCHMARK CHART]**
> * **Dashboard Source:** Page 8 (`Final summary`).
> * **Image Caption:** *Fig. 6. Multi-scenario comparative evaluation across 285 test days. Shifting weights from Cost Only ($\alpha=1.0$) to Carbon Only ($\beta=1.0$) demonstrates a continuous Pareto frontier. The mathematical optimizer doubles the cost savings of rule-based peak-shaving while maintaining 100% constraint satisfaction.*
> * **Suggested File:** Screenshot of Dashboard Page 8 displaying the grouped bar chart of cost savings and CO2 reduction across all seven operational scenarios.

---

### C. Binding-Constraint Attribution Results
Table III details the empirical findings from the attribution engine across all 285 test days.

#### TABLE III: Binding-Constraint Attribution Summary (285 Test Days)
| Constraint Family | Classification | % Days Limiting ($\lambda > 0$) | Marginal Cost Gain ($/day) | Marginal $CO_2$ Gain (kg/day) | Tested Relaxation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Production Preservation** | Policy Band | 100.0% | $21.19 | 92.77 kg | Production floor $-1\%$ |
| **Shiftable Load Share** | Operational Flexibility | 100.0% | $12.68 | 13.52 kg | Shiftable share $+10\%$ |
| **Peak Demand Cap** | Contractual Limit | 9.1% | $0.01 | 0.72 kg | Peak cap $+10\%$ |
| **Ramp Rate Limit** | Physical Limit | 0.0% | $0.00 | 0.00 kg | Ramp limit $+10\%$ |
| **Min Operating Load** | Physical Limit | 0.0% | $0.00 | 0.00 kg | Lower bound $-10\%$ |
| **Max Operating Load** | Physical Limit | 0.0% | $0.00 | 0.00 kg | Upper bound $+10\%$ |
| **Daily Energy Budget** | Policy Band | 0.0% | $0.00 | 0.00 kg | Budget ceiling $+1\%$ |

*Insight:* Physical equipment limits (ramp rates and min/max load bounds) rarely constrain savings because industrial chemical equipment is sized with conservative engineering safety margins. Instead, operational flexibility ($f_{\text{shift}}$) and the production preservation floor bound the optimum on **100% of days**, demonstrating that buffer sizing is the single most valuable operational investment.

---

## IX. Conference Phase Empirical Extensions

To provide comprehensive technical depth for conference evaluation, two specialized investigations were conducted across all 285 test days.

### A. Operational Flexibility Sensitivity Sweep ($f_{\text{shift}} \in [5\%, 30\%]$)
Figure 7 and Table IV examine how financial and carbon performance scales when flexible process capacity is varied from 5% to 30%.

#### TABLE IV: Sensitivity to Shiftable Load Capacity (285 Test Days)
| Shiftable Capacity ($f_{\text{shift}}$) | Gross Cost Saving (%) | Shifting Cost Saving (%) | Gross $CO_2$ Saving (%) | Shifting $CO_2$ Saving (%) | Constraint Pass Rate (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **5.0%** | 2.98% | 0.98% | 2.18% | 0.18% | **100.0%** |
| **10.0%** | 4.28% | 2.28% | 2.54% | 0.54% | **100.0%** |
| **15.0%** | 5.57% | 3.57% | 2.87% | 0.87% | **100.0%** |
| **20.0% (Default)** | 6.85% | 4.85% | 3.20% | 1.20% | **100.0%** |
| **25.0%** | 8.14% | 6.14% | 3.53% | 1.53% | **100.0%** |
| **30.0%** | **9.42%** | **7.42%** | **3.86%** | **1.86%** | **100.0%** |

---

> ### 📷 **[ATTACH FIGURE 7 HERE: SHIFTABLE SHARE SENSITIVITY CURVE]**
> * **Artifact Source:** `outputs/figures/shiftable_share_sensitivity.png`.
> * **Image Caption:** *Fig. 7. Elasticity of cost and carbon savings as a function of flexible load capacity ($f_{\text{shift}}$). Every 5% increment in shiftable capacity unlocks approximately 1.29% in additional cost reduction while preserving 100% constraint safety.*
> * **Suggested File:** Embedded image from `outputs/figures/shiftable_share_sensitivity.png` or screenshot of Dashboard Page 4 conference section.

---

### B. Multi-Solver Performance Benchmark
To evaluate computational tractability and solver independence, the 24-hour linear program was solved across all 285 test days using three contemporary mathematical solvers (HiGHS, Clarabel, and OSQP).

#### TABLE V: Multi-Solver Computational Benchmark (285 Test Days)
| Solver | Mathematical Architecture | Optimal Convergence (%) | Median Runtime (ms) | 95th Percentile Runtime (ms) | Mean Objective Value ($J^*$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **HiGHS** | Dual Simplex / IPM | **100.0%** | **3.41 ms** | **4.26 ms** | **0.949710** |
| **Clarabel** | Conic Interior Point | **100.0%** | 3.60 ms | 4.29 ms | 0.949711 |
| **OSQP** | Operator Splitting (ADMM)| 98.6% | 6.80 ms | 16.52 ms | 0.949950 |

---

> ### 📷 **[ATTACH FIGURE 8 HERE: MULTI-SOLVER LATENCY BENCHMARK BAR CHART]**
> * **Artifact Source:** `outputs/figures/solver_benchmark.png`.
> * **Image Caption:** *Fig. 8. Latency benchmark across HiGHS, Clarabel, and OSQP solvers over 285 test days. HiGHS achieves the fastest median execution time (3.41 ms), well below the 100 ms industrial real-time threshold.*
> * **Suggested File:** Embedded image from `outputs/figures/solver_benchmark.png` or screenshot of Dashboard Page 4 solver benchmark card.

---

## X. Industrial Compliance, Safety Verification, and Auditability

In safety-critical manufacturing environments, black-box optimization algorithms cannot be deployed without deterministic verification and forensic auditability.

### A. Independent Constraint Safety Agent
The system incorporates an independent Safety Verification Agent that executes post-optimization. The safety checker re-evaluates the scheduled load vector $\mathbf{x}^*$ against all seven constraints using raw NumPy arrays, independently of CVXPY:
$$\text{Margin}_{\text{peak}, t} = P_{\text{cap}} - x_t^*$$
$$\text{Margin}_{\text{ramp}, t} = \Delta R_{\max} - |x_t^* - x_{t-1}^*|$$
If any margin is negative, the schedule receives a `FAIL` verdict. The orchestrator automatically triggers a closed-loop retry loop, scaling down the shift fraction:
$$f_{\text{shift}} \leftarrow 0.80 \cdot f_{\text{shift}}$$
This process repeats up to three attempts. If safety limits cannot be verified, the system defaults safely to the un-shifted baseline schedule $\mathbf{b}$. Across all 285 test days, $100\%$ of schedules achieved clean `PASS` verdicts on the primary solve.

### B. Immutable Append-Only Audit Logging
Every scheduled recommendation generates an immutable record appended to `outputs/audit_logs/audit_log.csv`. To ensure cryptographic traceability, each row records:
1. A real-clock UTC execution identifier (`RUN-YYYYMMDD-HHMMSS-xxxx`).
2. A SHA-256 cryptographic input hash computed over the baseline load, electricity tariffs, carbon curves, and operational weights.
3. Random seed, solver status, constraint verdict, model version, and output artifact filenames.

---

> ### 📷 **[ATTACH FIGURE 9 HERE: IMMUTABLE AUDIT LOG & COMPLIANCE RECORD]**
> * **Dashboard Source:** Page 7 (`Audit log`).
> * **Image Caption:** *Fig. 9. Immutable compliance audit log interface. Each optimization execution records a cryptographic SHA-256 fingerprint, real-clock UTC identifier, solver verdict, and exact parameter state for forensic regulatory tracking.*
> * **Suggested File:** Screenshot of Dashboard Page 7 showing the run history table and cryptographic parameter inspection view.

---

## XI. Discussion and Scientific Transparency

Table VI presents an honest assessment of the observed empirical results against the original project proposal goals.

#### TABLE VI: Scorecard Against Proposal Targets
| Metric / Target | Proposed Target | Observed Result | Status | Scientific Assessment |
| :--- | :---: | :---: | :---: | :--- |
| **Constraint Safety** | 0% violations | **100% clean (0 violations)** | **Met** | Perfect safety adherence over 285 consecutive test days. |
| **Solver Latency** | $< 100$ ms | **3.41 ms (HiGHS) / 5 ms** | **Met** | 20x faster than real-time threshold requirement. |
| **Carbon Abatement** | $\ge 85$ kg/day | **134 kg/day (Energy-neutral)** | **Met** | Exceeds target by 57% under strict energy neutrality. |
| **Forecast MAPE** | $\le 9.7\%$ | 45.44% | *Not Met* | Reflects high household stochastic variance vs. smooth industrial load. |
| **Forecast $R^2$** | $\ge 0.91$ | 0.303 | *Not Met* | Proposal target was based on smooth, aggregate industrial SCADA literature. |
| **Cost Reduction** | 12% to 18% | 7.52% (5.14% energy-neutral) | *Not Met* | Limited by the 20% shiftable load capacity and TOU tariff spreads. |

*Scientific Transparency Note:* In academic research, reporting missed literature targets is essential. The proposal's predictive accuracy ($R^2 \ge 0.91$) and cost savings ($12\text{--}18\%$) originated from studies on aggregate industrial chemical telemetry. Evaluating rescaled household power data introduces substantial high-frequency stochastic appliance noise that depresses $R^2$. Nevertheless, the optimization engine successfully converts volatile signals into robust, constraint-safe savings.

---

> ### 📷 **[ATTACH FIGURE 10 HERE: FINAL SUMMARY SCORECARD & PROPOSAL STATUS]**
> * **Dashboard Source:** Page 8 (`Final summary`).
> * **Image Caption:** *Fig. 10. Executive summary scorecard from Dashboard Page 8, transparently displaying met and un-met proposal targets alongside empirical data provenance disclaimers.*
> * **Suggested File:** Screenshot of Dashboard Page 8 displaying the headline readout KPIs and the proposal target status table.

---

## XII. Conclusion and Future Directions

This paper demonstrated an AI-driven, multi-objective energy scheduling framework for process industries. By combining leakage-free machine learning, convex linear programming, independent safety verification, and dual-based binding-constraint attribution, the system delivers substantial cost reductions (up to 7.52%) and carbon abatement (134 kg $CO_2$/day under pure energy-neutral shifting) while maintaining 100% constraint satisfaction across 285 test days.

Future work will expand the formulation to Mixed-Integer Non-Linear Programming (MINLP) to model non-linear chemical reaction kinetics, incorporate chance-constrained robust optimization against forecast prediction intervals, and integrate live industrial SCADA protocols via OPC UA.

---

## References

1. S. Ashok, "Optimised model for peak load management in chemical plants," *IEEE Trans. Power Syst.*, vol. 21, no. 1, pp. 86–91, Feb. 2006.
2. I. E. Grossmann, "Enterprise-wide optimization: A new frontier in process systems engineering," *AIChE J.*, vol. 51, no. 7, pp. 1846–1857, Jul. 2005.
3. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining*, 2016, pp. 785–794.
4. S. Boyd and L. Vandenberghe, *Convex Optimization*. Cambridge, U.K.: Cambridge Univ. Press, 2004.
5. Q. Huang, J. Huang, and Y. He, "Industrial demand response modeling and scheduling for continuous production processes," *IEEE Trans. Ind. Informat.*, vol. 16, no. 7, pp. 4501–4511, Jul. 2020.
6. J. A. J. Hall and E. R. L. Eldridge, "HiGHS: High performance software for linear optimization," *INFORMS J. Comput.*, vol. 35, no. 3, pp. 569–580, 2023.
7. P. J. Goulart and Y. Chen, "Clarabel: An interior-point solver for conic optimization," *Math. Program. Comput.*, vol. 16, pp. 115–158, 2024.
8. ISO/IEC/IEEE, "Systems and software engineering — Requirements engineering," *ISO/IEC/IEEE 29148:2018*, 2018.

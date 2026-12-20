# 5-Minute Dashboard Presentation & Defense Walkthrough Script

**Project:** AI-Based Energy Optimization System (ENGR 295A)  
**Presenter:** Avinash  
**Target Audience:** Project Supervisor, Academic Examiner, and Industry Reviewers  
**Duration:** ~5 Minutes (8-Page Guided Walkthrough)  

---

## 0:00 – 0:35 | Slide / Page 1: Project Overview
* **Action:** Open `http://localhost:8501` (navigates to Page 1: *Project overview*).
* **What to say:**
  > "Good morning / afternoon. Today I am presenting an AI-based energy scheduling assistant for industrial and chemical process loads.
  >
  > In continuous and batch process plants, scheduling is traditionally done by habit rather than against volatile day-ahead electricity prices and hourly grid carbon intensities.
  >
  > Our system implements a 9-agent reproducible pipeline that takes historical energy signals, produces day-ahead load forecasts, solves a daily multi-objective optimization problem to cut both cost and carbon, independently verifies all 7 physical and contractual operating limits, and logs every recommendation to an immutable audit trail.
  >
  > Crucially, this system operates under a human-in-the-loop paradigm: the system recommends; human operators retain supervisory approval."

---

## 0:35 – 1:15 | Page 2: Dataset Overview
* **Action:** Click **Dataset overview** on the sidebar.
* **What to say:**
  > "Turning to Page 2, we believe in complete data provenance and scientific honesty. 
  > 
  > Our dataset integrates 34,589 hourly observations. The base electric load is derived from the real UCI Individual Household Electric Power Consumption dataset, rescaled to plant capacity (900 kWh/hour mean).
  > 
  > Chemical plant variables—ambient temperature, production operating modes (Startup, Normal, High Demand), continuous vs. batch decomposition, time-of-use tariff rates, and hourly grid carbon intensity—are simulated.
  > 
  > You can see the daily diurnal and weekly load rhythms, as well as the inverse relationship between midday solar generation and peak evening grid emissions."

---

## 1:15 – 2:00 | Page 3: Forecasting Results
* **Action:** Click **Forecasting results** on the sidebar.
* **What to say:**
  > "Page 3 highlights our day-ahead forecasting agent. To prevent temporal leakage, all lag and rolling features are strictly lagged by at least 24 hours. No same-day process variables are used.
  > 
  > We evaluate XGBoost and Linear Regression against naive day-ahead and week-ahead baselines using a 5-fold walk-forward expanding window validation strictly inside the training split.
  > 
  > On this rescaled empirical load signal, XGBoost outperforms the naive same-hour last week baseline (RMSE 455 kWh vs 627 kWh). 
  > 
  > In our ablation study, we tested whether process-aware decomposition improved forecasting over uniform lag structures; our data shows they perform within numerical noise, proving that honest empirical reporting must supersede confirmation bias."

---

## 2:00 – 3:00 | Page 4: Optimization Recommendation (The Core Engine)
* **Action:** Click **Optimization recommendation** on the sidebar.
* **What to say:**
  > "Page 4 is the core operational engine. The scheduler solves a 24-hour convex linear program minimizing a normalized weighted objective of electricity cost ($\alpha$) and carbon emissions ($\beta$).
  >
  > Here, I can select any calendar date, toggle between actual or forecast baseline, adjust the cost and carbon weights, and hit 'Run optimization'. 
  >
  > *(Click 'Run optimization' on a sample day)*
  >
  > The solver finishes in just 5 to 8 milliseconds—well below our 100 ms target. In this graph, notice how flexible load is systematically shifted away from high-tariff peak hours (e.g., 5 PM to 9 PM) into lower-cost, lower-carbon morning hours.
  >
  > Most importantly: look at the **Binding Constraints** table below. This is our project's original contribution. Using dual shadow prices and counterfactual relaxations, the system tells plant managers exactly which limit constrained further savings—in this case, the 20% shiftable load capacity."

---

## 3:00 – 3:45 | Pages 5 & 6: Carbon Accounting & Constraint Safety
* **Action:** Click **Carbon accounting**, then quickly switch to **Constraint safety**.
* **What to say:**
  > "On Page 5, we introduce **honest carbon and cost accounting**. The optimization allows a $\pm 2\%$ daily energy band. If a plan simply produces 2% less energy, it saves money without scheduling. We explicitly decompose savings into:
  > 1. Savings derived purely from load-shifting in time.
  > 2. Savings derived from energy reduction.
  > 
  > Under pure energy-neutral shifting, we achieve **5.1% cost reduction and 134 kg $CO_2$ avoided per day**, fully meeting our proposal target of $\ge 85$ kg/day.
  >
  > On Page 6, our independent safety agent re-verifies the schedule against all 7 physical, contractual, and policy limits without trusting the solver's internal status. Across 285 test days, 100% of days satisfy every limit."

---

## 3:45 – 4:20 | Page 7: Audit Log
* **Action:** Click **Audit log** on the sidebar.
* **What to say:**
  > "Page 7 demonstrates enterprise compliance. Every single plan generated—whether via the automated batch pipeline or by manual operator override—is appended to an immutable audit trail.
  > 
  > Each record logs a UTC real-clock run ID, input data hash, parameter configuration, constraint verdict, and model version. Operators can filter, download the CSV audit record, or inspect individual dispatch decisions down to individual hourly setpoints."

---

## 4:20 – 5:00 | Page 8: Final Summary & Defense Conclusion
* **Action:** Click **Final summary** on the sidebar.
* **What to say:**
  > "To conclude on Page 8: we present an open and transparent scorecard against our proposal targets.
  >
  > - **Constraint Safety:** 100% of days pass all 7 constraints (Target: Met).
  > - **Solve Speed:** 5 ms median runtime (Target: Met).
  > - **Carbon Abatement:** 134 kg $CO_2$/day avoided via energy-neutral shifting (Target $\ge 85$ kg/day: Met).
  > - **Proposal Literature Targets:** Cost saving reached 7.5% (below the theoretical 12-18% literature target), and forecast $R^2$ was 0.30 (below 0.91). As documented, those targets were formulated in prior literature using smooth industrial SCADA data rather than volatile household load. We report these differences transparently.
  > 
  > In summary, this project delivers a mathematically rigorous, auditable, and constraint-safe decision support system for industrial energy decarbonization.
  >
  > Thank you, and I welcome any questions."

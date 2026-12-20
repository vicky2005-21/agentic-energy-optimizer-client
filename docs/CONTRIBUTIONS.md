# Original M.Tech Contributions (C1–C5), Evaluation Results & Related Work

> **Positioning Statement:** *"Most energy-scheduling work optimises a schedule once from a forecast. Our contribution is a closed loop: agents that are rewarded on realised outcomes, negotiate trade-offs under a safety veto, plan for their own measured uncertainty and adapt to the engineer — evaluated on real industrial data."*

> **Reproducibility (`EV-7`):** Every table, p-value, and figure in this document is generated from one command:
> ```bash
> python -m experiments.run_all
> ```
> Artifacts are written to `outputs/experiments/` (`experiment_summary.json`, 12 CSV tables, and 6 PNG figures) and rendered live on the **Our contributions (C1–C5)** page (`dashboard/product/p15_contributions.py`, `UI-6`).

---

## 1. Evaluation Protocol (`EV-1` – `EV-7`)

- **Datasets (`EV-1`):** 5 real industrial factories — `steel` (*Steel plant, South Korea 2018*), `cement_1`, `forge_1`, `metal_1`, and `paper` (*Korean factories 2019*) paired with hourly German day-ahead price and carbon-intensity signals.
- **Rolling-Origin Protocol (`EV-2`, `GR-6`):** 60-day warm-up strictly `< first_sim_day` to estimate operating limits and initialize models, followed by **120 consecutive rolling days** per plant. For every day $D$, every learner, conformal quantile, calibration model, risk buffer, and preference bandit sees strictly history and outcomes `< D`.
- **Replication & Statistics (`EV-6`):** 5 plants × 5 random seeds (`1..5`) = **25 paired plant-seed runs** (3,000 simulated plant-days per variant). All headline comparisons report `mean ± sd`, paired **Wilcoxon signed-rank test** (`scipy.stats.wilcoxon`), rank-biserial correlation $r$, and Cohen's $d$.
- **Honest Reporting (`GR-10`):** Neutral and negative findings (trade-offs, non-significant metrics, and cases where a component does not help) are explicitly reported alongside improvements.

---

## 2. Main Baseline Comparison (`EV-3`, `EV-4`, `EV-6`)

Mean ± SD across 25 paired runs (5 plants × 5 seeds × 120 rolling days); source: `outputs/experiments/ev3_baselines.csv` and `ev6_wilcoxon_stats.csv`.

| System | Realised Saving (\$/d) | Approved Saving (\$/d) | Realised CO₂ (kg/d) | Share of Oracle (%) | Limits Held (%) | WAPE (%) | 80% CI Error `|cov-80|` (pp) | Approval Rate (%) | Cum. Regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Closed-Loop MAS (Ours)** | 12.67 ± 13.29 | **6.41 ± 5.75** | 89.0 ± 97.6 | 66.4 ± 3.9 | 91.1 ± 4.8 | 18.74 ± 9.82 | **0.58 ± 0.50** | **64.6 ± 10.9** | **31.4 ± 12.5** |
| Current System (Phase 1 Fixed) | 15.65 ± 16.19 | 2.44 ± 2.27 | 109.1 ± 123.7 | 83.2 ± 4.0 | 96.2 ± 3.6 | 18.86 ± 9.36 | 12.56 ± 5.26 | 21.6 ± 8.7 | 82.0 ± 9.7 |
| Rule of Thumb (evening → night) | 9.02 ± 9.98 | 4.51 ± 4.99 | 48.4 ± 61.1 | 45.5 ± 7.9 | 95.7 ± 3.1 | 18.86 ± 9.36 | 12.56 ± 5.26 | 50.0 ± 0.0 | – |
| Perfect-Forecast Oracle (LP) | 18.26 ± 18.44 | 18.26 ± 18.44 | 124.3 ± 134.9 | 100.0 ± 0.0 | 100.0 ± 0.0 | 0.00 | – | 100.0 | 0.0 |
| No-Shift Baseline | 0.00 | 0.00 | 0.0 | 0.0 | 100.0 | 18.86 ± 9.36 | – | 100.0 | 0.0 |

### Paired Wilcoxon Signed-Rank Tests (Full Closed-Loop MAS vs Current System, $n = 25$)

| Metric | Direction | Full Mean ± SD | Current Mean ± SD | Mean Diff | Wilcoxon $W$ | $p$-value | Rank-Biserial $r$ | Cohen's $d$ | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Approved saving (\$/d)** | Higher better | 6.41 ± 5.75 | 2.44 ± 2.27 | +3.97 | 0.0 | `< 1e-6` | +1.00 | +1.01 | **Improved ($p < 0.05$)** |
| **Approval rate (%)** | Higher better | 64.6 ± 10.9 | 21.6 ± 8.7 | +43.0 | 0.0 | `1.2e-5` | +1.00 | +4.57 | **Improved ($p < 0.05$)** |
| **Cumulative regret** | Lower better | 31.4 ± 12.5 | 82.0 ± 9.7 | -50.6 | 0.0 | `< 1e-6` | -1.00 | -5.17 | **Improved ($p < 0.05$)** |
| **80% CI error `|cov-80|` (pp)** | Lower better | 0.58 ± 0.50 | 12.56 ± 5.26 | -11.97 | 0.0 | `1.1e-5` | -1.00 | -2.11 | **Improved ($p < 0.05$)** |
| Forecast WAPE (%) | Lower better | 18.74 ± 9.82 | 18.86 ± 9.36 | -0.12 | 155.0 | 0.839 | -0.05 | -0.08 | Neutral (ns) |
| Calibrated promise error (\$/d) | Lower better | 3.14 ± 3.20 | 3.13 ± 3.79 | +0.02 | 140.0 | 0.560 | -0.14 | +0.01 | Neutral (ns) |
| Realised cost saving (\$/d) | Higher better | 12.67 ± 13.29 | 15.65 ± 16.19 | -2.97 | 0.0 | `< 1e-6` | -1.00 | -1.01 | Worse ($p < 0.05$, trade-off) |
| Realised CO₂ avoided (kg/d) | Higher better | 89.0 ± 97.6 | 109.1 ± 123.7 | -20.1 | 0.0 | `< 1e-6` | -1.00 | -0.76 | Worse ($p < 0.05$, trade-off) |
| Real-day limits held (%) | Higher better | 91.1 ± 4.8 | 96.2 ± 3.6 | -5.03 | 57.5 | 0.0046 | -0.65 | -0.78 | Worse ($p < 0.05$, trade-off) |

**Honest Interpretation (`GR-10`):**
- The Phase 1 fixed system proposes aggressive 20% flexibility every day, generating higher *unconditional* savings (\$15.65/d) — but the engineer rejects **78.4%** of those schedules, so actual executed (**approved**) saving is only **\$2.44/day**.
- The closed-loop MAS learns the engineer's preference for conservative 10% flexibility (`C5`), increasing **approved saving by 2.6×** (**\$6.41/day**, $p < 10^{-6}$), cutting regret by **61.7%**, and tightening 80% interval calibration from **12.56 pp → 0.58 pp** (and 95% coverage to **94.9%**).
- **Important trade-off discovered:** Conservative 10% flexibility leaves less hourly slack on extreme forecast-error days (especially `cement_1` and `paper`), lowering pooled real-day limit compliance from 96.2% to 91.1% — confirmed in `EV-5` where removing Preference Bandit lifts compliance to **96.5%** while removing Risk & Uncertainty drops compliance sharply to **84.8%**.

---

## 3. Detailed Contributions (C1–C5)

### C1 — Closed-Loop Learning on Realised Outcomes
- **Research Question:** Does rewarding learning agents on *realised* day-$D$ outcomes (after on-the-day limit enforcement) outperform rewarding them on *promised* forecast savings?
- **Baseline:** Identical closed-loop MAS trained on *promised* savings (`Promised-Reward`) + Fixed Phase 1 system (`outputs/experiments/c1_realised_vs_promised.csv`, `fig_c1_realised_vs_promised.png`).
- **Results ($n = 25$ paired runs):**
  - **Real-day limits held:** **91.1% ± 4.8%** (Realised) vs **84.8% ± 6.1%** (Promised) — **+6.37 pp** ($p = 1.7 \times 10^{-5}$, $r = +1.00$, $d = +1.93$).
  - **Calibrated promise error:** **\$3.14 ± \$3.20/d** vs **\$4.15 ± \$4.31/d** — **-24.2%** ($p = 7 \times 10^{-6}$, $r = -0.91$, $d = -0.82$).
  - **Approved saving:** **\$6.41 ± \$5.75/d** vs **\$6.10 ± \$5.42/d** (+5.1%, $p = 0.075$, marginally neutral).
- **Why:** Promised-reward learning never sees real-day constraint failures, so its risk level drifts aggressively downward and its promise calibrator never corrects forecast optimism.

### C2 — Safety-Vetoed Multi-Agent Negotiation (Pareto + Nash Bargaining)
- **Research Question:** Does explicit negotiation among Cost, Carbon, and Production agents on an $\varepsilon$-constraint Pareto front via Nash bargaining (with a deterministic Safety veto) yield balanced trade-offs with 100% safety?
- **Baseline:** Fixed 50/50 balanced LP, Cost-Only LP, and Carbon-Only LP across 297 real plant-days (`outputs/experiments/c2_negotiation.csv`, `fig_c2_negotiation_tradeoff.png`).
- **Results:**

| Strategy | Plant-Days | On Pareto (%) | Cost Share of Ideal (%) | CO₂ Share of Ideal (%) | Production Score | Approval Rate (%) | Deterministic Safety Pass (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Safety-Vetoed Nash (C2)** | 297 | **100.0** | 71.7 | 64.7 | 0.645 | **27.6** | **100.0** |
| Fixed 50/50 Balanced | 297 | 99.7 | 95.0 | 92.3 | 0.813 | 23.6 | 100.0 |
| Cost-Only LP | 297 | 100.0 | 100.0 | 78.4 | 0.541 | 26.6 | 100.0 |
| Carbon-Only LP | 297 | 100.0 | 76.1 | 100.0 | 0.542 | 25.9 | 100.0 |

- **Honest Takeaway (`GR-10`):** Safety-Vetoed Nash achieves 100.0% Pareto optimality, 100.0% deterministic safety pass, higher production stability than either single-objective LP (`0.645` vs `0.541`/`0.542`), and the highest approval rate (**27.6%** vs **23.6%** for Fixed 50/50). However, weighting production stability explicitly trades away raw cost/CO₂ share relative to Fixed 50/50 (`71.7%`/`64.7%` vs `95.0%`/`92.3%`).

### C3 — Uncertainty-Aware Scheduling from Calibrated Conformal Errors
- **Research Question:** Does feeding the forecaster's own Adaptive Conformal Inference (ACI) intervals into a scenario-based robust planner with a learned per-plant risk level improve real-day limit compliance at a measured price of robustness?
- **Baseline:** Nominal LP (`risk=0`) and fixed-risk robust LPs (`risk=0.50`, `0.85`) across all 5 plants (`outputs/experiments/c3_uncertainty_risk.csv`, `c3_price_of_robustness.csv`, `fig_c3_price_of_robustness.png`).
- **Results (controlled settings, 5 plants × 120 days):**
  - **Nominal LP (`risk=0.0`):** `91.67%` limits held, `\$15.96/d` realised saving.
  - **Fixed Robust (`risk=0.50`):** `94.83%` limits held, `\$15.87/d` realised saving.
  - **Fixed Robust (`risk=0.85`):** `96.33%` limits held, `\$15.61/d` realised saving.
  - **Learned-Risk Robust (`C3`):** **`96.50%` limits held (+4.83 pp vs Nominal)** at **`\$15.56/d`** — a **Price of Robustness of only \$0.40/day (-2.5%)**!
  - **Price-of-Robustness sweep (`risk = 0.0 → 1.0`):** Monotonic compliance gain `91.67% → 93.83% → 94.33% → 95.50% → 96.17% → 96.67%` with gentle saving cost `\$15.96 → \$15.42/d`.

### C4 — Promise-Reality Accountability & Shift-vs-Energy Decomposition
- **Research Question:** Does online ridge calibration reduce promise-reality error and produce calibrated 80% confidence ranges while separating time-shifting from reduced-energy savings?
- **Baseline:** Raw uncalibrated optimizer promise (`outputs/experiments/c4_promise_calibration.csv`, `c4_shift_decomposition.csv`, `fig_c4_promise_calibration.png`).
- **Results:**
  - Improves MAE on **3 of 5 plants**: `steel` (**\$1.32 → \$1.02**, `-23%`), `cement_1` (**\$9.73 → \$8.59**, `-12%`), `metal_1` (**\$1.07 → \$0.91**, `-15%`).
  - Delivers calibrated **80% confidence ranges** with **77.2%** empirical coverage overall (`steel` 84.0%, `forge_1` 83.7%, `paper` 81.7%, `cement_1` 69.5%, `metal_1` 67.3%).
  - **Honest Limitation (`GR-10`):** Pooled MAE across all 5 plants is neutral (**\$3.144 vs \$3.145**, $p = 0.35$) because `paper` (**\$3.18 → \$4.74**) experienced a demand regime shift where linear ridge extrapolation overshot before adapting.
  - **Decomposition across plants:** Time shifting drives **41.6%–52.2%** of cost savings (`steel` 52.2%, `cement_1` 48.6%, `forge_1` 43.4%, `paper` 42.6%, `metal_1` 41.6%), proving that reporting total saving without separating permissible `±2%` energy reduction would mislead operators.

### C5 — Human-in-the-Loop Contextual Bandit Preference Learning
- **Research Question:** Does a safety-bounded LinUCB contextual bandit increase approval rate and approved savings while remaining robust under noisy human feedback?
- **Baseline:** Fixed default settings (`outputs/experiments/c5_preference_learning.csv`, `c5_noisy_feedback.csv`, `c5_learning_curves.csv`, `fig_c5_preference_and_noise.png`).
- **Results:**
  - **Approval rate:** **64.6% ± 10.9%** vs **21.6% ± 8.7%** (**+43.0 pp**, $p = 1.2 \times 10^{-5}$).
  - **Approved saving:** **\$6.41/d** vs **\$2.44/d** (**2.6×**).
  - **Cumulative regret (120 days):** **31.4** vs **82.0** (**-61.7%**).
  - **Noisy-feedback robustness** (random human label flips, 5 plants × 3 seeds):
    - `0% noise`: **68.1%** vs 25.9% (**+42.2 pp**)
    - `5% noise`: **64.2%** vs 28.7% (**+35.5 pp**)
    - `10% noise`: **61.7%** vs 30.6% (**+31.1 pp**)
    - `20% noise`: **51.7%** vs 36.2% (**+15.6 pp** — remains strongly positive even when 1 in 5 reviews is flipped!)

---

## 4. Leave-One-Out Component Ablations (`EV-5`) & RL Comparison (`7.5`)

Source: `outputs/experiments/ev5_ablations.csv`, `fig_ev5_ablations.png` (mean across 25 plant-seed runs).

| Variant | Approved Saving (\$/d) | Realised Saving (\$/d) | Limits Held (%) | Promise Error (\$/d) | WAPE (%) | `|cov-80|` (pp) | Approval (%) | Regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Closed-Loop System** | 6.41 | 12.67 | 91.1 | 3.14 | 18.74 | 0.58 | 64.6 | 31.4 |
| − Ensemble (Fixed XGB) | 6.81 | 11.95 | 91.6 | 3.08 | **19.59** | 0.40 | 67.7 | 27.7 |
| − Drift Retraining | 6.14 | 12.62 | 91.2 | 3.10 | 18.57 | 0.63 | 64.2 | 32.3 |
| − Conformal Intervals | 6.26 | 12.25 | 93.2 | 2.95 | 18.74 | **12.56** | 66.9 | 29.0 |
| − Risk & Uncertainty | 6.15 | 12.64 | **84.8** | **3.63** | 18.74 | 0.58 | **59.2** | **38.1** |
| − Negotiation (Fixed 50/50) | 6.44 | 12.49 | 90.6 | 3.21 | 18.74 | 0.58 | 65.2 | 31.1 |
| − Preference Bandit | **3.05** | 15.58 | 96.5 | 2.24 | 18.74 | 0.58 | **29.2** | **73.1** |

- **RL Scheduling Comparison (`7.5`, `outputs/experiments/phase5_rl_comparison.csv`, 30 unseen `steel` days):**
  - Exact **LP/MILP**: **\$8.48/d** (24.55%), **48.7 kg CO₂/d**, **100.0%** limits pass, **8.74 ms**.
  - **Tabular RL (raw)**: **-\$2.08/d**, **-14.6 kg CO₂/d**, **6.7%** limits pass (fails 93.3% of days!), **0.33 ms**.
  - **Tabular RL + QP Projection + Safety**: **\$0.70/d** (6.25%), **1.0 kg CO₂/d**, **100.0%** limits pass, **7.10 ms**.
  - **Rule of thumb (evening → night)**: **\$3.82/d** (9.11%), **14.9 kg CO₂/d**, **100.0%** limits pass, **6.80 ms**.

---

## 5. Verified Related-Work Table (12 Peer-Reviewed Papers + Ours)

Every DOI below was verified against published bibliographic records (`GR-10`).

| Paper | Venue & Year | Verified DOI / URL | C1 Realised Loop | C2 Safe Negotiation | C3 Conformal → Robust | C4 Promise Calibration | C5 HITL Preference | Summary & Gap Addressed by Our Work |
|---|---|---|---:|---:|---:|---:|---:|---|
| Xenos et al. | *Applied Energy*, 2016 | [10.1016/j.apenergy.2016.08.084](https://doi.org/10.1016/j.apenergy.2016.08.084) | No | No | No | No | No | Deterministic MILP DSM for an energy-intensive chemical plant; open-loop single forecast, no learning or operator adaptation. |
| Summerbell et al. | *Applied Energy*, 2017 | [10.1016/j.apenergy.2017.03.083](https://doi.org/10.1016/j.apenergy.2017.03.083) | No | No | No | No | No | Cost & CO₂ DSM potential at a cement plant; static simulation without closed-loop agents or uncertainty buffers. |
| Ramin et al. | *Applied Energy*, 2018 | [10.1016/j.apenergy.2018.03.084](https://doi.org/10.1016/j.apenergy.2018.03.084) | No | No | No | No | No | Optimal production scheduling under TOU tariffs for metal casting; no promise-reality accountability or HITL preference learning. |
| An et al. | *IEEE Trans. Ind. Inform.*, 2019 | [10.1109/TII.2019.2907380](https://doi.org/10.1109/TII.2019.2907380) | No | Partial | No | No | No | Distributed Nash bargaining for weather-predictive microgrid cooperation; no deterministic safety veto or engineer feedback loop. |
| Wei et al. | *Applied Energy*, 2021 | [10.1016/j.apenergy.2021.117024](https://doi.org/10.1016/j.apenergy.2021.117024) | No | Partial | Partial | No | No | Combines fixed-box robust optimization with Nash P2P trading; uncertainty box is not calibrated from forecaster's own conformal errors. |
| Vázquez-Canteli & Nagy | *Applied Energy*, 2019 | [10.1016/j.apenergy.2018.11.002](https://doi.org/10.1016/j.apenergy.2018.11.002) | Partial | No | No | No | No | Review of RL for demand response; documents constraint violations and sample inefficiency of model-free RL vs MILP. |
| Lu et al. | *Applied Energy*, 2020 | [10.1016/j.apenergy.2020.115473](https://doi.org/10.1016/j.apenergy.2020.115473) | Partial | No | No | No | No | Multi-agent DRL for discrete manufacturing DR; relies on soft penalties without deterministic safety projection or human approval gate. |
| Dalal et al. | *arXiv*, 2018 | [10.48550/arXiv.1801.08757](https://doi.org/10.48550/arXiv.1801.08757) | Partial | No | No | No | No | Safe exploration via QP action-projection safety layer; general continuous-control benchmark, not industrial energy MAS. |
| Kath & Ziel | *Int. J. Forecasting*, 2021 | [10.1016/j.ijforecast.2020.09.006](https://doi.org/10.1016/j.ijforecast.2020.09.006) | No | No | Partial | No | No | Conformal prediction intervals for day-ahead and intraday electricity markets; stops at forecasting without closed-loop robust scheduling. |
| Gibbs & Candès | *NeurIPS*, 2021 | [10.48550/arXiv.2106.00170](https://doi.org/10.48550/arXiv.2106.00170) | No | No | Partial | No | No | Adaptive Conformal Inference (ACI) under distribution shift; general theory we integrate into Forecasting + Risk scheduling agents. |
| Li et al. | *WWW '10*, 2010 | [10.1145/1772690.1772758](https://doi.org/10.1145/1772690.1772758) | Partial | No | No | No | Partial | Disjoint LinUCB contextual bandit for web recommendation; we constrain it inside a deterministic industrial safety envelope. |
| Elmachtoub & Grigas | *Management Science*, 2022 | [10.1287/mnsc.2020.3922](https://doi.org/10.1287/mnsc.2020.3922) | Partial | No | No | No | No | Smart "Predict, then Optimize" (SPO) decision-focused loss; single-agent setting without multi-agent negotiation, risk, or HITL feedback. |
| **Energy Scheduling Assistant (Ours)** | **M.Tech Thesis, 2026** | `python -m experiments.run_all` | **Yes** | **Yes** | **Yes** | **Yes** | **Yes** | **Unified closed-loop, deterministic-safety-vetoed 20-agent system integrating C1–C5 across 5 real factories × 5 seeds × 120 rolling days.** |

---

## 7. Root-Cause Breakdown: Why Real-Day "Limits Held" Fell (96.2% → 91.1%) (`EXP-B5-LIMITS`)

Reproduced via `python -m experiments.analyze_b5_b6` across all 5 plants × 120 rolling days (600 plant-days, seed 1; outputs in `outputs/experiments/b5_limit_failure_breakdown.csv`, `b5_limit_failure_by_hour.csv`, `fig_b5_limit_failures.png`, `b5_summary.json`):

| System | Failed Days (of 600) | Limits Held (%) | Baseline Also Failed | Shift-Only Failed | Failed at 10% Flex | Failed at 20% Flex |
|---|---:|---:|---:|---:|---:|---:|
| **Current System (Phase 1 Fixed, 20% flex)** | 23 | 96.17% | 6 | 17 | 0 | 23 |
| **Full Closed-Loop MAS (Ours, seed 1)** | 77 | 87.17% *(5-seed mean 91.13%)* | **47 (61.0%)** | 30 | **64 (83.1%)** | **13** |

**Honest root-cause explanation:**
1. **Narrower corrective corridor (`±10%` vs `±20%`):** In Phase 1 Fixed, every day uses `20%` hourly flexibility, so `apply_to_actual()` has a wide `±20%` corrective corridor around real load `Na` to absorb real-day spikes above the warm-up `peak_cap`/`max_load`. In Full Closed-Loop MAS, the Preference Bandit learns that the simulated engineer prefers conservative `10%`-flexibility plans (raising approval from 21.6% to 64.6%). That narrower `±10%` corridor accounts for **64 of the 77 failing days (83.1%)** — dominated by `paper` `peak_cap` (18 shift-only + 12 baseline-also-failed days at 10% flex) and `cement_1` `peak_cap` (17 baseline-also-failed + 9 shift-only days at 10% flex).
2. **Baseline-already-failing days:** **47 of 77 (61.0%)** failing days occur on days where the unshifted real-day baseline load itself already breached the 60-day warm-up limit.
3. **Confirmed by ablation (EV-5):** Removing the Preference Bandit restores real-day limits held to **96.5%** (higher than Phase 1 Fixed's 96.2%), and on days where Full MAS chose 20% flexibility it had only **13** failed days vs Phase 1 Fixed's **23**. This is a genuine flexibility-vs-approval corridor trade-off, not a deterministic safety failure.

---

## 8. Research Comparison: Centralized Robust Solver vs Agent Revision Loop — Methods A / B / C / D (`EXP-B6-ABCD`)

Reproduced via `python -m experiments.analyze_b5_b6 --only-b6` on a documented subset of **2 plants (`steel`, `cement_1`) × 3 seeds (`1, 2, 3`) × 60 rolling days = 360 paired plant-days**, using identical forecasts, identical strictly causal ACI conformal intervals, identical frozen 20-scenario sets, and the same `≥80%` stress-scenario pass criterion (outputs in `outputs/experiments/b6_method_abcd_comparison.csv`, `b6_method_abcd_summary.json`, `fig_b6_method_abcd.png`):

| Method | READY Days (of 360) | HOLD Days | Released Violations | Realised Saving (\$/day) | Realised CO₂ (kg/day) | Solver Calls / Day | Median Runtime (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A — Standard** (nominal LP) | 360 (100.0%) | 0 | **6 (1.67%)** | \$29.69 ± \$24.83 | 197.15 ± 175.95 | 1.00 | 8.91 |
| **B — Detection only** (stress-test P1, HOLD on fail) | 14 (3.9%) | 346 | **0 (0.0%)** | \$0.22 ± \$0.25 | 1.57 ± 1.72 | 1.00 | 9.59 |
| **C — Agent-assisted revision** (P1 → critique → P2/P3) | 14 (3.9%) | 346 | **0 (0.0%)** | \$0.22 ± \$0.25 | 1.57 ± 1.72 | 1.00 | 9.65 |
| **D — Centralized robust solver** (single LP with 80% scenarios) | **76 (21.1%)** | 284 | **0 (0.0%)** | **\$3.74 ± \$2.33** | **28.15 ± 19.68** | **0.22** | **0.22** |

*Paired Wilcoxon C vs D (n=360 plant-days): saving p < 0.0001, runtime p = 0.0003.*

**Honest finding (GR-10):**
- On these 360 rolling-origin plant-days with tight 60-day warm-up limits, **Method D (centralized robust solver) outperforms Method C (agent-assisted revision)** — releasing **76 vs 14 READY days** with **0 released violations**, higher realised saving (**\$3.74 vs \$0.22/day**), and lower computation (**0.22 vs 1.00 solver calls/day**, **0.22 vs 9.65 ms median** because baseline-infeasible days short-circuit before calling the solver and feasible days are solved in one joint LP across the 80% scenario envelope).
- **Plain takeaway:** The simpler centralized robust solver is enough for pure robust optimization; the agent revision layer does **not** beat a joint robust LP on raw optimization efficiency — its value is **explicit step-by-step traceability, typed critiques, candidate diffs (P1 → P2 → P3), auditability, and human-in-the-loop review** (and on full-year live plant configs such as `steel 2018-11-02` and `2018-10-25`, P1 → P2/P3 revision recovers stress-passing plans cleanly).

# Results Summary - AI-Based Energy Optimization System

_Generated from the output files by `report_agent.py`. Nothing below is typed in by hand._

## 1. Data provenance
* Data source: **`steel_germany_2018`** - real hourly energy use of a steel plant in South Korea in 2018 (UCI dataset 851, 'Steel Industry Energy Consumption'), with its light / medium / maximum load-period schedule as the operating mode. Electricity price and grid carbon intensity are also real, but German: the 2018 hourly day-ahead price (EPEX, DE-AT-LU / DE-LU) and the carbon intensity of the German public generation mix (IPCC AR5 life-cycle factors), from Energy-Charts / Bundesnetzagentur SMARD (CC BY 4.0). The plant is modelled as if it bought its power in the German market.
* Derived or assumed (not measured): continuous/batch load split, equipment loads, operating limits, the 20% shiftable share. **No chemical-plant SCADA data is used or claimed.** See `outputs/metrics/data_dictionary.csv`.
* 8760 hourly rows, 2018-01-01 00:00:00 to 2018-12-31 23:00:00; missing values 0, duplicate timestamps 0.

## 2. Forecasting (day-ahead, 24 h horizon)
Chronological split: train 6855 rows (2018-01-08 to 2018-10-21), test 1714 rows (2018-10-21 to 2018-12-31). Feature set chosen by walk-forward validation inside the training region only (`uniform_calendar`); the test set was scored once.

| model | feature_set | role | MAE | RMSE | WAPE_pct | MAPE_pct | R2 |
|---|---|---|---|---|---|---|---|
| linear_regression | uniform | ablation | 55.54 | 72.17 | 43.11 | 108.91 | 0.538 |
| xgboost | uniform | ablation | 38.74 | 59.04 | 30.07 | 44.28 | 0.691 |
| linear_regression | process_aware | ablation | 56.15 | 72.33 | 43.58 | 111.27 | 0.536 |
| xgboost | process_aware | ablation | 37.43 | 58.27 | 29.05 | 42.74 | 0.699 |
| linear_regression | uniform_calendar | primary | 55.92 | 71.39 | 43.40 | 106.83 | 0.548 |
| xgboost | uniform_calendar | primary | 38.73 | 60.10 | 30.06 | 39.23 | 0.680 |
| linear_regression | process_aware_calendar | ablation | 56.82 | 71.75 | 44.10 | 110.10 | 0.544 |
| xgboost | process_aware_calendar | ablation | 38.12 | 58.78 | 29.59 | 38.64 | 0.694 |
| naive_same_hour_yesterday | - | baseline | 64.34 | 99.13 | 49.94 | 105.03 | 0.129 |
| naive_same_hour_last_week | - | baseline | 53.78 | 85.76 | 41.75 | 86.70 | 0.348 |

* XGBoost beats the best naive baseline (same hour last week: MAPE 86.70%) and linear regression (MAPE 106.83%).
* Proposal targets: MAPE <= 9.7% **NOT met** (39.23%); R2 >= 0.91 **NOT met** (0.680). The targets came from literature on aggregate industrial load; this plant's hourly load swings between about 10 kWh at night and several hundred kWh in production hours, which inflates percentage errors.
* Ablation - Process-aware features changed XGBoost test RMSE by -1.3% versus uniform lag features (58.3 vs 59.0 kWh). That is within noise: this experiment gives no evidence that the process-aware recipe helps on this data.

## 3. Optimization over 71 test days (actual-load baseline)
Weights are normalised (alpha + beta = 1). "Shifting only" removes the part of the saving that comes from using up to 2% less energy, so savings from moving load in time are never confused with savings from producing less.

| scenario | cost saving % | CO2 reduction % | cost saving % (shifting only) | CO2 reduction % (shifting only) | energy change % | days passing all constraints % |
|---|---|---|---|---|---|---|
| balanced | 5.79 | 2.97 | 3.79 | 0.97 | -2.00 | 100.00 |
| balanced_energy_neutral | 3.79 | 0.95 | 3.79 | 0.95 | 0.00 | 100.00 |
| carbon_heavy | 5.57 | 3.08 | 3.57 | 1.08 | -2.00 | 100.00 |
| carbon_only | 3.16 | 3.21 | 1.16 | 1.21 | -2.00 | 100.00 |
| cost_heavy | 5.87 | 2.83 | 3.90 | 0.85 | -1.97 | 100.00 |
| cost_only | 5.90 | 2.69 | 3.95 | 0.75 | -1.94 | 100.00 |
| rule_based_peak_shaving | 1.16 | 0.17 | 1.16 | 0.17 | -0.00 | 80.28 |

* Balanced plan: **5.8% cost saving, 2.97% CO2 reduction** on average - but only 3.8% and 0.97% of that come from shifting; the rest is the 2% energy band.
* Energy-neutral shifting (the cleanest claim): **3.8% cost, 0.95% CO2** (5 $/day, 10 kg CO2/day).
* Proposal targets: cost reduction 12-18% **NOT met**; CO2 avoided >= 85 kg/day **NOT met** under energy-neutral shifting (10 kg/day; 36 kg/day if the 2% energy reduction is counted).
* The optimizer beats a rule-based peak-shaving comparator (1.2% cost) and respects every constraint on 100% of days; the comparator passes all constraints on only 80% of days.
* Median solve time: 5 ms per day (target < 100 ms: **met**).

### Planning on forecasts instead of actual load
| scenario | cost saving % | CO2 reduction % | days passing all constraints % |
|---|---|---|---|
| balanced | 5.55 | 3.03 | 100.00 |
| balanced_energy_neutral | 3.55 | 1.03 | 100.00 |
| carbon_heavy | 5.33 | 3.15 | 100.00 |
| carbon_only | 3.23 | 3.27 | 100.00 |
| cost_heavy | 5.63 | 2.90 | 100.00 |
| cost_only | 5.66 | 2.74 | 100.00 |
| rule_based_peak_shaving | 1.18 | 0.20 | 98.59 |

Savings are measured against the baseline used for planning (the forecast), so these figures show plan quality, not realised savings.

### Predict, then measure: plans made on the forecast, applied to the real day
| plan | how it is followed | promised $/day | real $/day | ideal $/day | % of ideal kept | days saving money % | days inside every limit % |
|---|---|---|---|---|---|---|---|
| balanced | plan followed exactly | 10.1 | 10.1 | 9.6 | 105.2 | 100.0 | 1.4 |
| balanced | plan with on-the-day correction | 10.1 | 8.0 | 9.6 | 83.1 | 97.2 | 100.0 |
| balanced_energy_neutral | plan followed exactly | 5.5 | 5.5 | 5.2 | 105.9 | 100.0 | 1.4 |
| balanced_energy_neutral | plan with on-the-day correction | 5.5 | 4.4 | 5.2 | 84.3 | 100.0 | 100.0 |

The plan is followed as kWh moved. "On-the-day correction" changes the planned moves as little as possible so every limit holds on the real load; "followed exactly" does not, and breaks limits whenever the forecast was wrong.

## 4. Binding-constraint attribution (original contribution)
For each constraint family: how often its dual value is positive (it limits the optimum) and how much extra saving a counterfactual relaxation would unlock.

| constraint | type | % days limiting (dual > 0) | extra cost saving $/day if relaxed | extra CO2 saving kg/day if relaxed | relaxation tested |
|---|---|---|---|---|---|
| production_preservation | policy (energy band) | 100 | 2.16 | 12.62 | production floor -1% of baseline energy |
| shiftable_load | operational flexibility | 100 | 0.52 | 1.01 | shiftable share +10% |
| peak_cap | contractual | 17 | 0.01 | 0.22 | peak cap +10% |
| min_operating_load | physical | 7 | 0.00 | 0.00 | lower bound -10% |
| daily_energy_budget | policy (energy band) | 0 | 0.00 | 0.00 | daily energy budget +1% of baseline energy |
| max_operating_load | physical | 0 | 0.00 | 0.00 | upper bound +10% |
| ramp_limit | physical | 0 | 0.00 | 0.00 | ramp limit +10% |

Reading it: relaxing the production-band constraints "saves" money only by producing less energy, so it is a policy lever, not a free saving. Among physical and operational limits, shiftable-load flexibility is the one that matters most.

## 5. Audit trail
37 run(s) logged in `outputs/audit_logs/audit_log.csv` (run id, UTC timestamp, input hash, seed, model version, constraint verdict). Rows are append-only.

## 6. Limitations (state these in the paper)
1. Load (South Korea) and market signals (Germany) come from different countries; the plant is modelled as if it bought its power in the German day-ahead market. Price is the wholesale energy component only.
2. Operating limits are derived from percentiles of the load and the 20% shiftable share is an assumption; a real plant would supply both.
3. Carbon intensity uses generation-weighted IPCC life-cycle factors with lignite at the coal value, which understates lignite's direct emissions.
4. One plant and one year (2018); the test period covers late October to December only.
5. Plans made on forecasts are evaluated against the forecast baseline, not against realised load.

## 7. Reproduce
`pip install -r requirements.txt && python run_pipeline.py && streamlit run dashboard/app.py` (seed 42).

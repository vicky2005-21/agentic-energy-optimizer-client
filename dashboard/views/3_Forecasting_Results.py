import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import common as D
from src.utils import config as C

D.header("Forecasting results",
         "Each model predicts the load 24 hours ahead from information at least a day old. Scores below are on the last "
         "20% of the year, which no model saw during training or model selection.")

pred = D.require(C.TEST_PREDICTIONS_FILE, "python run_pipeline.py", parse_dates=("timestamp",))
mt = D.require(C.MODEL_METRICS_FILE, "python run_pipeline.py")
wf = D.require(C.WALK_FORWARD_FILE, "python run_pipeline.py")
fi = D.require(C.FEATURE_IMPORTANCE_FILE, "python run_pipeline.py")
ab = D.require(C.ABLATION_FILE, "python run_pipeline.py")
lv = D.require(C.FORECAST_LEVELS_FILE, "python run_pipeline.py")
bd = D.require(C.FORECAST_ERROR_BREAKDOWN_FILE, "python run_pipeline.py")
sel = D.require(C.MODEL_SELECTION_FILE, "python run_pipeline.py")
card = D.load_json(C.MODEL_CARD_FILE)
xg = mt[(mt.role == "primary") & (mt.model == "xgboost")].iloc[0]
xg_day = lv[(lv.model == "XGBoost") & (lv.level == "daily energy")].iloc[0]
best_naive = mt[mt.role == "baseline"].sort_values("RMSE").iloc[0]

# ---- accuracy in plain words ------------------------------------------------------------
st.subheader("How accurate is the forecast?")
D.readout([
    ("Hourly error (WAPE)", f"{xg['WAPE_pct']:.0f}%", "total miss as a share of total energy"),
    ("Average miss per hour", f"{xg['MAE']:.0f} kWh", f"typical hour uses {pred['actual'].mean():.0f} kWh"),
    ("Variation explained (R2)", f"{xg['R2']:.2f}", "1.00 would be perfect"),
    ("Daily-energy error", f"{xg_day['WAPE_pct']:.0f}%", "miss on each day's total energy"),
    ("Better than the best simple rule", f"{(1 - xg['RMSE'] / best_naive['RMSE']) * 100:.0f}%",
     f"lower RMSE than '{best_naive['model'].replace('naive_', '').replace('_', ' ')}'"),
])
st.markdown(f"""
* **In plain words:** for every 100 kWh the plant really used in the test period, the forecast was off by about
  {xg['WAPE_pct']:.0f} kWh in total, counting every hour. Over whole days the miss is about {xg_day['WAPE_pct']:.0f}%.
* **Is that good enough?** For this system the forecast only has to be good enough for the plan to work. The page
  **Predict tomorrow, then measure** shows that plans built on this forecast still save money on every test day and keep
  every operating limit, so for its purpose the answer is yes.
* **Why not MAPE?** The older 'average percentage error' (MAPE: {xg['MAPE_pct']:.0f}%) divides each hour's miss by that
  hour's load. At night this plant draws only about 10 kWh, so a 5 kWh miss counts as 50%. WAPE weighs each hour by its
  energy and is the fairer measure here.
""")
st.dataframe(lv.rename(columns={"model": "Model", "level": "Level", "WAPE_pct": "WAPE %", "MAPE_pct": "MAPE %", "R2": "R squared"})
             .style.format({"MAE": "{:,.1f}", "RMSE": "{:,.1f}", "WAPE %": "{:.1f}", "MAPE %": "{:.1f}", "R squared": "{:.3f}"}),
             hide_index=True, width="stretch")
st.caption("Hourly = each hour scored on its own. Daily energy = each day's total scored. MAE and RMSE are in kWh.")

# ---- what every accuracy measure means ------------------------------------------------------
st.subheader("What each accuracy measure means")
st.markdown("""
Every measure compares two numbers for each hour: what the plant **really used** (the actual load, *y*) and what the
model **predicted** a day earlier (the forecast, *ŷ*). The difference *y − ŷ* is the **error** (also called the
**residual**). The measures differ only in how they add the errors up. *n* is the number of hours scored.
""")
mean_load = pred["actual"].mean()
guide = pd.DataFrame([
    ("MAE", "Mean absolute error", "kWh",
     "The average size of the miss, ignoring whether the forecast was too high or too low.",
     f"On a typical hour the forecast is off by {xg['MAE']:.0f} kWh (the average hour uses {mean_load:.0f} kWh).",
     "Lower is better; 0 is perfect."),
    ("RMSE", "Root mean squared error", "kWh",
     "Like MAE, but each miss is squared before averaging, so big misses count much more than small ones.",
     f"{xg['RMSE']:.0f} kWh. RMSE is always at least MAE; the gap shows how often the model makes large misses.",
     "Lower is better; 0 is perfect."),
    ("WAPE", "Weighted absolute percentage error", "%",
     "All the misses added up, divided by all the energy actually used. A percentage that is not distorted by quiet hours.",
     f"For every 100 kWh really used, the forecast missed {xg['WAPE_pct']:.0f} kWh in total.",
     "Lower is better; 0% is perfect. The main measure on this website."),
    ("MAPE", "Mean absolute percentage error", "%",
     "Each hour's miss as a percentage of that hour's load, then averaged. Small hours get the same say as big hours.",
     f"{xg['MAPE_pct']:.0f}%. Inflated by night hours: a 5 kWh miss on a 10 kWh hour counts as 50%.",
     "Lower is better, but unreliable when loads are near zero."),
    ("R²", "Coefficient of determination ('R squared')", "none",
     "How much of the ups and downs in the load the model explains, compared with always guessing the average load.",
     f"{xg['R2']:.2f}: the forecast removes {xg['R2'] * 100:.0f}% of the squared error that 'always guess the average' would make.",
     "1 is perfect, 0 is no better than the average, below 0 is worse than the average."),
], columns=["Measure", "Full name", "Unit", "What it measures", "This project's value, in words", "How to read it"])
st.dataframe(guide, hide_index=True, width="stretch")

st.markdown("**The formulas**")
f1, f2 = st.columns(2)
with f1:
    st.latex(r"\text{MAE}=\frac{1}{n}\sum_{t=1}^{n}\lvert y_t-\hat y_t\rvert")
    st.latex(r"\text{RMSE}=\sqrt{\frac{1}{n}\sum_{t=1}^{n}(y_t-\hat y_t)^2}")
    st.latex(r"R^2=1-\frac{\sum_t (y_t-\hat y_t)^2}{\sum_t (y_t-\bar y)^2}")
with f2:
    st.latex(r"\text{WAPE}=100\%\times\frac{\sum_{t}\lvert y_t-\hat y_t\rvert}{\sum_{t} y_t}")
    st.latex(r"\text{MAPE}=\frac{100\%}{n}\sum_{t=1}^{n}\frac{\lvert y_t-\hat y_t\rvert}{y_t}")
    st.latex(r"\text{Bias}=\frac{1}{n}\sum_{t=1}^{n}(\hat y_t-y_t)")
st.caption("ȳ is the average actual load over the scored hours. Bias is positive when the forecast is too high on average. "
           "MAPE divides by each hour's load, so hours with a load near zero can make it very large.")

st.markdown("**A worked example with six real hours from the test period**")
ex_day = pred[(pred["timestamp"].dt.hour.between(6, 11)) & (pred["actual"] > 50)]
ex = pred[pred["timestamp"].dt.date == ex_day["timestamp"].dt.date.iloc[0]]
ex = ex[ex["timestamp"].dt.hour.between(6, 11)][["timestamp", "actual", "pred_xgboost"]].copy()
ex["error"] = ex["actual"] - ex["pred_xgboost"]
ex["abs_error"] = ex["error"].abs()
ex["sq_error"] = ex["error"] ** 2
ex["pct_error"] = ex["abs_error"] / ex["actual"] * 100
show_ex = ex.assign(timestamp=ex["timestamp"].dt.strftime("%Y-%m-%d %H:00"))
show_ex.columns = ["Hour", "Actual y (kWh)", "Forecast ŷ (kWh)", "Error y − ŷ", "|Error|", "Error²", "|Error| / y (%)"]
st.dataframe(show_ex.style.format({c: "{:.1f}" for c in show_ex.columns[1:]}), hide_index=True, width="stretch")
k = len(ex)
mae_ex, rmse_ex = ex["abs_error"].mean(), ex["sq_error"].mean() ** 0.5
wape_ex, mape_ex = ex["abs_error"].sum() / ex["actual"].sum() * 100, ex["pct_error"].mean()
r2_ex = 1 - ex["sq_error"].sum() / ((ex["actual"] - ex["actual"].mean()) ** 2).sum()
st.markdown(f"""
* **MAE** = sum of |Error| ÷ {k} = {ex['abs_error'].sum():.1f} ÷ {k} = **{mae_ex:.1f} kWh**
* **RMSE** = √(sum of Error² ÷ {k}) = √({ex['sq_error'].sum():,.0f} ÷ {k}) = **{rmse_ex:.1f} kWh** (larger than MAE because
  the biggest miss, {ex['abs_error'].max():.1f} kWh, is squared)
* **WAPE** = sum of |Error| ÷ sum of actual = {ex['abs_error'].sum():.1f} ÷ {ex['actual'].sum():.1f} = **{wape_ex:.1f}%**
* **MAPE** = average of the last column = **{mape_ex:.1f}%**
* **R²** = 1 − (sum of Error²) ÷ (sum of squared distances from the average actual, {ex['actual'].mean():.1f} kWh) = **{r2_ex:.2f}**.
  Over only six hours R² can swing a lot; it is meaningful over many hours, as in the table above.
""")
D.note("<b>Which number to quote.</b> Say: <i>'Day-ahead, the forecast misses about "
       f"{xg['WAPE_pct']:.0f}% of the energy hour by hour (WAPE) and about {xg_day['WAPE_pct']:.0f}% of each day's total; "
       f"the average hourly miss is {xg['MAE']:.0f} kWh (MAE), and it beats the best simple rule by "
       f"{(1 - xg['RMSE'] / best_naive['RMSE']) * 100:.0f}% on RMSE.'</i> Use MAE and RMSE for size in kWh, WAPE for a "
       "percentage, R² for 'how much of the pattern is captured', and avoid MAPE on loads that go near zero.")

with st.expander("Other words used on this page"):
    st.markdown(f"""
* **Training period / test period.** The model learns from the first {C.TRAIN_FRACTION:.0%} of the year and is scored
  once on the last {1 - C.TRAIN_FRACTION:.0%}, which it never saw. Scores on the test period are the honest ones.
* **Validation (walk-forward).** To choose between set-ups without touching the test period, the training period is cut
  into {C.WALK_FORWARD_FOLDS} rounds: train on everything up to a date, score on the next weeks, move forward, repeat.
* **Day-ahead (24-hour horizon).** Every input is at least 24 hours old when the forecast is made, as it would be in reality.
* **Simple rules (naive baselines).** 'Same hour yesterday' and 'same hour last week' copy an earlier reading. A model is
  only useful if it beats them.
* **Bias.** The average of forecast minus actual. Positive: the forecast is usually too high.
* **Residual.** Actual minus forecast for one hour; the scatter chart below plots them.
* **Feature importance.** How much each input helped the XGBoost model reduce its error during training.
* **Hourly vs daily-energy level.** Hourly scores each hour; daily energy adds up each day first, so misses in opposite
  directions within a day cancel. Daily energy matters most for planning, because the plan moves energy within a day.
* **XGBoost.** Gradient-boosted decision trees: hundreds of small if-then trees, each one correcting the mistakes of the
  ones before it. **Linear regression** fits one straight-line formula and is the simpler comparison model.
""")

# ---- look at the forecast ---------------------------------------------------------------
st.subheader("Actual against predicted")
options = {"XGBoost (selected model)": "pred_xgboost", "Linear regression": "pred_linear_regression",
           "Same hour last week (simple rule)": "pred_naive_same_hour_last_week",
           "Same hour yesterday (simple rule)": "pred_naive_same_hour_yesterday"}
c1, c2 = st.columns([2, 3])
choice = c1.selectbox("Model", list(options))
lo, hi = pred["timestamp"].min().date(), pred["timestamp"].max().date()
rng = c2.date_input("Date range", (lo, min(hi, (pd.Timestamp(lo) + pd.Timedelta(days=13)).date())), min_value=lo, max_value=hi)
col = options[choice]
p = pred[(pred["timestamp"].dt.date >= rng[0]) & (pred["timestamp"].dt.date <= rng[-1])] if len(rng) == 2 else pred
if p.empty:
    st.info("No predictions in this range. Pick dates between the first and last test day.")
    st.stop()
st.plotly_chart(D.line_chart(p, "timestamp", {"actual": ("Actual", D.INK), col: (choice, D.OPT)},
                             "Actual and predicted load", "kWh per hour", 330), width="stretch")
p = p.assign(residual=p["actual"] - p[col])
a, b = st.columns(2)
fig = go.Figure(go.Scatter(x=p[col], y=p["residual"], mode="markers", marker=dict(color=D.OPT, size=5, opacity=.45)))
fig.update_layout(title="Errors against prediction", xaxis_title="Predicted kWh", yaxis_title="Actual minus predicted", hovermode="closest")
a.plotly_chart(D.style(fig, 300, legend=False), width="stretch")
err = p.assign(h=p["timestamp"].dt.hour, ae=p["residual"].abs()).groupby("h")["ae"].mean()
b.plotly_chart(D.bar_chart(err.index, err.values, "Average error by hour of day", D.OPT, "MAE (kWh)", 300), width="stretch")

# ---- where the errors are --------------------------------------------------------------------
st.subheader("Where the errors come from")
dt = bd[bd.group == "day type"].sort_values("share_of_total_error_pct", ascending=False)
om = bd[bd.group == "operating mode"].sort_values("share_of_total_error_pct", ascending=False)
names = {"value": "Group", "hours": "Hours", "actual_kwh": "Real energy kWh", "MAE_kwh": "Average miss kWh",
         "WAPE_pct": "WAPE %", "mean_bias_kwh": "Average bias kWh", "share_of_total_error_pct": "Share of all error %"}
fmt = {"Real energy kWh": "{:,.0f}", "Average miss kWh": "{:.1f}", "WAPE %": "{:.1f}", "Average bias kWh": "{:+.1f}",
       "Share of all error %": "{:.0f}"}
for title, tab in (("By type of day", dt), ("By operating mode (load period)", om)):
    st.markdown(f"**{title}**")
    st.dataframe(tab.drop(columns="group").rename(columns=names).style.format(fmt), hide_index=True, width="stretch")
worst = dt.iloc[0]
high_bias = om.sort_values("mean_bias_kwh", ascending=False).iloc[0]
st.markdown(f"""
* Most of the error is on **{worst['value']}** ({worst['share_of_total_error_pct']:.0f}% of all error), simply because most of
  the energy is used then.
* The relative error (WAPE) is highest on the quiet days, where small loads make every miss look large.
* A positive bias means the forecast was too high. It is largest in **{high_bias['value'].replace('_', ' ')}** hours
  ({high_bias['mean_bias_kwh']:+.0f} kWh on average): in the test period (late October to December) production slowed down
  towards the end of the year, which the model, trained on January to October, had not seen before.
""")

# ---- how the model was chosen and improved ----------------------------------------------------
st.subheader("How the model was chosen")
st.markdown(f"""
Every combination of **input set**, **XGBoost setting** and **target scale** (the load itself, or its logarithm) was scored
on {C.WALK_FORWARD_FOLDS} walk-forward rounds inside the training period. The lowest average error won; the test period
played no part. Selected: input set **{card.get('primary_feature_set')}**, setting **{card.get('xgboost_candidate')}**,
{'logarithm of the load' if card.get('log_target') else 'the load itself'} as target.
""")
s = sel.head(8).copy()
s["log_target"] = s["log_target"].map({True: "log(load)", False: "load"})
st.dataframe(s.rename(columns={"feature_set": "Input set", "candidate": "XGBoost setting", "log_target": "Target",
                               "walk_forward_RMSE": "Validation RMSE", "walk_forward_MAE": "Validation MAE",
                               "walk_forward_WAPE_pct": "Validation WAPE %", "selected": "Selected"})
             .style.format({"Validation RMSE": "{:.1f}", "Validation MAE": "{:.1f}", "Validation WAPE %": "{:.1f}"}),
             hide_index=True, width="stretch")
st.markdown("""
**What was changed to improve accuracy**
1. **Production calendar.** Most of the biggest misses were days the plant was closed (holidays, year-end, a summer
   shutdown). A plant always knows tomorrow is a shutdown day, so a 'planned shutdown' input was added. The plant's real
   calendar is not published, so it was reconstructed from the data: a day other than Sunday using under 40% of a normal
   weekday's energy.
2. **Learning the logarithm of the load.** Night hours (about 10 kWh) and production hours (several hundred kWh) then
   count more evenly, which cut the hourly error.
3. **Automatic choice** of input set, model setting and target scale on the validation period only.
4. **Fairer error measures** (WAPE, daily energy) alongside MAE, RMSE and R2.
""")
st.markdown("**Each input set with the selected model, on the test period**")
st.dataframe(ab.rename(columns={"feature_set": "Input set", "walk_forward_mean_RMSE": "Validation RMSE (standard XGBoost)",
                                "test_MAE": "Test MAE", "test_RMSE": "Test RMSE", "test_WAPE_pct": "Test WAPE %",
                                "test_MAPE_pct": "Test MAPE %", "test_R2": "Test R squared"})
             .style.format({c: "{:.2f}" for c in ["Validation RMSE (standard XGBoost)", "Test MAE", "Test RMSE", "Test WAPE %", "Test MAPE %"]}
                           | {"Test R squared": "{:.3f}"}), hide_index=True, width="stretch")
st.caption("The input sets score within about one percentage point of each other on the test period, which has only a few "
           "shutdown days. The production calendar mattered more in validation, which contains the summer shutdown and the "
           "autumn holidays.")

st.subheader("How the forecast could be improved further")
st.markdown("""
1. **The plant's own production plan**: planned shutdowns, shift schedules and order volumes for tomorrow. This is the
   biggest missing input; the calendar used here is only a reconstruction.
2. **More history**: one year means the model has seen each season once. Two or more years would teach it year-end and
   holiday behaviour.
3. **Separate models for working and non-working days**, or a model that first predicts whether the plant runs and then how much.
4. **Weather** at the plant's site, if its processes depend on temperature.
5. **Re-forecasting during the day** with the latest readings (shorter horizon), combined with the on-the-day correction.
6. **Forecast ranges, not single numbers** (for example 10th to 90th percentile), so the plan can be made robust to the
   likely error.
""")

# ---- detail tables ------------------------------------------------------------------------
with st.expander("All models on the test period"):
    st.dataframe(mt.rename(columns={"WAPE_pct": "WAPE %", "MAPE_pct": "MAPE %", "R2": "R squared"})
                 .style.format({"MAE": "{:.1f}", "RMSE": "{:.1f}", "WAPE %": "{:.1f}", "MAPE %": "{:.1f}", "R squared": "{:.3f}"}),
                 hide_index=True, width="stretch")
with st.expander("What the selected model relies on (feature importance)"):
    top = fi.head(12).iloc[::-1]
    fig = go.Figure(go.Bar(x=top["importance"], y=top["feature"], orientation="h", marker_color=D.INK))
    fig.update_layout(title=f"Feature importance, {card.get('primary_feature_set', '')}", xaxis_title="Share of total gain", hovermode="closest")
    st.plotly_chart(D.style(fig, 380, legend=False), width="stretch")
with st.expander("Walk-forward rounds, per input set"):
    st.dataframe(wf[["feature_set", "model", "fold", "test_start", "test_end", "MAE", "RMSE", "WAPE_pct", "R2"]]
                 .rename(columns={"WAPE_pct": "WAPE %", "R2": "R squared"})
                 .style.format({"MAE": "{:.1f}", "RMSE": "{:.1f}", "WAPE %": "{:.1f}", "R squared": "{:.3f}"}),
                 hide_index=True, width="stretch", height=300)

D.source(C.TEST_PREDICTIONS_FILE, C.MODEL_METRICS_FILE, C.FORECAST_LEVELS_FILE, C.FORECAST_ERROR_BREAKDOWN_FILE,
         C.MODEL_SELECTION_FILE, C.ABLATION_FILE)

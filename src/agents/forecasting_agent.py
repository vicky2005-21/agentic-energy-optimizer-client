"""Forecasting Agent - day-ahead hourly load forecasting.

Models: Linear Regression (baseline) and XGBoost (main), trained on each feature set
(uniform, process_aware and, when the data has a production calendar, the same two with
the calendar added). Two naive baselines are scored too.

Protocol (no leakage):
  1. Chronological split: first 80 % train, last 20 % test (never shuffled).
  2. Walk-forward validation runs ONLY inside the training region (expanding window,
     5 folds). The feature set, the XGBoost candidate (config.XGB_CANDIDATES) and whether
     the model learns log(load) are all chosen by mean walk-forward RMSE - the test set
     is never used for any choice.
  3. Final models are fit on the training region and scored once on the test set.
  4. Predictions are floored at zero: a plant cannot draw negative load, and a negative
     forecast would make the day's scheduling problem infeasible.

Accuracy is reported per hour and per day. Besides MAE, RMSE and R2, WAPE (total absolute
error / total energy) is given: unlike MAPE it is not inflated by hours with very small load.
"""
from __future__ import annotations

import json
import platform

import numpy as np
import pandas as pd
import xgboost as xgb
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.utils import config as C


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "WAPE_pct": float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9) * 100),
            "MAPE_pct": float(np.mean(np.abs((y - p) / np.clip(np.abs(y), 1e-6, None))) * 100),
            "R2": r2_score(y, p)}


def _lr():
    return make_pipeline(StandardScaler(), LinearRegression())


def _xgb(params: dict | None = None, log_target: bool = False):
    model = xgb.XGBRegressor(**(params or C.XGB_BASE))
    if log_target:     # learn log(1 + load): errors on idle and production hours weigh more evenly
        return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
    return model


def _booster(model):
    return (model.regressor_ if isinstance(model, TransformedTargetRegressor) else model).get_booster()


def _predict(model, X) -> np.ndarray:
    return np.clip(model.predict(X), 0, None)          # load cannot be negative


def run() -> dict:
    C.ensure_dirs()
    feat = pd.read_csv(C.MODEL_FEATURES_FILE, parse_dates=["timestamp"])
    spec = json.load(open(C.FEATURE_COLUMNS_JSON))
    sets = {k: v for k, v in spec.items() if isinstance(v, list)}
    y = feat[C.TARGET_COL].values
    n = len(feat)
    split = int(n * C.TRAIN_FRACTION)
    train_idx, test_idx = np.arange(split), np.arange(split, n)
    start = int(n * C.WALK_FORWARD_START_FRACTION)
    edges = np.linspace(start, split, C.WALK_FORWARD_FOLDS + 1).astype(int)
    folds = [(np.arange(edges[k]), np.arange(edges[k], edges[k + 1])) for k in range(C.WALK_FORWARD_FOLDS)]

    # ---- walk-forward per feature set (linear regression and standard XGBoost) -------------
    wf_rows = []
    for set_name, cols in sets.items():
        X = feat[cols].values
        for k, (tr, te) in enumerate(folds):
            for name, mk in (("linear_regression", _lr), ("xgboost", _xgb)):
                m = mk().fit(X[tr], y[tr])
                row = {"feature_set": set_name, "model": name, "fold": k + 1,
                       "train_rows": len(tr), "test_rows": len(te),
                       "test_start": feat["timestamp"].iloc[te[0]], "test_end": feat["timestamp"].iloc[te[-1]]}
                row.update(metrics(y[te], _predict(m, X[te])))
                wf_rows.append(row)
    wf = pd.DataFrame(wf_rows)
    wf.to_csv(C.WALK_FORWARD_FILE, index=False)

    # ---- model selection: feature set x XGBoost candidate x log target, walk-forward only ----
    sel_rows = []
    for set_name, cols in sets.items():
        X = feat[cols].values
        for cand, params in C.XGB_CANDIDATES.items():
            for log_target in (False, True):
                scores = [metrics(y[te], _predict(_xgb(params, log_target).fit(X[tr], y[tr]), X[te])) for tr, te in folds]
                sel_rows.append({"feature_set": set_name, "candidate": cand, "log_target": log_target,
                                 "walk_forward_RMSE": np.mean([s["RMSE"] for s in scores]),
                                 "walk_forward_MAE": np.mean([s["MAE"] for s in scores]),
                                 "walk_forward_WAPE_pct": np.mean([s["WAPE_pct"] for s in scores])})
    sel = pd.DataFrame(sel_rows).sort_values("walk_forward_RMSE").reset_index(drop=True)
    sel["selected"] = sel.index == 0
    sel.to_csv(C.MODEL_SELECTION_FILE, index=False)
    best = sel.iloc[0]
    primary_set, cand, log_target = best["feature_set"], best["candidate"], bool(best["log_target"])
    params = C.XGB_CANDIDATES[cand]

    # ---- final fit on training region, single scoring on the test set --------------------
    preds = pd.DataFrame({"timestamp": feat["timestamp"].iloc[test_idx].values, "actual": y[test_idx]})
    rows, fitted = [], {}
    for set_name, cols in sets.items():
        X = feat[cols].values
        for name, mk in (("linear_regression", _lr), ("xgboost", lambda: _xgb(params, log_target))):
            m = mk().fit(X[train_idx], y[train_idx])
            p = _predict(m, X[test_idx])
            fitted[(set_name, name)] = m
            preds[f"pred_{name}_{set_name}"] = p
            role = "primary" if set_name == primary_set else "ablation"
            rows.append({"model": name, "feature_set": set_name, "role": role, **metrics(y[test_idx], p)})
    for nm, col in (("naive_same_hour_yesterday", "lag_24"), ("naive_same_hour_last_week", "lag_168")):
        p = feat[col].values[test_idx]
        preds[f"pred_{nm}"] = p
        rows.append({"model": nm, "feature_set": "-", "role": "baseline", **metrics(y[test_idx], p)})

    preds["pred_linear_regression"] = preds[f"pred_linear_regression_{primary_set}"]
    preds["pred_xgboost"] = preds[f"pred_xgboost_{primary_set}"]
    preds["residual_xgboost"] = preds["actual"] - preds["pred_xgboost"]
    preds.to_csv(C.TEST_PREDICTIONS_FILE, index=False)
    mt = pd.DataFrame(rows)
    mt.to_csv(C.MODEL_METRICS_FILE, index=False)

    # ---- ablation: each feature set with the selected XGBoost --------------------------------
    wf_x = wf[wf.model == "xgboost"].groupby("feature_set")["RMSE"].mean()
    ab = []
    for set_name in sets:
        t = mt[(mt.model == "xgboost") & (mt.feature_set == set_name)].iloc[0]
        ab.append({"feature_set": set_name, "walk_forward_mean_RMSE": wf_x[set_name],
                   "test_MAE": t["MAE"], "test_RMSE": t["RMSE"], "test_WAPE_pct": t["WAPE_pct"],
                   "test_MAPE_pct": t["MAPE_pct"], "test_R2": t["R2"]})
    pd.DataFrame(ab).to_csv(C.ABLATION_FILE, index=False)

    _accuracy_levels(preds)
    _error_breakdown(preds)

    # ---- save models + feature importance -------------------------------------------------------
    import joblib                     # imported here: the website reuses this module without it
    for (set_name, name), m in fitted.items():
        joblib.dump(m, C.MODELS_DIR / f"{name}_{set_name}.pkl")
    joblib.dump(fitted[(primary_set, "xgboost")], C.MODELS_DIR / "xgboost_model.pkl")
    joblib.dump(fitted[(primary_set, "linear_regression")], C.MODELS_DIR / "linear_regression_model.pkl")

    gain = _booster(fitted[(primary_set, "xgboost")]).get_score(importance_type="gain")
    fi = pd.DataFrame({"feature": sets[primary_set],
                       "importance": [gain.get(f"f{i}", 0.0) for i in range(len(sets[primary_set]))]})
    fi["importance"] = fi["importance"] / fi["importance"].sum()
    fi = fi.sort_values("importance", ascending=False)
    fi.to_csv(C.FEATURE_IMPORTANCE_FILE, index=False)

    card = {"primary_feature_set": primary_set, "xgboost_candidate": cand, "log_target": log_target,
            "selection_rule": "lowest mean walk-forward RMSE over feature set x XGBoost candidate x log target "
                              "(training region only)",
            "horizon_hours": C.FORECAST_HORIZON_H,
            "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
            "train_period": [str(feat['timestamp'].iloc[0]), str(feat['timestamp'].iloc[split - 1])],
            "test_period": [str(feat['timestamp'].iloc[split]), str(feat['timestamp'].iloc[-1])],
            "xgboost_params": params, "random_seed": C.RANDOM_SEED,
            "versions": {"xgboost": xgb.__version__, "sklearn": sklearn.__version__,
                         "python": platform.python_version()},
            "data_source": pd.read_csv(C.FINAL_DATASET, usecols=["data_source"])["data_source"].iloc[0]}
    json.dump(card, open(C.MODEL_CARD_FILE, "w"), indent=2)

    _figures(preds, wf, fi, primary_set)
    return {"primary_feature_set": primary_set, "metrics": mt, "walk_forward": wf,
            "ablation": pd.DataFrame(ab), "selection": sel}


def _accuracy_levels(preds: pd.DataFrame) -> None:
    """Accuracy of each model per hour and per day (daily energy)."""
    cols = {"XGBoost": "pred_xgboost", "Linear regression": "pred_linear_regression",
            "Same hour yesterday": "pred_naive_same_hour_yesterday", "Same hour last week": "pred_naive_same_hour_last_week"}
    day = preds.groupby(pd.to_datetime(preds["timestamp"]).dt.date)[["actual", *cols.values()]].sum()
    rows = []
    for label, c in cols.items():
        rows.append({"model": label, "level": "hourly", **metrics(preds["actual"], preds[c])})
        rows.append({"model": label, "level": "daily energy", **metrics(day["actual"], day[c])})
    pd.DataFrame(rows).to_csv(C.FORECAST_LEVELS_FILE, index=False)


def _error_breakdown(preds: pd.DataFrame) -> None:
    """Where the XGBoost errors are: by hour, operating mode, and day type."""
    ds = pd.read_csv(C.FINAL_DATASET, parse_dates=["timestamp"])
    keep = ["timestamp", "production_mode"] + (["planned_shutdown"] if "planned_shutdown" in ds.columns else [])
    d = preds[["timestamp", "actual", "pred_xgboost"]].merge(ds[keep], on="timestamp")
    t = pd.to_datetime(d["timestamp"])
    d["abs_error"] = (d["actual"] - d["pred_xgboost"]).abs()
    d["bias"] = d["pred_xgboost"] - d["actual"]
    day_type = np.where(t.dt.dayofweek == 6, "Sunday", np.where(t.dt.dayofweek == 5, "Saturday", "Monday-Friday"))
    if "planned_shutdown" in d.columns:
        day_type = np.where(d["planned_shutdown"] == 1, "Planned shutdown", day_type)
    out = []
    for group, key in (("hour of day", t.dt.hour.map(lambda h: f"{h:02d}:00")), ("operating mode", d["production_mode"]),
                       ("day type", pd.Series(day_type, index=d.index))):
        g = d.groupby(key).agg(hours=("actual", "size"), actual_kwh=("actual", "sum"),
                               abs_error_kwh=("abs_error", "sum"), mean_bias_kwh=("bias", "mean"))
        g["MAE_kwh"] = g["abs_error_kwh"] / g["hours"]
        g["WAPE_pct"] = g["abs_error_kwh"] / g["actual_kwh"].clip(lower=1e-9) * 100
        g["share_of_total_error_pct"] = g["abs_error_kwh"] / d["abs_error"].sum() * 100
        out.append(g.reset_index(names="value").assign(group=group))
    pd.concat(out)[["group", "value", "hours", "actual_kwh", "MAE_kwh", "WAPE_pct", "mean_bias_kwh",
                    "share_of_total_error_pct"]].to_csv(C.FORECAST_ERROR_BREAKDOWN_FILE, index=False)


def _figures(preds, wf, fi, primary_set):
    import matplotlib                 # imported here: the website reuses this module without it
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    w = preds.iloc[:24 * 14]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(w["timestamp"], w["actual"], label="Actual", lw=1.4, color="#1f2b3a")
    ax.plot(w["timestamp"], w["pred_xgboost"], label="XGBoost", lw=1.2, color="#2f7fc1")
    ax.plot(w["timestamp"], w["pred_linear_regression"], label="Linear regression", lw=0.9, color="#c9822b", alpha=.8)
    ax.set_ylabel("kWh / hour"); ax.set_title("Actual vs predicted load (first 14 test days)")
    ax.legend(ncol=3, frameon=False); fig.tight_layout(); fig.savefig(C.FIG_DIR / "actual_vs_predicted.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].scatter(preds["pred_xgboost"], preds["residual_xgboost"], s=4, alpha=.4, color="#2f7fc1")
    ax[0].axhline(0, color="#1f2b3a", lw=.8); ax[0].set_xlabel("Predicted kWh"); ax[0].set_ylabel("Residual"); ax[0].set_title("Residuals vs prediction")
    ax[1].hist(preds["residual_xgboost"], bins=40, color="#2f7fc1"); ax[1].set_title("Residual distribution")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "residuals.png", dpi=140); plt.close(fig)

    err = preds.assign(hour=pd.to_datetime(preds["timestamp"]).dt.hour, ae=lambda d: (d.actual - d.pred_xgboost).abs()).groupby("hour")["ae"].mean()
    fig, ax = plt.subplots(figsize=(7, 3.2)); ax.bar(err.index, err.values, color="#2f7fc1"); ax.set_xlabel("Hour of day"); ax.set_ylabel("MAE (kWh)"); ax.set_title("XGBoost error by hour")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "error_by_hour.png", dpi=140); plt.close(fig)

    top = fi.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4)); ax.barh(top["feature"], top["importance"], color="#1f2b3a"); ax.set_title(f"XGBoost feature importance ({primary_set})")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "xgboost_feature_importance.png", dpi=140); plt.close(fig)

    piv = wf[wf.model == "xgboost"].pivot(index="fold", columns="feature_set", values="RMSE")
    fig, ax = plt.subplots(figsize=(6.5, 3.4)); piv.plot(kind="bar", ax=ax, color=["#2f7fc1", "#1f2b3a", "#c9822b", "#7a8fa6"][:piv.shape[1]]); ax.set_ylabel("RMSE (kWh)"); ax.set_title("Walk-forward RMSE by fold (XGBoost)")
    plt.xticks(rotation=0); fig.tight_layout(); fig.savefig(C.FIG_DIR / "walk_forward_rmse.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    out = run()
    pd.set_option("display.width", 200)
    print("primary feature set:", out["primary_feature_set"])
    print(out["metrics"].round(3).to_string(index=False))
    print(out["ablation"].round(3).to_string(index=False))

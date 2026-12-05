"""Shelf-life regression: Random Forest vs Gradient Boosting vs XGBoost (owner: Daphné).

Pipeline
  1. load CSV (simulated by generate_dataset.py, or real observations via --data)
  2. preprocessing: one-hot encode categoricals, pass numeric features through
  3. 80/20 train/test split (stratified by food type) + 5-fold CV on train
  4. small hyper-parameter grid per model (GridSearchCV, scoring = neg MAE)
  5. report MAE, RMSE, R^2 on the held-out test set; linear baseline for reference
  6. save the best model to models/shelf_life_best.joblib (used by the web app)
  7. write results/regression_metrics.json and figures to assets/figures/

Usage:
    python -m src.tabular.generate_dataset
    python -m src.tabular.train_regression
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from .. import plot_style

CATEGORICAL = ["food_type", "storage_location", "packaging"]
NUMERIC = ["storage_temp_c", "humidity_pct", "ripeness_at_purchase", "bruised",
           "days_since_purchase", "visual_freshness_score"]
TARGET = "remaining_shelf_life_days"


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])


def candidate_models(seed: int):
    return {
        "Random Forest": (RandomForestRegressor(random_state=seed, n_jobs=-1),
                          {"model__n_estimators": [200], "model__max_depth": [None, 16],
                           "model__min_samples_leaf": [1, 3]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=seed),
                              {"model__n_estimators": [300], "model__learning_rate": [0.05, 0.1],
                               "model__max_depth": [3, 5]}),
        "XGBoost": (XGBRegressor(random_state=seed, n_jobs=-1, tree_method="hist", verbosity=0),
                    {"model__n_estimators": [400], "model__learning_rate": [0.05, 0.1],
                     "model__max_depth": [4, 6], "model__subsample": [0.9]}),
    }


def metrics(y, p) -> dict:
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/shelf_life_dataset.csv")
    ap.add_argument("--data-kind", default="simulated", choices=["simulated", "real"],
                    help="recorded in the results JSON so the blog labels it correctly")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fig-dir", default="assets/figures")
    ap.add_argument("--out", default="results/regression_metrics.json")
    ap.add_argument("--model-out", default="models/shelf_life_best.joblib")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    X, y = df[CATEGORICAL + NUMERIC], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=args.seed, stratify=df["food_type"])
    cv = KFold(5, shuffle=True, random_state=args.seed)

    results, fitted = {}, {}
    # Linear baseline (no tuning) - shows why non-linear trees are needed
    base = Pipeline([("prep", make_preprocessor()), ("model", LinearRegression())]).fit(X_tr, y_tr)
    results["Linear Regression (baseline)"] = {**metrics(y_te, base.predict(X_te)), "train_time_s": 0.0,
                                               "best_params": {}, "cv_MAE": None}

    for name, (est, grid) in candidate_models(args.seed).items():
        t0 = time.time()
        pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=1)
        gs.fit(X_tr, y_tr)
        dt = time.time() - t0
        fitted[name] = gs.best_estimator_
        results[name] = {**metrics(y_te, gs.predict(X_te)), "train_time_s": round(dt, 1),
                         "best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
                         "cv_MAE": float(-gs.best_score_)}
        print(f"{name:20s} MAE={results[name]['MAE']:.3f} RMSE={results[name]['RMSE']:.3f} "
              f"R2={results[name]['R2']:.4f}  ({dt:.0f}s)")

    best = min(fitted, key=lambda n: results[n]["MAE"])
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": fitted[best], "features": CATEGORICAL + NUMERIC, "name": best,
                 "data_kind": args.data_kind}, args.model_out, compress=3)

    # Permutation importance of the best model on raw (pre-encoding) features
    pi = permutation_importance(fitted[best], X_te, y_te, n_repeats=5, random_state=args.seed,
                                scoring="neg_mean_absolute_error")
    importance = dict(sorted(zip(X.columns, pi.importances_mean.tolist()), key=lambda t: -t[1]))

    per_food = (pd.DataFrame({"food": X_te["food_type"], "err": np.abs(fitted[best].predict(X_te) - y_te)})
                .groupby("food")["err"].mean().round(2).to_dict())

    out = {"data_kind": args.data_kind, "n_rows": len(df), "n_train": len(X_tr), "n_test": len(X_te),
           "target_mean_days": float(y.mean()), "target_std_days": float(y.std()),
           "target_median_days": float(y.median()), "share_already_spoiled": float((y == 0).mean()),
           "best_model": best, "models": results, "permutation_importance_MAE": importance,
           "best_model_MAE_by_food": per_food}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"Best: {best}. Saved {args.out} and {args.model_out}")

    make_figures(results, fitted[best], best, X_te, y_te, importance, Path(args.fig_dir), args.data_kind)


def make_figures(results, best_model, best_name, X_te, y_te, importance, fig_dir: Path, kind: str):
    import matplotlib.pyplot as plt

    plot_style.apply()
    fig_dir.mkdir(parents=True, exist_ok=True)
    tag = "" if kind == "real" else " (simulated data)"

    # 1) model comparison - MAE and RMSE side by side, one axis (same unit: days)
    names = [n for n in results if "baseline" not in n]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    x = np.arange(len(names)); w = 0.36
    for i, m in enumerate(["MAE", "RMSE"]):
        vals = [results[n][m] for n in names]
        bars = ax.bar(x + (i - 0.5) * w, vals, w - 0.03, color=plot_style.SERIES[i], label=m)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, [n.replace(" ", "\n") for n in names])
    ax.set_ylabel("Error (days)"); ax.set_title(f"Shelf-life error on test set{tag}")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2); ax.grid(axis="x", visible=False)
    fig.savefig(fig_dir / "reg_model_comparison.png"); plt.close(fig)

    # 2) predicted vs actual for the best model
    p = best_model.predict(X_te)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    ax.scatter(y_te, p, s=8, alpha=0.45, color=plot_style.SERIES[0], edgecolors="none")
    lim = [0, max(y_te.max(), p.max()) * 1.03]
    ax.plot(lim, lim, color=plot_style.TEXT_2, lw=1, ls="--", label="perfect prediction")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Actual remaining shelf life (days)"); ax.set_ylabel("Predicted (days)")
    ax.set_title(f"{best_name}: predicted vs actual{tag}"); ax.legend(loc="upper left")
    fig.savefig(fig_dir / "reg_pred_vs_actual.png"); plt.close(fig)

    # 3) permutation feature importance
    feats = list(importance)[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.barh(feats, [importance[f] for f in feats], color=plot_style.SERIES[0], height=0.6)
    ax.set_xlabel("Increase in MAE when shuffled (days)")
    ax.set_title(f"Feature importance ({best_name})"); ax.grid(axis="y", visible=False)
    fig.savefig(fig_dir / "reg_feature_importance.png"); plt.close(fig)


if __name__ == "__main__":
    main()

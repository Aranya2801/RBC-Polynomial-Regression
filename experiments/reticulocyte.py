"""Study 2: predicting reticulocyte % from a CBC panel.

    python -m experiments.reticulocyte            # full run (~2 min)
    python -m experiments.reticulocyte --quick    # fewer CV repeats, for CI

Protocol
  * 20% of rows are locked away as a test set and only touched once, at the end.
  * Models are compared on the other 80% with 5-fold CV repeated 5 times.
    Hyper-parameters (ridge alpha) are tuned *inside* each training fold by
    RidgeCV, so the outer CV numbers are not optimistically biased.
  * Pairwise differences use the Nadeau-Bengio corrected t-test.
  * The CV winner is refit on the 80% and scored on the test set, with
    bootstrap CIs and split-conformal 90% prediction intervals.
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold, learning_curve, train_test_split
from statsmodels.stats.diagnostic import het_breuschpagan

from rbcpoly import plots
from rbcpoly.data import RETIC_FLOOR, ROOT, cbc_xy, load_cbc
from rbcpoly.models import age_poly_ridge, full_poly_ridge, reticulocyte_models
from rbcpoly.stats import bootstrap_ci, conformal_quantile, corrected_ttest

SEED = 7
RES = ROOT / "results"


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def cv_scores(models, X, y, cv):
    rows = []
    for name, model in models.items():
        for fold, (tr, va) in enumerate(cv.split(X)):
            m = clone(model).fit(X.iloc[tr], y[tr])
            p = m.predict(X.iloc[va])
            rows.append({"model": name, "fold": fold, "rmse": rmse(y[va], p),
                         "mae": mean_absolute_error(y[va], p), "r2": r2_score(y[va], p)})
        print(f"  {name:<24s} done")
    return pd.DataFrame(rows)


def degree_sweep(X, y, cv):
    """Train vs CV R^2 as the polynomial degree grows (full expansion and age-only)."""
    rows = []
    for kind, builder, degrees in [("full", lambda d: full_poly_ridge(d), [1, 2, 3, 4]),
                                   ("age", lambda d: age_poly_ridge(d, X.columns), range(1, 7))]:
        for d in degrees:
            tr_r2, va_r2 = [], []
            for tr, va in cv.split(X):
                m = builder(d).fit(X.iloc[tr], y[tr])
                tr_r2.append(r2_score(y[tr], m.predict(X.iloc[tr])))
                va_r2.append(r2_score(y[va], m.predict(X.iloc[va])))
            n_feat = builder(d).fit(X.iloc[:50], y[:50])[:-1].transform(X.iloc[:1]).shape[1]
            rows.append({"expansion": kind, "degree": d, "n_features": n_feat,
                         "train_r2": np.mean(tr_r2), "cv_r2": np.mean(va_r2),
                         "cv_r2_sd": np.std(va_r2)})
    return pd.DataFrame(rows)


def main(quick=False):
    df = load_cbc()
    X, y = cbc_xy(df)
    X_dev, X_test, y_dev, y_test, age_dev, age_test = train_test_split(
        X, y, df.Age.to_numpy(), test_size=0.2, random_state=SEED)
    n_rep = 2 if quick else 5
    cv = RepeatedKFold(n_splits=5, n_repeats=n_rep, random_state=SEED)
    models = reticulocyte_models(list(X.columns), floor=RETIC_FLOOR)

    print("cross-validating ...")
    scores = cv_scores(models, X_dev, y_dev, cv)
    summary = scores.groupby("model", sort=False).agg(
        rmse=("rmse", "mean"), rmse_sd=("rmse", "std"), mae=("mae", "mean"),
        r2=("r2", "mean"), r2_sd=("r2", "std"))

    # corrected t-tests on RMSE vs OLS and vs the CV winner
    n_val = len(y_dev) // 5
    n_tr = len(y_dev) - n_val
    best_name = summary.rmse.idxmin()
    piv = scores.pivot(index="fold", columns="model", values="rmse")
    for ref, col in [("Linear (OLS)", "p_vs_ols"), (best_name, "p_vs_best")]:
        summary[col] = [np.nan if m == ref else
                        corrected_ttest(piv[m] - piv[ref], n_tr, n_val)[1] for m in summary.index]
    summary.round(4).to_csv(RES / "reticulocyte_cv.csv")
    print(summary.round(4).to_string())

    print("degree sweep ...")
    sweep = degree_sweep(X_dev, y_dev, RepeatedKFold(n_splits=5, n_repeats=1, random_state=SEED))
    sweep.round(4).to_csv(RES / "reticulocyte_degree_sweep.csv", index=False)

    # ---- final evaluation on the untouched test set
    final = clone(models[best_name]).fit(X_dev, y_dev)
    p_test = final.predict(X_test)
    ols = clone(models["Linear (OLS)"]).fit(X_dev, y_dev)
    p_ols = ols.predict(X_test)
    test = {"model": best_name, "n_test": len(y_test)}
    for nm, pred in [("final", p_test), ("ols", p_ols)]:
        test[nm] = {
            "rmse": rmse(y_test, pred), "rmse_ci": bootstrap_ci(y_test, pred, rmse),
            "mae": float(mean_absolute_error(y_test, pred)),
            "r2": float(r2_score(y_test, pred)), "r2_ci": bootstrap_ci(y_test, pred, r2_score),
        }
    above = y_test > RETIC_FLOOR + 1e-9
    test["final"]["r2_uncensored_only"] = float(r2_score(y_test[above], p_test[above]))
    test["ols"]["r2_uncensored_only"] = float(r2_score(y_test[above], p_ols[above]))
    test["ols"]["pct_predictions_below_floor"] = float((p_ols < RETIC_FLOOR).mean() * 100)
    test["final"]["pct_predictions_below_floor"] = float((p_test < RETIC_FLOOR).mean() * 100)

    # split conformal: carve a calibration set out of the dev data
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_dev, y_dev, test_size=0.25,
                                                  random_state=SEED)
    cm = clone(models[best_name]).fit(X_fit, y_fit)
    q = conformal_quantile(y_cal - cm.predict(X_cal), alpha=0.1)
    pc = cm.predict(X_test)
    lo, hi = np.maximum(pc - q, RETIC_FLOOR), pc + q   # can't go below the floor anyway
    covered = (y_test >= lo) & (y_test <= hi)
    bands = pd.cut(age_test, [0, 20, 40, 60, 100], right=False)
    cov_by_age = pd.Series(covered).groupby(bands, observed=True).agg(["mean", "size"])
    test["conformal_90"] = {
        "radius": q, "coverage": float(covered.mean()),
        "mean_width": float((hi - lo).mean()),
        "coverage_by_age": {str(k): {"coverage": round(float(v["mean"]), 3), "n": int(v["size"])}
                            for k, v in cov_by_age.iterrows()},
    }

    # residual diagnostics
    resid = y_test - p_test
    exog = np.c_[np.ones(len(p_test)), p_test]
    bp = het_breuschpagan(resid, exog)
    test["diagnostics"] = {
        "breusch_pagan_p": float(bp[1]),
        "shapiro_p": float(stats.shapiro(resid).pvalue),
        "resid_skew": float(stats.skew(resid)),
    }

    # permutation importance on the test set (R^2 drop)
    pi = permutation_importance(final, X_test, y_test, scoring="r2", n_repeats=30,
                                random_state=SEED)
    imp = pd.DataFrame({"feature": X.columns, "mean": pi.importances_mean,
                        "sd": pi.importances_std}).sort_values("mean", ascending=False)
    imp.round(5).to_csv(RES / "reticulocyte_importance.csv", index=False)

    if hasattr(final[-1], "coef_") and hasattr(final[-1], "sigma_"):
        test["tobit_params"] = {"sigma": final[-1].sigma_,
                                "coef_std_units": dict(zip(X.columns,
                                                           np.round(final[-1].coef_, 4)))}

    with open(RES / "reticulocyte_test.json", "w") as f:
        json.dump(test, f, indent=2, default=float)
    print(json.dumps(test, indent=2, default=float))

    # ---- figures
    plots.setup()
    order = summary.sort_values("rmse", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ypos = np.arange(len(order))
    for i, (name, row) in enumerate(order.iterrows()):
        col = plots.C[0] if name == best_name else plots.GREY
        vals = scores.loc[scores.model == name, "r2"]
        ax.scatter(vals, np.full(len(vals), i), s=10, color=col, alpha=0.35, linewidths=0)
        ax.errorbar(row.r2, i, xerr=row.r2_sd, fmt="o", color=col, ms=7, capsize=0, lw=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels(order.index)
    ax.set_xlabel(f"R² on held-out folds (5-fold × {n_rep} repeats)")
    ax.set_title("Model comparison (mean ± sd, dots = individual folds)")
    ax.set_xlim(left=max(-0.05, order.r2.min() - 0.1))
    ax.grid(axis="y", visible=False)
    plots.save(fig, "retic_model_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, kind, title in [(axes[0], "full", "All features expanded (with interactions)"),
                            (axes[1], "age", "Polynomial in age only, rest linear")]:
        s = sweep[sweep.expansion == kind]
        ax.plot(s.degree, s.train_r2, marker="o", color=plots.C[1], label="train")
        ax.plot(s.degree, s.cv_r2, marker="o", color=plots.C[0], label="cross-validated")
        for _, r in s.iterrows():
            ax.annotate(f"{int(r.n_features)}", (r.degree, r.train_r2), textcoords="offset points",
                        xytext=(0, 6), ha="center", fontsize=8, color=plots.INK2)
        ax.set_title(title)
        ax.set_xlabel("degree  (labels = number of features)")
        ax.set_xticks(list(s.degree))
    axes[0].set_ylabel("R²")
    axes[0].legend(fontsize=9)
    plots.save(fig, "retic_degree_sweep.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    ax = axes[0]
    ax.scatter(p_test, y_test, s=9, alpha=0.5, color=plots.C[0], linewidths=0)
    lim = [min(p_test.min(), y_test.min()), max(p_test.max(), y_test.max())]
    ax.plot(lim, lim, color=plots.GREY, ls="--", lw=1)
    ax.set_xlabel("predicted retic %")
    ax.set_ylabel("observed retic %")
    ax.set_title("Test set: observed vs predicted")
    ax = axes[1]
    ax.scatter(p_test, resid, s=9, alpha=0.5, color=plots.C[0], linewidths=0)
    ax.axhline(0, color=plots.GREY, lw=1)
    ax.set_xlabel("predicted retic %")
    ax.set_ylabel("residual")
    ax.set_title("Residuals vs fitted")
    ax = axes[2]
    (osm, osr), (slope, icpt, _) = stats.probplot(resid)
    ax.scatter(osm, osr, s=9, alpha=0.5, color=plots.C[0], linewidths=0)
    ax.plot(osm, slope * np.asarray(osm) + icpt, color=plots.GREY, lw=1, ls="--")
    ax.set_xlabel("theoretical quantile")
    ax.set_ylabel("residual quantile")
    ax.set_title("Normal Q-Q")
    plots.save(fig, "retic_residuals.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    top = imp.head(8).iloc[::-1]
    ax.barh(top.feature, top["mean"], xerr=top["sd"], color=plots.C[0], height=0.6,
            error_kw={"ecolor": plots.INK2, "lw": 1})
    ax.set_xlabel("drop in test R² when the feature is shuffled")
    ax.set_title("Permutation importance (top 8)")
    ax.grid(axis="y", visible=False)
    plots.save(fig, "retic_importance.png")

    # the floor: what OLS vs Tobit do with older patients
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.scatter(age_test, y_test, s=9, color=plots.GREY, alpha=0.5, linewidths=0, label="observed")
    ax.scatter(age_test, p_ols, s=9, color=plots.C[1], alpha=0.6, linewidths=0, label="OLS")
    ax.scatter(age_test, p_test, s=9, color=plots.C[0], alpha=0.6, linewidths=0,
               label=best_name)
    ax.axhline(RETIC_FLOOR, color=plots.INK2, lw=1, ls=":")
    ax.text(age_test.min(), RETIC_FLOOR - 0.08, "floor = 0.5%", ha="left", fontsize=8,
            color=plots.INK2)
    ax.set_xlabel("age (years)")
    ax.set_ylabel("reticulocyte %")
    ax.set_title("Test-set predictions against age")
    ax.legend(fontsize=9, markerscale=2)
    plots.save(fig, "retic_floor_effect.png")

    sizes, tr_sc, va_sc = learning_curve(clone(models[best_name]), X_dev, y_dev,
                                         train_sizes=np.linspace(0.1, 1.0, 8), cv=5,
                                         scoring="r2", shuffle=True, random_state=SEED)
    _, tr2, va2 = learning_curve(full_poly_ridge(3), X_dev, y_dev,
                                 train_sizes=np.linspace(0.1, 1.0, 8), cv=5, scoring="r2",
                                 shuffle=True, random_state=SEED)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for tr_, va_, col, lab in [(tr_sc, va_sc, plots.C[0], best_name),
                               (tr2, va2, plots.C[1], "Full poly d=3 + ridge")]:
        ax.plot(sizes, tr_.mean(1), color=col, ls="--", lw=1.4)
        ax.plot(sizes, va_.mean(1), color=col, marker="o", label=f"{lab} (solid = CV, dashed = train)")
    ax.set_xlabel("training rows")
    ax.set_ylabel("R²")
    ax.set_title("Learning curves")
    ax.legend(fontsize=9)
    plots.save(fig, "retic_learning_curve.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 CV repeats instead of 5")
    main(**vars(ap.parse_args()))

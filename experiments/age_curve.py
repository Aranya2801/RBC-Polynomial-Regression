"""Study 1: choosing a polynomial degree for the 26-point Age -> RBC curve.

    python -m experiments.age_curve

This is the dataset the project originally started with (the old .xlsx).
With n = 26 the question "which degree?" is genuinely hard, and different
criteria disagree - that disagreement is the interesting part.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import LinearRegression

from rbcpoly import plots
from rbcpoly.data import ROOT, load_age_curve
from rbcpoly.models import poly_1d
from rbcpoly.stats import gaussian_ic

DEGREES = range(1, 11)
N_BOOT = 500
SEED = 2801


def loo_errors(x, y, degree):
    """Exact leave-one-out residuals for OLS without refitting: e_i / (1 - h_ii).

    Same numbers as cross_val_predict(..., cv=LeaveOneOut()) (checked in the
    tests) but ~100x faster, which matters for the bootstrap below.
    """
    z = (x[:, 0] - x[:, 0].mean()) / x[:, 0].std()
    A = np.vander(z, degree + 1)
    Q, _ = np.linalg.qr(A)
    h = np.sum(Q ** 2, axis=1)
    resid = y - Q @ (Q.T @ y)
    return resid / (1 - h)


def loo_rmse(x, y, degree):
    return float(np.sqrt(np.mean(loo_errors(x, y, degree) ** 2)))


def one_se_degree(tab, x, y):
    """Smallest degree whose LOO MSE is within one standard error of the best."""
    sq = {d: loo_errors(x, y, d) ** 2 for d in tab.degree}
    best = min(sq, key=lambda d: sq[d].mean())
    se = sq[best].std(ddof=1) / np.sqrt(len(y))
    ok = [d for d in sorted(sq) if sq[d].mean() <= sq[best].mean() + se]
    return int(ok[0]), float(se)


def degree_table(x, y):
    n = len(y)
    rows = []
    for d in DEGREES:
        m = poly_1d(d).fit(x, y)
        rss = float(np.sum((m.predict(x) - y) ** 2))
        aic, aicc, bic = gaussian_ic(rss, n, k=d + 2)  # d+1 coefs + sigma
        raw = np.vander(x[:, 0], d + 1)
        scaled = np.vander((x[:, 0] - x.mean()) / x.std(), d + 1)
        rows.append({
            "degree": d,
            "train_rmse": np.sqrt(rss / n),
            "loo_rmse": loo_rmse(x, y, d),
            "adj_r2": 1 - (rss / (n - d - 1)) / np.var(y, ddof=1),
            "aic": aic, "aicc": aicc, "bic": bic,
            "cond_raw": np.linalg.cond(raw),
            "cond_scaled": np.linalg.cond(scaled),
        })
    return pd.DataFrame(rows)


def selection_stability(x, y, rng):
    """How often each criterion picks each degree across bootstrap resamples."""
    picks = {"loo": [], "loo_1se": [], "aicc": [], "bic": []}
    n = len(y)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        # LOO on a bootstrap sample with duplicates leaks; dedupe for the CV part
        xb, yb = x[idx], y[idx]
        u = np.unique(idx)
        xu, yu = x[u], y[u]
        loo, aicc, bic = [], [], []
        for d in DEGREES:
            if d + 2 >= len(u):
                loo.append(np.inf); aicc.append(np.inf); bic.append(np.inf)
                continue
            loo.append(loo_rmse(xu, yu, d))
            rss = np.sum((poly_1d(d).fit(xb, yb).predict(xb) - yb) ** 2)
            _, c, b = gaussian_ic(max(rss, 1e-9), n, d + 2)
            aicc.append(c); bic.append(b)
        picks["loo"].append(int(np.argmin(loo)) + 1)
        t = pd.DataFrame({"degree": [d for d in DEGREES if d + 2 < len(u)]})
        picks["loo_1se"].append(one_se_degree(t, xu, yu)[0])
        picks["aicc"].append(int(np.argmin(aicc)) + 1)
        picks["bic"].append(int(np.argmin(bic)) + 1)
    return {k: np.bincount(v, minlength=11)[1:] / N_BOOT for k, v in picks.items()}


def bootstrap_band(x, y, degree, grid, rng, n_boot=1000):
    n = len(y)
    preds = np.empty((n_boot, len(grid)))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        preds[b] = poly_1d(degree).fit(x[idx], y[idx]).predict(grid)
    return np.quantile(preds, [0.025, 0.975], axis=0)


def main():
    rng = np.random.default_rng(SEED)
    df = load_age_curve()
    x, y = df[["age"]].to_numpy(float), df["rbc_count"].to_numpy(float)

    tab = degree_table(x, y)
    best = {
        "loo": int(tab.loc[tab.loo_rmse.idxmin(), "degree"]),
        "aic": int(tab.loc[tab.aic.idxmin(), "degree"]),
        "aicc": int(tab.loc[tab.aicc.idxmin(), "degree"]),
        "bic": int(tab.loc[tab.bic.idxmin(), "degree"]),
        "adj_r2": int(tab.loc[tab.adj_r2.idxmax(), "degree"]),
    }

    best["loo_1se"], loo_se = one_se_degree(tab, x, y)

    # a natural cubic spline as a non-polynomial reference
    spline_rmse = {}
    for k in [4, 5, 6]:
        sp = make_pipeline(StandardScaler(), SplineTransformer(n_knots=k, degree=3,
                                                               extrapolation="linear"),
                           LinearRegression())
        pred = cross_val_predict(sp, x, y, cv=LeaveOneOut())
        spline_rmse[k] = float(np.sqrt(np.mean((pred - y) ** 2)))

    stab = selection_stability(x, y, rng)

    # Argmin-LOO (and the 1-SE rule) land on d=8 for the full sample, but its
    # neighbours d=7 and d=9 are much worse and d=8 is picked in <10% of
    # bootstrap resamples. I report d=8 but use the bootstrap mode of the LOO
    # choice ("stability selection") as the working model.
    chosen = int(np.argmax(stab["loo"])) + 1
    best["bootstrap_mode_loo"] = chosen
    grid = np.linspace(x.min(), x.max(), 300)[:, None]
    band = bootstrap_band(x, y, chosen, grid, rng)

    # what does each model say outside the data? (age 100)
    extrap = {int(d): float(poly_1d(d).fit(x, y).predict([[100.0]])[0]) for d in [2, 3, 4, 8, 10]}

    res = {
        "n": len(y),
        "best_degree_by": best,
        "chosen_degree": chosen,
        "loo_mse_se_at_best": loo_se,
        "spline_loo_rmse": spline_rmse,
        "selection_frequency": {k: {int(d): round(float(v[d - 1]), 3) for d in DEGREES}
                                for k, v in stab.items()},
        "prediction_at_age_100": extrap,
    }
    tab.round(4).to_csv(ROOT / "results" / "age_curve_degrees.csv", index=False)
    with open(ROOT / "results" / "age_curve.json", "w") as f:
        json.dump(res, f, indent=2)

    # ---- figures
    plots.setup()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.fill_between(grid[:, 0], band[0], band[1], color=plots.C[0], alpha=0.15, lw=0,
                    label=f"95% bootstrap band (d={chosen})")
    for d, col, ls in [(2, plots.GREY, ":"), (chosen, plots.C[0], "-"), (8, plots.C[1], "--"),
                       (10, plots.C[7], "-")]:
        m = poly_1d(d).fit(x, y)
        lw = 2.4 if d == chosen else 1.4
        ax.plot(grid, m.predict(grid), color=col, ls=ls, lw=lw, label=f"degree {d}")
    ax.scatter(x, y, color=plots.INK, s=22, zorder=5, label="observed")
    ax.set_xlabel("age (years)")
    ax.set_ylabel("RBC count (dataset units)")
    ax.set_title("Polynomial fits to the age curve")
    ax.legend(loc="upper right", fontsize=9)
    plots.save(fig, "age_fits.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.plot(tab.degree, tab.train_rmse, marker="o", color=plots.C[1], label="training RMSE")
    ax.plot(tab.degree, tab.loo_rmse, marker="o", color=plots.C[0], label="leave-one-out RMSE")
    ax.set_yscale("log")
    ax.set_xlabel("degree")
    ax.set_ylabel("RMSE (log scale)")
    ax.set_title("Training error keeps falling, LOO error does not")
    ax.set_xticks(list(DEGREES))
    ax.legend(fontsize=9)
    ax = axes[1]
    for crit, col in [("aicc", plots.C[2]), ("bic", plots.C[6]), ("aic", plots.C[3])]:
        ax.plot(tab.degree, tab[crit] - tab[crit].min(), marker="o", color=col,
                label={"aicc": "AICc"}.get(crit, crit.upper()))
    ax.set_xlabel("degree")
    ax.set_ylabel("criterion minus its minimum")
    ax.set_title("Information criteria")
    ax.set_xticks(list(DEGREES))
    ax.legend(fontsize=9)
    plots.save(fig, "age_degree_selection.png")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    dd = np.array(list(DEGREES))
    w = 0.2
    for i, (k, col, lab) in enumerate([("loo", plots.C[0], "LOO-CV (argmin)"),
                                       ("loo_1se", plots.C[1], "LOO-CV (1-SE rule)"),
                                       ("aicc", plots.C[2], "AICc"), ("bic", plots.C[6], "BIC")]):
        ax.bar(dd + (i - 1.5) * w, stab[k] * 100, width=w - 0.03, color=col, label=lab)
    ax.set_xticks(dd)
    ax.set_xlabel("selected degree")
    ax.set_ylabel(f"% of {N_BOOT} bootstrap resamples")
    ax.set_title("How stable is the degree choice?")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=9)
    plots.save(fig, "age_selection_stability.png")

    print(tab.round(2).to_string(index=False))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

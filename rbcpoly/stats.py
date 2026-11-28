"""Stats bits that aren't in sklearn."""
import numpy as np
from scipy import stats


def gaussian_ic(rss, n, k):
    """AIC, AICc and BIC for a Gaussian model with k params (incl. sigma)."""
    ll_term = n * np.log(rss / n)
    aic = ll_term + 2 * k
    aicc = aic + (2 * k * (k + 1)) / (n - k - 1) if n - k - 1 > 0 else np.inf
    bic = ll_term + np.log(n) * k
    return aic, aicc, bic


def corrected_ttest(diffs, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test.

    `diffs` are per-fold score differences from repeated k-fold CV. The plain
    paired t-test is badly anti-conservative here because the training sets
    overlap; the correction inflates the variance by (1/J + n_test/n_train).
    Returns (t, two-sided p).
    """
    diffs = np.asarray(diffs, dtype=float)
    J = len(diffs)
    var = diffs.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = diffs.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(t), float(p)


def bootstrap_ci(y_true, y_pred, metric, n_boot=1000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = metric(y_true[idx], y_pred[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def conformal_quantile(cal_residuals, alpha=0.1):
    """Split-conformal radius: the ceil((n+1)(1-alpha))/n empirical quantile of |r|."""
    r = np.abs(np.asarray(cal_residuals))
    n = len(r)
    q = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(r, q, method="higher"))

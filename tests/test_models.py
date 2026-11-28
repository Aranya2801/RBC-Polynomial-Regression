import numpy as np
import pytest
from scipy import optimize
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.utils.estimator_checks import check_estimator

from experiments.age_curve import loo_errors
from rbcpoly.models import TobitRegressor, age_poly_ridge, full_poly_ridge, poly_1d


def _censored_data(n=3000, seed=0, floor=0.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    beta = np.array([1.0, -0.5, 0.0])
    y_star = 0.3 + X @ beta + rng.normal(scale=0.7, size=n)
    return X, np.maximum(y_star, floor), beta


def test_tobit_recovers_true_coefficients():
    X, y, beta = _censored_data()
    assert (y == 0).mean() > 0.3          # make sure censoring is actually heavy
    m = TobitRegressor(left=0.0, alpha=0.0).fit(X, y)
    assert m.converged_
    np.testing.assert_allclose(m.coef_, beta, atol=0.06)
    assert abs(m.intercept_ - 0.3) < 0.06
    assert abs(m.sigma_ - 0.7) < 0.05


def test_ols_is_biased_on_censored_data():
    # sanity check of the motivation: OLS shrinks slopes towards zero
    X, y, beta = _censored_data()
    A = np.c_[np.ones(len(X)), X]
    ols = np.linalg.lstsq(A, y, rcond=None)[0][1:]
    assert abs(ols[0]) < abs(beta[0]) - 0.15


def test_tobit_gradient_matches_numeric():
    X, y, _ = _censored_data(n=200, seed=3)
    m = TobitRegressor(left=0.0, alpha=0.1)
    cens = y <= 0
    theta = np.r_[0.1, 0.5, -0.2, 0.05, np.log(0.8)]
    err = optimize.check_grad(lambda t: m._nll(t, X, y, cens)[0],
                              lambda t: m._nll(t, X, y, cens)[1], theta)
    assert err < 1e-4


def test_tobit_predictions_never_below_floor():
    X, y, _ = _censored_data(floor=0.5)
    m = TobitRegressor(left=0.5).fit(X, y)
    assert m.predict(X).min() >= 0.5
    # latent predictions can (and should) go below it
    assert m.predict_latent(X).min() < 0.5


def test_tobit_without_censoring_matches_ols():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 2))
    y = 5 + X @ [2.0, -1.0] + rng.normal(scale=0.3, size=500)
    m = TobitRegressor(left=-100.0, alpha=0.0).fit(X, y)
    ols = np.linalg.lstsq(np.c_[np.ones(500), X], y, rcond=None)[0]
    np.testing.assert_allclose(np.r_[m.intercept_, m.coef_], ols, atol=1e-4)


@pytest.mark.filterwarnings("ignore")
def test_tobit_passes_sklearn_estimator_checks():
    # sklearn's generic checks use targets that go well below zero, so put the
    # floor out of the way - this is about API compliance, not censoring.
    check_estimator(TobitRegressor(left=-1e6))


def test_fast_loo_matches_sklearn():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(1, 95, 26))[:, None]
    y = np.sin(x[:, 0] / 20) * 1000 + rng.normal(scale=50, size=26)
    for d in [1, 3, 6]:
        slow = y - cross_val_predict(poly_1d(d), x, y, cv=LeaveOneOut())
        np.testing.assert_allclose(loo_errors(x, y, d), slow, rtol=1e-6, atol=1e-6)


def test_poly_feature_counts():
    import pandas as pd
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(40, 15)),
                     columns=["Age"] + [f"f{i}" for i in range(14)])
    y = np.zeros(40)
    # C(15 + d, d) - 1 terms for a full expansion without bias
    assert full_poly_ridge(2).fit(X, y)[:-1].transform(X).shape[1] == 135
    assert age_poly_ridge(3, X.columns).fit(X, y)[:-1].transform(X).shape[1] == 17

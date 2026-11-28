import numpy as np
from scipy import optimize, stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

ALPHAS = np.logspace(-3, 4, 29)


def poly_1d(degree):
    """Plain polynomial in one variable.

    Scaling x first matters a lot: with raw ages (1..95) the degree-10
    Vandermonde matrix has a condition number around 1e20 and lstsq starts
    returning garbage. See experiments/age_curve.py.
    """
    return make_pipeline(StandardScaler(), PolynomialFeatures(degree), LinearRegression())


def full_poly_ridge(degree):
    """All features expanded to `degree` incl. interactions, ridge with CV'd alpha."""
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree, include_bias=False),
        StandardScaler(),
        RidgeCV(alphas=ALPHAS),
    )


def age_poly_ridge(degree, columns, age_col="Age"):
    """Polynomial in age only, everything else enters linearly."""
    rest = [c for c in columns if c != age_col]
    ct = ColumnTransformer([
        ("age", make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False),
                              StandardScaler()), [age_col]),
        ("rest", StandardScaler(), rest),
    ])
    return make_pipeline(ct, RidgeCV(alphas=ALPHAS))


def additive_spline(n_knots=6):
    return make_pipeline(StandardScaler(), SplineTransformer(n_knots=n_knots, degree=3),
                         RidgeCV(alphas=ALPHAS))


class TobitRegressor(RegressorMixin, BaseEstimator):
    """Linear regression with a left-censored Gaussian likelihood (Tobit type I).

    y* = X b + e,  e ~ N(0, s^2),  observed y = max(y*, left)

    `predict` returns E[y | x] on the *observed* (clipped) scale so it can be
    scored against the data like any other regressor. `predict_latent` gives X b.
    A small L2 penalty keeps things stable when features are collinear (Hb and
    Hct are ~perfectly correlated in this dataset).
    """

    def __init__(self, left=0.5, alpha=1e-3, tol=1e-9):
        self.left = left
        self.alpha = alpha
        self.tol = tol

    def _nll(self, theta, X, y, cens):
        b, log_s = theta[:-1], theta[-1]
        s = np.exp(log_s)
        mu = b[0] + X @ b[1:]
        z = (y - mu) / s
        ll = np.where(cens, stats.norm.logcdf((self.left - mu) / s),
                      stats.norm.logpdf(z) - log_s)
        nll = -ll.sum() + self.alpha * np.sum(b[1:] ** 2)

        # analytic gradient, numeric one was ~20x slower
        g_mu = np.where(cens,
                        -np.exp(stats.norm.logpdf((self.left - mu) / s)
                                - stats.norm.logcdf((self.left - mu) / s)) / s,
                        z / s)
        g_logs = np.where(cens,
                          -np.exp(stats.norm.logpdf((self.left - mu) / s)
                                  - stats.norm.logcdf((self.left - mu) / s)) * (self.left - mu) / s,
                          z ** 2 - 1)
        grad_b = np.r_[-g_mu.sum(), -(X.T @ g_mu) + 2 * self.alpha * b[1:]]
        return nll, np.r_[grad_b, -g_logs.sum()]

    def fit(self, X, y):
        X, y = validate_data(self, X, y, y_numeric=True)
        cens = y <= self.left + self.tol
        A = np.c_[np.ones(len(X)), X]
        b0, *_ = np.linalg.lstsq(A, y, rcond=None)
        theta0 = np.r_[b0, np.log(y.std() + 1e-6)]
        res = optimize.minimize(self._nll, theta0, args=(X, y, cens), jac=True,
                                method="L-BFGS-B")
        self.intercept_ = res.x[0]
        self.coef_ = res.x[1:-1]
        self.sigma_ = float(np.exp(res.x[-1]))
        self.converged_ = bool(res.success)
        self.n_censored_ = int(cens.sum())
        return self

    def predict_latent(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        return self.intercept_ + X @ self.coef_

    def predict(self, X):
        mu = self.predict_latent(X)
        a = (self.left - mu) / self.sigma_
        Phi, phi = stats.norm.cdf(a), stats.norm.pdf(a)
        return self.left * Phi + mu * (1 - Phi) + self.sigma_ * phi


def tobit(left=0.5):
    return make_pipeline(StandardScaler(), TobitRegressor(left=left))


def reticulocyte_models(columns, floor=0.5):
    """Model zoo for the reticulocyte study. Order here = order in tables/plots."""
    return {
        "Mean (baseline)": DummyRegressor(),
        "Linear (OLS)": make_pipeline(StandardScaler(), LinearRegression()),
        "Full poly d=2 + ridge": full_poly_ridge(2),
        "Full poly d=3 + ridge": full_poly_ridge(3),
        "Age poly d=2 + linear": age_poly_ridge(2, columns),
        "Additive splines": additive_spline(),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                           random_state=0),
        "Tobit (linear)": tobit(floor),
    }

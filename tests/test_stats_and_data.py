import numpy as np
import pandas as pd

from rbcpoly.data import RETIC_FLOOR, TARGET, cbc_xy, index_consistency, load_age_curve, load_cbc, vif
from rbcpoly.stats import bootstrap_ci, conformal_quantile, corrected_ttest, gaussian_ic


def test_data_files_load():
    df = load_cbc()
    assert len(df) == 2000 and df.isna().sum().sum() == 0
    assert df[TARGET].min() == RETIC_FLOOR
    assert len(load_age_curve()) == 26


def test_feature_matrix_has_no_leakage_columns():
    X, y = cbc_xy()
    assert "Anemia_Type" not in X and "Patient_ID" not in X and TARGET not in X
    assert set(X["Sex"].unique()) <= {0, 1}
    assert len(X) == len(y)


def test_index_check_on_consistent_toy_data():
    df = pd.DataFrame({"RBC_Count": [4.5, 5.0, 3.9], "Hemoglobin": [13.5, 15.0, 10.2],
                       "Hematocrit": [40.5, 44.0, 33.0]})
    df["MCV"] = df.Hematocrit / df.RBC_Count * 10
    df["MCH"] = df.Hemoglobin / df.RBC_Count * 10
    df["MCHC"] = df.Hemoglobin / df.Hematocrit * 100
    out = index_consistency(df)
    assert all(v["mean_abs_diff"] < 1e-9 for v in out.values())


def test_vif_flags_collinear_column():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    X = pd.DataFrame({"a": a, "b": 3 * a + rng.normal(scale=0.01, size=500),
                      "c": rng.normal(size=500)})
    v = vif(X)
    assert v["b"] > 100 and v["c"] < 1.1


def test_information_criteria_ordering():
    aic, aicc, bic = gaussian_ic(rss=10.0, n=26, k=4)
    assert aicc > aic          # small-sample correction is a penalty
    assert bic > aic           # log(26) > 2


def test_corrected_ttest_is_more_conservative():
    rng = np.random.default_rng(0)
    d = rng.normal(0.01, 0.01, size=25)
    _, p_corr = corrected_ttest(d, n_train=1280, n_test=320)
    from scipy import stats
    p_naive = stats.ttest_1samp(d, 0).pvalue
    assert p_corr > p_naive


def test_conformal_coverage_on_simulated_data():
    rng = np.random.default_rng(0)
    covers = []
    for _ in range(200):
        cal = rng.normal(size=200)
        q = conformal_quantile(cal, alpha=0.1)
        covers.append(np.mean(np.abs(rng.normal(size=500)) <= q))
    assert 0.89 <= np.mean(covers) <= 0.93


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    p = y + rng.normal(scale=0.5, size=300)
    lo, hi = bootstrap_ci(y, p, lambda a, b: np.mean(np.abs(a - b)), n_boot=300)
    assert lo < np.mean(np.abs(y - p)) < hi

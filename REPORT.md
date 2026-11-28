# Polynomial regression on red blood cell data: degree selection, overfitting, and a censored target

*Aranya Ghosh*

All numbers below come from `results/`. Rerun with `make all`.

---

## 1. Motivation

Polynomial regression is usually the first non-linear model people try, and the
standard advice ("pick the degree by cross-validation") sounds simple. I wanted to
see how well that advice holds up on two very different problems:

- **Study 1:** a tiny 1-D problem. 26 (age, RBC count) points with an obvious
  rise-and-fall shape.
- **Study 2:** a wider tabular problem. 2,000 patients, 15 CBC features,
  predicting reticulocyte %.

In Study 1 the hard part is choosing the degree from very little data. Study 2
turned out to be about something else. The curvature a polynomial picks up isn't a
real non-linear effect. It comes from how the target was recorded.

## 2. Data

Details are in [`data/README.md`](data/README.md). In short:

- **Age curve.** These are the 26 points from the original spreadsheet. The units
  are unclear, so I treat them as arbitrary.
- **CBC panel.** This one is synthetic. Before modelling I ran a few consistency
  checks (`experiments/audit_data.py`), and they found:
  - **The red-cell indices are inconsistent.** MCV, MCH and MCHC are by definition
    computed from RBC, Hb and Hct, but here the recorded and computed values are
    uncorrelated (r = −0.005, 0.002, −0.005). In practice they're just noise columns.
    Dropping them changes CV R² by −0.0005.
  - **Hct ≈ 3 × Hb.** The ratio is 3.00 ± 0.04 and both have a VIF of about 90. I
    use L2 penalties throughout and don't interpret the Hb/Hct coefficients one at
    a time.
  - **The target has a floor.** 410 of 2,000 reticulocyte values (20.5%) are exactly
    0.5. The share at the floor rises steeply with age: 0% under 10, 13% at 30–39,
    50% at 50–59 and 83% at 60+.
  - **`Anemia_Type` is derived from the other columns,** so I exclude it as a feature.

![](figures/audit_indices.png)
![](figures/audit_floor_by_age.png)

## 3. Study 1: choosing the degree for the age curve

### Setup
I fit degrees 1–10, standardising age before the expansion. This matters: with
raw ages the degree-10 design matrix has a condition number of 1.6 × 10²⁰, while
standardised it's 1.3 × 10⁴. I compared four criteria:

- leave-one-out RMSE (computed exactly with the hat matrix, *e<sub>i</sub>/(1−h<sub>ii</sub>)*)
- AIC
- AICc, the small-sample version, which matters at n = 26
- BIC

To see how stable each choice is, I repeated the whole selection on 500
bootstrap resamples.

### Results

| degree | train RMSE | LOO RMSE | AICc | BIC |
|---:|---:|---:|---:|---:|
| 1 | 840 | 924 | 357.2 | 359.9 |
| 2 | 543 | 661 | 337.3 | 340.4 |
| 3 | 191 | 281 | 286.2 | 289.5 |
| **4** | 139 | **199** | 273.0 | 276.1 |
| 5 | 136 | 318 | 275.8 | 278.4 |
| 6 | 107 | 554 | 267.4 | 269.0 |
| 7 | 73 | 472 | **252.2** | 252.2 |
| **8** | 67 | **116** | 253.0 | **250.9** |
| 9 | 66 | 1272 | 258.4 | 253.4 |
| 10 | 63 | 1220 | 263.8 | 254.9 |

![](figures/age_degree_selection.png)

On the full sample, every criterion lands on degree 7 or 8. LOO's choice of 8 is
technically right (its LOO RMSE is the lowest), but look at its neighbours: degree
7 is four times worse and degree 9 is ten times worse. A minimum surrounded by much
worse values like that is fragile. Most of degree 8's advantage comes from one
point, the age-1 observation, which it fits far better than degree 4 (LOO error
−326 vs 703).

The bootstrap confirms this:

| criterion | most-picked degree | how often degree 8 is picked |
|---|---|---|
| LOO-CV (argmin) | **4** (50%) | 12% |
| LOO-CV (1-SE rule) | **4** (50%) | 7% |
| AICc | 7 (48%) | 27% |
| BIC | 7 (30%) | 29% |

![](figures/age_selection_stability.png)

So I use **degree 4** as the working model ("stability selection"), with degree 8
as a close alternative. The information criteria push systematically towards
higher degrees. With n = 26 and up to 12 parameters, their asymptotic assumptions
don't really hold, and even AICc's correction isn't enough to fix that.

![](figures/age_fits.png)

Two caveats:

- **Degree 4 predicts a negative count near age 1.** The bootstrap band includes
  values down to about −850 there. That's a limitation of a global polynomial, not
  something to report as a finding.
- **Extrapolation is meaningless.** At age 100 the predictions are −1615 (d=2),
  705 (d=3), −66 (d=4), 335 (d=8) and −2175 (d=10).

A cubic regression spline with 6 knots reaches a LOO RMSE of 142 without any of the
high-degree oscillation. For this kind of curve it's probably the better tool.

## 4. Study 2: predicting reticulocyte %

### Protocol
- **Test set.** 20% of rows (n = 400) are held out and only scored once, at the very end.
- **Model comparison.** Done on the other 80% with 5-fold CV repeated 5 times (25 folds).
  Ridge penalties are chosen *inside* each training fold (`RidgeCV`), so there's no
  tuning leakage.
- **Significance.** Pairwise comparisons use the Nadeau–Bengio corrected resampled
  t-test. A naive paired t-test over overlapping folds is far too optimistic.
- **Models:**
  - mean baseline
  - OLS
  - full polynomial expansion (degree 2 and 3) + ridge
  - polynomial in age only + linear in the rest
  - additive cubic splines + ridge
  - histogram gradient boosting
  - a **Tobit** model: linear regression with a left-censored Gaussian likelihood at 0.5,
    written from scratch (`rbcpoly/models.py`). Its prediction is E[y | x] on the
    observed scale, so it is scored against the same targets as everything else.

### Cross-validation results

| model | RMSE | MAE | R² (± sd) | p vs OLS | p vs Tobit |
|---|---:|---:|---:|---:|---:|
| Mean baseline | 0.354 | 0.297 | −0.006 ± 0.009 | <0.001 | <0.001 |
| Linear (OLS) | 0.257 | 0.205 | 0.468 ± 0.047 | – | 0.011 |
| Full poly d=2 + ridge | 0.263 | 0.209 | 0.445 ± 0.051 | 0.062 | 0.003 |
| Full poly d=3 + ridge | 0.271 | 0.220 | 0.410 ± 0.039 | <0.001 | <0.001 |
| Age poly d=2 + linear | 0.254 | 0.201 | 0.483 ± 0.051 | 0.014 | 0.78 |
| Additive splines | 0.257 | 0.205 | 0.467 ± 0.054 | 0.95 | <0.001 |
| Gradient boosting | 0.275 | 0.217 | 0.389 ± 0.068 | <0.001 | <0.001 |
| **Tobit (linear)** | **0.253** | **0.199** | **0.483 ± 0.055** | 0.011 | – |

![](figures/retic_model_comparison.png)

### Why the full polynomial expansion fails
With 15 inputs, a degree-d expansion has C(15+d, d) − 1 terms: 135 at d=2, 815 at
d=3 and 3,875 at d=4. Even with ridge tuned in every fold, the CV score falls steadily:

| degree | features | train R² | CV R² |
|---:|---:|---:|---:|
| 1 | 15 | 0.485 | 0.470 |
| 2 | 135 | 0.538 | 0.445 |
| 3 | 815 | 0.587 | 0.411 |
| 4 | 3,875 | 0.684 | 0.367 |

If the polynomial is restricted to age, CV R² rises from 0.470 to 0.485 at degree 2
and then stays flat up to degree 6. So whatever non-linearity there is lives in age,
and one squared term captures it.

![](figures/retic_degree_sweep.png)
![](figures/retic_learning_curve.png)

The learning curves make the same point. The degree-3 expansion still has a big
train/CV gap with 1,280 rows, while the Tobit model has converged by about 600.

### Where the "curvature" comes from
Mean reticulocyte % falls roughly linearly with age until about 50. After that, more
and more values hit the 0.5 floor, so the observed mean flattens. A quadratic in age
bends to follow that flattening. A Tobit model gets the same accuracy with no
quadratic term at all, because it models the clipping directly. Neither model is
significantly better than the other (p = 0.78), but the Tobit explanation is simpler
and makes physical sense. It also never predicts below the floor. On the test set,
OLS predicts below 0.5% for 4.75% of patients and Tobit for 0%.

![](figures/retic_floor_effect.png)

The fitted Tobit coefficients (per standard deviation of each feature) say the same
thing as the permutation importances:

- Age dominates (−0.296).
- Hct (+0.094) and RBC count (+0.057) come next.
- Everything else is below 0.03 in absolute value.

Shuffling age drops test R² by 0.85, and shuffling any feature except Age, Hct and
RBC count drops it by less than 0.01.

![](figures/retic_importance.png)

### Held-out test set (n = 400, used once)

| | Tobit | OLS |
|---|---:|---:|
| RMSE (95% CI) | 0.249 (0.229–0.268) | 0.254 (0.236–0.273) |
| R² (95% CI) | 0.518 (0.451–0.580) | 0.497 (0.435–0.553) |
| R² on uncensored rows only | 0.398 | 0.398 |
| predictions below 0.5% | 0% | 4.75% |

The test confidence intervals overlap, which is expected given the small CV gap.
On rows above the floor, the two models are identical (R² 0.398 for both). Tobit's
whole advantage comes from handling the censored patients correctly.

**Uncertainty.** I built split-conformal 90% prediction intervals by holding out 25%
of the development data as a calibration set. The interval radius is ±0.45 (mean
width 0.77 after truncating at the floor). Coverage on the test set is 93% overall,
broken down by age:

| age | coverage | n |
|---|---:|---:|
| < 20 | 90% | 59 |
| 20–39 | 91% | 197 |
| 40–59 | 97% | 126 |
| 60+ | 100% | 18 |

The intervals are valid but not adaptive. They're needlessly wide for older patients,
whose values are pinned near the floor.

**Residuals.** Breusch–Pagan p = 5 × 10⁻⁵ and Shapiro–Wilk p = 0.003. Both mostly
reflect the floor: residuals of censored rows form the diagonal band visible in the
plot below.

![](figures/retic_residuals.png)

## 5. Takeaways

1. With small n, pick the polynomial degree by resampling, not by a single
   cross-validation or information-criterion run. On 26 points, "the best degree"
   swings between 4 and 8 depending on which points are in the sample.
2. Full polynomial expansions of moderately wide tabular data overfit quickly, even
   with tuned regularisation. Expand only the variables that show curvature.
3. Before calling a relationship non-linear, check how the target was measured. A
   detection floor can produce exactly the bend a polynomial is good at fitting.
4. Audit synthetic data. Basic arithmetic identities caught three columns that were
   pure noise.

## 6. Limitations

- The CBC data is synthetic, and its generator is unknown. The effect sizes (for
  example, age explaining most of the variance) are properties of the generator, not
  of human physiology.
- The age-curve units are unclear, and n = 26 is small.
- The Tobit model assumes Gaussian errors in the latent variable. The Q-Q plot shows
  mild right skew (skewness 0.40).

## References

- Tobin, J. (1958). Estimation of relationships for limited dependent variables. *Econometrica* 26(1).
- Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning* 52.
- Hurvich, C. & Tsai, C.-L. (1989). Regression and time series model selection in small samples. *Biometrika* 76(2).
- Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed., §7.10 (one-standard-error rule).
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. & Wasserman, L. (2018). Distribution-free predictive inference for regression. *JASA* 113.
- Meinshausen, N. & Bühlmann, P. (2010). Stability selection. *JRSS-B* 72(4).
- WHO (2011). Haemoglobin concentrations for the diagnosis of anaemia and assessment of severity.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR* 12.

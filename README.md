# RBC Polynomial Regression

[![tests](https://github.com/Aranya2801/RBC-Polynomial-Regression/actions/workflows/ci.yml/badge.svg)](https://github.com/Aranya2801/RBC-Polynomial-Regression/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

When does polynomial regression actually help on blood-count data, and when is the
"curve" it finds really something else?

This started as a small exercise: fit a polynomial to how RBC count changes with
age. I later extended it to a 2,000-patient (synthetic) CBC panel, predicting
reticulocyte %. Along the way it turned into an investigation of degree selection,
overfitting and a censored target. The full write-up is in **[REPORT.md](REPORT.md)**.

## Main findings

1. **On the 26-point age curve, the degree choice depends on the criterion.**
   AIC, BIC and leave-one-out CV all pick degree 7–8 on the full sample. Across
   500 bootstrap resamples, though, LOO-CV picks degree 4 about half the time and
   degree 8 only ~12% of the time. Every polynomial gives nonsense outside the data
   (degree 2 predicts a *negative* count at age 100).
2. **Expanding all 15 CBC features into a polynomial makes things worse.**
   Cross-validated R² falls from 0.470 (degree 1) to 0.367 (degree 4, 3,875 terms),
   even with tuned ridge penalties.
3. **The only real non-linearity is in age, and it is mostly an artefact of the
   target being clipped at 0.5%.** A plain linear **Tobit** model that knows about
   the floor matches the best polynomial (CV R² 0.483 vs 0.483, corrected p = 0.78).
   It is also the only model that never predicts an impossible value below 0.5%.
   OLS does that for 4.75% of test patients.

| Model (5-fold CV × 5 repeats) | RMSE | R² |
|---|---|---|
| Mean baseline | 0.354 | −0.006 |
| Linear (OLS) | 0.257 | 0.468 |
| Full polynomial, d=2, ridge | 0.263 | 0.445 |
| Full polynomial, d=3, ridge | 0.271 | 0.410 |
| Polynomial in age (d=2) + linear rest | 0.254 | 0.483 |
| Additive cubic splines | 0.257 | 0.467 |
| Gradient boosting | 0.275 | 0.389 |
| **Tobit (linear, censored at 0.5)** | **0.253** | **0.483** |

On the untouched 20% test set the Tobit model gets **R² = 0.518** (95% bootstrap CI
0.451–0.580). Its split-conformal 90% prediction intervals cover **93%** of test
patients.

<p align="center">
  <img src="figures/retic_degree_sweep.png" width="95%"><br>
  <img src="figures/retic_floor_effect.png" width="70%">
</p>

## A note on the data

The CBC dataset is **synthetic**, and it has some problems I only found once I
checked it properly (see [`data/README.md`](data/README.md)):

- The recorded MCV/MCH/MCHC have no relation to the RBC, Hb and Hct values they're
  supposed to be computed from (r ≈ 0.00).
- 20.5% of reticulocyte values are clipped at exactly 0.5%.
- Hct is almost exactly 3 × Hb.

None of the results here say anything about real patients. Treat the project as a
study in methodology.

## Running it

```bash
git clone https://github.com/Aranya2801/RBC-Polynomial-Regression.git
cd RBC-Polynomial-Regression
pip install -r requirements.txt

make all     # or run the three steps below
python -m experiments.audit_data      # data checks            (~5 s)
python -m experiments.age_curve       # study 1: age curve     (~15 s)
python -m experiments.reticulocyte    # study 2: reticulocytes (~2 min)

make test    # pytest
```

Each script writes its figures to `figures/` and its numbers to `results/`.
Everything is seeded, so reruns give the same output.

## Layout

```
data/            the two datasets + a data card
rbcpoly/         small package: models (incl. TobitRegressor), stats helpers, plotting
experiments/     one script per study
results/         json / csv outputs that REPORT.md quotes
figures/         generated plots
tests/           pytest (Tobit recovers known params, gradient check, fast-LOO == sklearn LOO, ...)
REPORT.md        the write-up
```

`rbcpoly.models.TobitRegressor` is a scikit-learn compatible estimator (it passes
`check_estimator`), so you can drop it into a pipeline:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from rbcpoly.models import TobitRegressor

model = make_pipeline(StandardScaler(), TobitRegressor(left=0.5)).fit(X, y)
model.predict(X_new)   # E[y | x] on the observed (clipped) scale
```

## What I'd do next

- Get real CBC + reticulocyte data (e.g. NHANES has reticulocyte counts for some cycles)
  and check whether anything here survives.
- Use conformal intervals that adapt to age. The constant-width ones are right on target
  for under-20s (90%) but too wide for older patients (97% for 40–59, 100% for 60+).
- Try a Tobit model with a spline in age, to see if any curvature remains once the floor is
  handled.

## License

MIT

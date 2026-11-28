"""Sanity-check the 2,000-patient CBC table before modelling anything.

    python -m experiments.audit_data

Writes results/data_audit.json and figures/audit_*.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold, cross_val_score

from rbcpoly import plots
from rbcpoly.data import (RETIC_FLOOR, ROOT, TARGET, cbc_xy, derived_indices, index_consistency,
                          load_cbc, vif, who_anemic)
from rbcpoly.models import tobit

AGE_BANDS = [0, 10, 20, 30, 40, 50, 60, 100]


def main():
    df = load_cbc()
    out = {"n_rows": len(df), "n_missing": int(df.isna().sum().sum())}

    # 1. are the red cell indices consistent with RBC / Hb / Hct?
    out["index_consistency"] = index_consistency(df)
    out["hct_over_hb"] = {
        "mean": float((df.Hematocrit / df.Hemoglobin).mean()),
        "sd": float((df.Hematocrit / df.Hemoglobin).std()),
    }

    # 2. the target floor
    at_floor = np.isclose(df[TARGET], RETIC_FLOOR)
    out["target_floor"] = {"value": RETIC_FLOOR, "n_at_floor": int(at_floor.sum()),
                           "pct_at_floor": float(at_floor.mean() * 100)}
    band = pd.cut(df.Age, AGE_BANDS, right=False)
    by_age = df.assign(at_floor=at_floor, band=band).groupby("band", observed=True).agg(
        n=(TARGET, "size"), mean_retic=(TARGET, "mean"), pct_at_floor=("at_floor", "mean"))
    by_age["pct_at_floor"] *= 100
    out["floor_by_age"] = {str(k): v for k, v in by_age.round(3).to_dict("index").items()}

    # 3. does the Anemia_Type label agree with WHO Hb thresholds / ferritin?
    anemic = who_anemic(df)
    ct = pd.crosstab(df.Anemia_Type, anemic.rename("WHO_anemic"))
    out["anemia_label_vs_who"] = {k: {str(kk): int(vv) for kk, vv in v.items()}
                                  for k, v in ct.to_dict("index").items()}
    out["ferritin_by_label"] = df.groupby("Anemia_Type").Ferritin.median().round(1).to_dict()

    # 4. collinearity
    X, y = cbc_xy(df)
    out["vif"] = {k: round(v, 1) for k, v in sorted(vif(X).items(), key=lambda kv: -kv[1])}

    # 5. do the (inconsistent) recorded indices carry any signal at all?
    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=1)
    full = cross_val_score(tobit(), X, y, cv=cv, scoring="r2")
    no_idx = cross_val_score(tobit(), X.drop(columns=["MCV", "MCH", "MCHC"]), y, cv=cv,
                             scoring="r2")
    out["ablation_drop_indices"] = {"r2_all": float(full.mean()), "r2_without_MCV_MCH_MCHC":
                                    float(no_idx.mean()), "diff": float(full.mean() - no_idx.mean())}

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "data_audit.json", "w") as f:
        json.dump(out, f, indent=2)

    # figures
    plots.setup()
    calc = derived_indices(df)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, col, unit in zip(axes, ["MCV", "MCH", "MCHC"], ["fL", "pg", "g/dL"]):
        ax.scatter(calc[col], df[col], s=6, alpha=0.35, color=plots.C[0], linewidths=0)
        lo, hi = min(calc[col].min(), df[col].min()), max(calc[col].max(), df[col].max())
        ax.plot([lo, hi], [lo, hi], color=plots.GREY, lw=1, ls="--")
        r = out["index_consistency"][col]["corr_recorded_vs_computed"]
        ax.set_title(f"{col}  (r = {r:.2f})")
        ax.set_xlabel(f"computed from RBC/Hb/Hct ({unit})")
        ax.set_ylabel(f"recorded ({unit})")
    plots.save(fig, "audit_indices.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    labels = [str(b).replace(", ", "-").strip("[)") for b in by_age.index]
    ax.bar(labels, by_age.pct_at_floor, color=plots.C[0], width=0.6)
    for i, v in enumerate(by_age.pct_at_floor):
        ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9, color=plots.INK2)
    ax.set_ylabel("% of patients at 0.5% floor")
    ax.set_xlabel("age band (years)")
    ax.set_title("Reticulocyte % is clipped at 0.5, mostly in older patients")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    plots.save(fig, "audit_floor_by_age.png")

    print(json.dumps({k: out[k] for k in ["index_consistency", "target_floor",
                                          "ablation_drop_indices"]}, indent=2))


if __name__ == "__main__":
    main()

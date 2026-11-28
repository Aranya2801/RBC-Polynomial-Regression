from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

TARGET = "Reticulocyte_Pct"
# The target is clipped at this value in the CSV (~20% of rows sit exactly on it)
RETIC_FLOOR = 0.5

# Columns we never feed to a model:
#   Patient_ID  - identifier
#   Anemia_Type - a label derived from the other columns, using it would be leakage
DROP_COLS = ["Patient_ID", "Anemia_Type"]


def load_age_curve():
    """The original 26-point Age vs RBC count table (from the old .xlsx)."""
    return pd.read_csv(DATA_DIR / "age_rbc.csv")


def load_cbc():
    return pd.read_csv(DATA_DIR / "rbc_clinical_dataset.csv")


def cbc_xy(df=None):
    """Feature matrix + target for the reticulocyte task. Sex -> 1 if female."""
    if df is None:
        df = load_cbc()
    X = df.drop(columns=DROP_COLS + [TARGET]).copy()
    X["Sex"] = (X["Sex"] == "Female").astype(int)
    return X, df[TARGET].to_numpy()


# --- consistency checks -------------------------------------------------------
# In a real analyser MCV, MCH and MCHC are *computed* from RBC, Hb and Hct:
#   MCV  (fL)   = Hct(%) / RBC(10^6/uL) * 10
#   MCH  (pg)   = Hb(g/dL) / RBC * 10
#   MCHC (g/dL) = Hb / Hct * 100
# so checking them is a cheap way to see whether a dataset is internally sane.

def derived_indices(df):
    return pd.DataFrame({
        "MCV": df["Hematocrit"] / df["RBC_Count"] * 10,
        "MCH": df["Hemoglobin"] / df["RBC_Count"] * 10,
        "MCHC": df["Hemoglobin"] / df["Hematocrit"] * 100,
    })


def index_consistency(df):
    calc = derived_indices(df)
    out = {}
    for col in calc:
        diff = df[col] - calc[col]
        out[col] = {
            "corr_recorded_vs_computed": float(np.corrcoef(df[col], calc[col])[0, 1]),
            "mean_abs_diff": float(diff.abs().mean()),
            "pct_within_5pct": float((diff.abs() / calc[col] < 0.05).mean() * 100),
        }
    return out


def who_anemic(df):
    """WHO 2011 cut-offs for adults: Hb < 13 g/dL (men), < 12 g/dL (non-pregnant women)."""
    thr = np.where(df["Sex"] == "Female", 12.0, 13.0)
    return df["Hemoglobin"] < thr


def vif(X):
    """Variance inflation factors, computed directly (R^2 of each column on the rest)."""
    Z = (X - X.mean()) / X.std(ddof=0)
    Z = Z.to_numpy(dtype=float)
    out = {}
    for j, col in enumerate(X.columns):
        others = np.delete(Z, j, axis=1)
        A = np.c_[np.ones(len(Z)), others]
        beta, *_ = np.linalg.lstsq(A, Z[:, j], rcond=None)
        resid = Z[:, j] - A @ beta
        r2 = 1 - resid.var() / Z[:, j].var()
        out[col] = float(1 / max(1 - r2, 1e-12))
    return out

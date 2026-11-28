# Data

## `age_rbc.csv` (26 rows)

Age (years) vs. RBC count, exported unchanged from `age_rbc_original.xlsx`,
which is the spreadsheet this project started from. The column header in the
spreadsheet was "RBC's (in billions)". The magnitudes don't match any standard
haematology unit, so I treat the values as arbitrary "dataset units" and only use
this table to study degree selection. Don't read clinical meaning into it.

## `rbc_clinical_dataset.csv` (2,000 rows)

A **synthetic** CBC panel with 17 columns plus a patient ID. The target is
`Reticulocyte_Pct`. No real patients are involved. The generator script was lost
in an earlier version of the repo, so the CSV is the only artefact left.
I ran `python -m experiments.audit_data` before modelling, and it turned up some
quirks you should know about:

| Issue | What I found | How it's handled |
|---|---|---|
| Red-cell indices don't follow their definitions | MCV, MCH and MCHC are supposed to be computed from RBC/Hb/Hct. Here the correlation between recorded and computed values is ~0.00. | Kept as features. An ablation shows they add nothing (ΔR² ≈ 0.000). |
| Hct is almost exactly 3 × Hb | ratio 3.00 ± 0.04, VIF ≈ 90 for both | Ridge/L2 penalties everywhere. Individual Hb/Hct coefficients aren't interpreted. |
| Target is clipped at 0.5 % | 410 rows (20.5 %) sit exactly on 0.5. That's 83 % of patients aged 60+. | Modelled explicitly with a Tobit (censored) regression. |
| `Anemia_Type` is derived from other columns | It agrees with the WHO Hb cut-offs (all but 1 of 2,000 rows). But the "Microcytic" group has the *highest* median ferritin (82 ng/mL), which is backwards for iron deficiency. | Excluded from features (it would leak) |

All the numbers are in `results/data_audit.json`.

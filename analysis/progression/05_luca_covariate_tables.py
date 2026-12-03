"""Sample, donor, study and covariate tables for the LuCA LUAD cohort by UICC stage (Referee 1, Comment 5)."""
import os

import numpy as np
import pandas as pd

SCRATCH = os.environ.get("DG_SCRATCH", os.path.expanduser("~/.cache/dg_scratch"))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
STAGES = ["I", "II", "III", "III or IV", "IV"]

obs = pd.read_parquet(f"{SCRATCH}/luca_obs.parquet")
luad = obs[obs.disease == "lung adenocarcinoma"].copy()
luad = luad[luad.uicc_stage.isin(STAGES)]
donors = luad.groupby("donor_id").agg(stage=("uicc_stage", "first"), study=("study", "first"), age=("age", "first"),
                                      sex=("sex", "first"), smoker=("ever_smoker", "first"), platform=("platform", "first"),
                                      n_cells=("cell_id", "size"), n_samples=("sample", "nunique"))

summary = pd.DataFrame({
    "donors": donors.groupby("stage").size(),
    "samples": luad.groupby("uicc_stage")["sample"].nunique(),
    "studies": luad.groupby("uicc_stage").study.nunique(),
    "cells": luad.groupby("uicc_stage").size(),
    "cells_per_donor_median": donors.groupby("stage").n_cells.median(),
    "age_median": donors.groupby("stage").age.median(),
    "age_q1": donors.groupby("stage").age.quantile(.25),
    "age_q3": donors.groupby("stage").age.quantile(.75),
    "age_missing_donors": donors.groupby("stage").age.apply(lambda s: s.isna().sum()),
    "pct_female_of_known": donors.groupby("stage").sex.apply(lambda s: 100 * (s == "female").sum() / max(1, s.isin(["female", "male"]).sum())),
    "pct_ever_smoker_of_known": donors.groupby("stage").smoker.apply(lambda s: 100 * (s == "yes").sum() / max(1, s.isin(["yes", "no"]).sum())),
    "smoking_unknown_donors": donors.groupby("stage").smoker.apply(lambda s: (~s.isin(["yes", "no"])).sum()),
}).reindex(STAGES)
summary.loc["all LUAD"] = [donors.shape[0], luad["sample"].nunique(), luad.study.nunique(), len(luad), donors.n_cells.median(),
                           donors.age.median(), donors.age.quantile(.25), donors.age.quantile(.75), donors.age.isna().sum(),
                           100 * (donors.sex == "female").sum() / donors.sex.isin(["female", "male"]).sum(),
                           100 * (donors.smoker == "yes").sum() / donors.smoker.isin(["yes", "no"]).sum(), (~donors.smoker.isin(["yes", "no"])).sum()]
summary.to_csv(f"{OUT}/luca_luad_by_stage_summary.csv")
print(summary.round(1).to_string())

tables = {
    "donors_by_study": pd.crosstab(donors.study, donors.stage).reindex(columns=STAGES, fill_value=0),
    "donors_by_platform": pd.crosstab(donors.platform, donors.stage).reindex(columns=STAGES, fill_value=0),
    "cells_by_sample_origin": pd.crosstab(luad.origin.fillna("unknown"), luad.uicc_stage).reindex(columns=STAGES, fill_value=0),
    "cells_by_cell_type": pd.crosstab(luad.cell_type_major, luad.uicc_stage).reindex(columns=STAGES, fill_value=0),
    "cells_by_tissue": pd.crosstab(luad.tissue, luad.uicc_stage).reindex(columns=STAGES, fill_value=0),
    "cells_by_assay": pd.crosstab(luad.assay, luad.uicc_stage).reindex(columns=STAGES, fill_value=0),
}
for name, table in tables.items():
    table.to_csv(f"{OUT}/luca_luad_{name}.csv")
    print(f"\n{name}\n", table.to_string())

# stage is confounded with study and platform: how much of the variation in stage does each explain (eta^2 on ordinal stage I-IV)?
ordinal = donors[donors.stage.isin(["I", "II", "III", "IV"])].copy()
ordinal["s"] = ordinal.stage.map({"I": 1, "II": 2, "III": 3, "IV": 4})
for factor in ["study", "platform"]:
    group_means = ordinal.groupby(factor).s.transform("mean")
    print(f"\nshare of variance in ordinal stage (I-IV, {len(ordinal)} donors) explained by {factor}: {1 - ((ordinal.s - group_means) ** 2).sum() / ((ordinal.s - ordinal.s.mean()) ** 2).sum():.2f}")
print("age vs stage Spearman (donors with age):", ordinal.dropna(subset=["age"])[["age", "s"]].corr(method="spearman").iloc[0, 1].round(2))

# overlap with the Census primary cells of the LuCA extended atlas, by donor (see 00_census_overlap.py)
overlap_path = f"{SCRATCH}/luca_census_overlap_by_donor.csv"
if os.path.exists(overlap_path):
    overlap = pd.read_csv(overlap_path).set_index("donor_id")
    donors["frac_cells_primary_in_census_extended"] = overlap.frac_primary.reindex(donors.index)
    table = donors.groupby("stage").frac_cells_primary_in_census_extended.agg(donors_all_cells_primary=lambda s: int((s == 1).sum()),
                                                                              donors_no_cells_primary=lambda s: int((s == 0).sum())).reindex(STAGES)
    table.to_csv(f"{OUT}/luca_luad_census_overlap_by_stage.csv")
    print("\nLUAD donors whose cells are all / none primary Census cells of the LuCA extended atlas:\n", table.to_string())

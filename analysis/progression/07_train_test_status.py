"""Reproduce the donor-wise train/test assignment from data/donor_covariates.pkl (same code as
data/shuffle_split_normalize.py, seed 0, 70/30) and report the status of every LuCA LUAD donor.

Sanity checks: 7,924 train / 3,554 test donors (manuscript, Methods 4.7); donors confirmed to be test donors in the
public test shards (00_census_overlap.py) must be assigned 'test'.
"""
import os
import numpy as np
import pandas as pd

SCRATCH = os.environ.get("DG_SCRATCH", os.path.expanduser("~/.cache/dg_scratch"))
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
SPLIT = 0.7

np.random.seed(0)
dc = pd.read_pickle(os.path.join(HERE, "..", "..", "data", "donor_covariates.pkl"))
assignment = {}
for donors in dc["donor_counts"].sort_values(key=lambda s: s.map(lambda d: sum(d.values())), ascending=False):
    total, train = sum(donors.values()), sum(n for d, n in donors.items() if assignment.get(d) == "train")
    for d, n in donors.items():
        if d not in assignment:
            assignment[d] = "train" if (len(donors) == 1 and np.random.rand() < SPLIT) or (len(donors) > 1 and train < SPLIT * total) else "test"
            train += n * (assignment[d] == "train")
status = pd.Series(assignment)
print("donors:", len(status), status.value_counts().to_dict())

# cells per donor in the training pool (after vocabulary filtering)
cells = {}
for donors in dc["donor_counts"]:
    for d, n in donors.items():
        cells[d] = cells.get(d, 0) + n
cells = pd.Series(cells)
print("train cells fraction:", cells[status[status == "train"].index].sum() / cells.sum())


EXTENDED = "1e6a6ef9-7ec9-4c90-bbfb-2ad3c3165fd1"
obs = pd.read_parquet(f"{SCRATCH}/luca_obs.parquet", columns=["donor_id", "sample", "uicc_stage", "study", "disease", "observation_joinid"])
obs["donor_key"] = EXTENDED + " & " + obs.donor_id.astype(str)
obs["status"] = obs.donor_key.map(status).fillna("not in corpus")

donor = obs.groupby("donor_id").agg(disease=("disease", "first"), stage=("uicc_stage", "first"), study=("study", "first"),
                                    samples=("sample", "nunique"), cells_hf=("donor_key", "size"), status=("status", "first"),
                                    donor_key=("donor_key", "first"))
donor["cells_in_corpus"] = donor.donor_key.map(cells).fillna(0).astype(int)
assert (obs.groupby("donor_id").status.nunique() == 1).all()

# consistency with the independent public test-shard check (script 00)
conf = pd.read_csv(f"{RES}/luca_census_overlap_by_donor.csv").set_index("donor_id")
donor["confirmed_test_donor"] = conf.confirmed_test_donor.reindex(donor.index)
print("confirmed test donors from public shards:", int(donor.confirmed_test_donor.sum()),
      "| of which assigned 'test' by the reproduced split:", int((donor[donor.confirmed_test_donor].status == "test").sum()))

luad = donor[donor.disease == "lung adenocarcinoma"].copy()
print("\nLUAD donors by status:", luad.status.value_counts().to_dict())
print("LUAD donors with a stage:", luad.stage.notna().sum())
donor.reset_index().to_csv(f"{RES}/luca_donor_train_test_status.csv", index=False)

order = ["I", "II", "III", "III or IV", "IV"]
def summarise(df):
    return pd.Series({"donors": len(df), "samples": int(df.samples.sum()), "studies": df.study.nunique(), "cells_hf": int(df.cells_hf.sum())})
table = luad[luad.stage.isin(order)].groupby(["status", "stage"]).apply(summarise).reset_index()
table["stage"] = pd.Categorical(table.stage, order)
table = table.sort_values(["status", "stage"])
total = luad.groupby("status").apply(summarise).reset_index().assign(stage="all LUAD")
table = pd.concat([table, total]).sort_values(["status", "stage"], key=lambda s: s.map({**{o: i for i, o in enumerate(order)}, "all LUAD": 9}) if s.name == "stage" else s)
print(table.to_string(index=False))
table.to_csv(f"{RES}/luca_luad_train_test_by_stage.csv", index=False)

print("\nLUAD studies with donors in train / test:")
print(pd.crosstab(luad.study, luad.status).to_string())
print("\nLUAD stage x status (donors):")
print(pd.crosstab(luad.stage.fillna("NA"), luad.status).to_string())

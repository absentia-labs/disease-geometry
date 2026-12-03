"""Is the LuCA data used for Figure 6 part of the training corpus?  (Referee 1, Comments 4 and 5)

The training corpus is the set of PRIMARY cells (is_primary_data) of CELLxGENE Census 2025-11-17 datasets with >= 10^4 cells.
The Census contains LuCA itself: dataset 1e6a6ef9-7ec9-4c90-bbfb-2ad3c3165fd1 ("LuCA -- extended atlas", 1,283,972 cells) and
dataset 232f6a5a-a04c-4758-a6e8-88ab2e3a6e69 ("LuCA -- core atlas", 892,296 cells, all flagged non-primary, i.e. duplicates).
We match the 148,171 LuCA cells used for Figure 6 (HF repo Louis-Alexandre/LUAD_analysis) to the Census by observation_joinid.

Needs: 01_assemble_luca.py output, `pip install cellxgene-census`, network access.  Optional: the public test shards
(HF dataset Louis-Alexandre/cxg_primary_test_chunk0, `$DG_SCRATCH/testshards/*.h5ad`) to list LuCA donors that are confirmed
test donors (only chunk0 of each condition is public, so this is a lower bound).
"""
import glob
import os

import anndata as ad
import cellxgene_census
import pandas as pd

SCRATCH = os.environ.get("DG_SCRATCH", os.path.expanduser("~/.cache/dg_scratch"))
EXTENDED, CORE = "1e6a6ef9-7ec9-4c90-bbfb-2ad3c3165fd1", "232f6a5a-a04c-4758-a6e8-88ab2e3a6e69"

census = cellxgene_census.open_soma(census_version="2025-11-17")
census_obs = cellxgene_census.get_obs(census, "homo_sapiens", value_filter=f"dataset_id in {[EXTENDED, CORE]}",
                                      column_names=["soma_joinid", "observation_joinid", "dataset_id", "donor_id", "is_primary_data", "disease"])
census_obs["dataset_id"] = census_obs.dataset_id.astype(str)
primary = census_obs[census_obs.is_primary_data & (census_obs.dataset_id == EXTENDED)]
print("Census primary cells of LuCA extended atlas:", len(primary), "| non-primary cells in the two LuCA datasets:", int((~census_obs.is_primary_data).sum()))

obs = pd.read_parquet(f"{SCRATCH}/luca_obs.parquet")
obs["primary_in_census_extended"] = obs.observation_joinid.isin(set(primary.observation_joinid))
obs["in_census_any"] = obs.observation_joinid.isin(set(census_obs.observation_joinid))
print("\nHF LuCA cells found in the Census LuCA datasets (any):", int(obs.in_census_any.sum()), "/", len(obs))
print(obs.groupby("disease")[["primary_in_census_extended"]].agg(["sum", "mean"]).round(3).to_string())
print("total primary:", int(obs.primary_in_census_extended.sum()), "/", len(obs), f"({obs.primary_in_census_extended.mean():.1%})")

donor = obs.groupby("donor_id").agg(disease=("disease", "first"), stage=("uicc_stage", "first"), cells=("cell_id", "size"),
                                    frac_primary=("primary_in_census_extended", "mean"))
census_donor = primary.drop_duplicates("observation_joinid").merge(obs[["observation_joinid", "donor_id"]], on="observation_joinid")
print("\ndonor_id identical between the HF file and the Census for matched cells:",
      (census_donor.donor_id_x.astype(str) == census_donor.donor_id_y.astype(str)).mean())

test_keys = set()
for path in glob.glob(f"{SCRATCH}/testshards/*.h5ad"):
    test_keys |= set(ad.read_h5ad(path, backed="r").obs["donor_key"].astype(str).unique())
donor["confirmed_test_donor"] = [f"{EXTENDED} & {d}" in test_keys for d in donor.index]
print("\nLuCA donors:", len(donor), "| confirmed test donors in public chunk0 shards (lower bound):", int(donor.confirmed_test_donor.sum()))
print(pd.crosstab([donor.disease, donor.stage.fillna("NaN")], donor.confirmed_test_donor).to_string())
donor.reset_index().to_csv(f"{SCRATCH}/luca_census_overlap_by_donor.csv", index=False)

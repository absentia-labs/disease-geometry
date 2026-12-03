"""Assemble the LuCA cell table used for the donor-level progression analysis.

Inputs (Hugging Face repo Louis-Alexandre/LUAD_analysis, downloaded to $DG_SCRATCH):
    luca/luca_chunk{0..14}.h5ad                  LuCA cells (148,171)
    emb/polygene_embeddings.npy                  checkpoint-600000 disease-token embeddings (Fig. 6, stage ordering)
    emb/lung_cancer_atlas_embeddings.npy         checkpoint-1500000 embeddings (Fig. 6, geodesic / IGIG)
Embedding rows follow the chunks in the order below, the same order as luca_geometry.ipynb.

Outputs ($DG_SCRATCH): luca_obs.parquet, luca_obsm.npz
"""
import os

import anndata as ad
import numpy as np
import pandas as pd

SCRATCH = os.environ.get("DG_SCRATCH", os.path.expanduser("~/.cache/dg_scratch"))
CHUNK_ORDER = [0, 4, 12, 9, 8, 6, 11, 14, 13, 5, 7, 2, 10, 1, 3]
OBSM_KEYS = ["X_scANVI", "X_scVI", "X_umap"]

obs, obsm = [], {key: [] for key in OBSM_KEYS}
for chunk in CHUNK_ORDER:
    adata = ad.read_h5ad(f"{SCRATCH}/luca/luca_chunk{chunk}.h5ad", backed="r")
    frame = adata.obs.copy()
    frame["chunk"] = chunk
    obs.append(frame)
    for key in OBSM_KEYS:
        obsm[key].append(np.asarray(adata.obsm[key]))

obs = pd.concat(obs)
obs.index.name = "cell_id"
obs = obs.reset_index()
for column in obs.columns:
    if str(obs[column].dtype) == "category":
        obs[column] = obs[column].astype(object)
obs.to_parquet(f"{SCRATCH}/luca_obs.parquet")
np.savez(f"{SCRATCH}/luca_obsm.npz", **{key: np.concatenate(value) for key, value in obsm.items()})

embeddings = {name: np.load(f"{SCRATCH}/emb/{name}.npy") for name in ["polygene_embeddings", "lung_cancer_atlas_embeddings"]}
print("cells", len(obs), {name: value.shape for name, value in embeddings.items()})
assert all(len(value) == len(obs) for value in embeddings.values())
print(obs.disease.value_counts().to_string())
print(obs.uicc_stage.value_counts(dropna=False).to_string())
print("donors", obs.donor_id.nunique(), "samples", obs["sample"].nunique(), "studies", obs.study.nunique(), "datasets", obs.dataset.nunique())

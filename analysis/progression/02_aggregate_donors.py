"""Per-donor mean representations of LuCA LUAD cells, for several representation spaces and cell subsets.

Needs the outputs of 01_assemble_luca.py and the LuCA chunks in $DG_SCRATCH.
Also extracts the raw expression of the 10,000-cell random subsample used by luca_geometry.ipynb
(np.random.seed(4); np.random.choice WITH replacement) so the cell-level R^2 can be reproduced exactly.

Outputs ($DG_SCRATCH/donor_means): donors.csv, <subset>__<space>.npy, sample_X.npy, sample_index.npy
"""
import os

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

SCRATCH = os.environ.get("DG_SCRATCH", os.path.expanduser("~/.cache/dg_scratch"))
OUT = f"{SCRATCH}/donor_means"
os.makedirs(OUT, exist_ok=True)
CHUNK_ORDER = [0, 4, 12, 9, 8, 6, 11, 14, 13, 5, 7, 2, 10, 1, 3]

obs = pd.read_parquet(f"{SCRATCH}/luca_obs.parquet")
obsm = np.load(f"{SCRATCH}/luca_obsm.npz")
spaces = {
    "pg600k": np.load(f"{SCRATCH}/emb/polygene_embeddings.npy"),
    "pg1500k": np.load(f"{SCRATCH}/emb/lung_cancer_atlas_embeddings.npy"),
    "scANVI": obsm["X_scANVI"],
    "scVI": obsm["X_scVI"],
    "umap": obsm["X_umap"],
}

luad = (obs.disease == "lung adenocarcinoma").to_numpy()
subsets = {
    "all": luad,
    "tumor": luad & (obs.cell_type_major == "Tumor cells").to_numpy(),
    "at2_malignant": luad & obs.cell_type.isin(["pulmonary alveolar type 2 cell", "malignant cell"]).to_numpy(),
    # removes the tissue-of-origin confound (stage IV cells are mostly brain / lymph node / pleural metastases)
    "lung_primary": luad & (obs.tissue == "lung").to_numpy() & (obs.origin == "tumor_primary").to_numpy(),
    "lung_primary_tumor": luad & (obs.tissue == "lung").to_numpy() & (obs.origin == "tumor_primary").to_numpy() & (obs.cell_type_major == "Tumor cells").to_numpy(),
}
print({name: int(mask.sum()) for name, mask in subsets.items()})

donors = pd.Index(sorted(obs.loc[luad, "donor_id"].unique()))
donor_code = pd.Categorical(obs.donor_id, categories=donors).codes  # -1 for non-LUAD donors


def indicator(mask, rows=None):
    """donors x cells sparse 0/1 matrix for the cells in `mask` (optionally restricted to `rows`)."""
    idx = np.flatnonzero(mask) if rows is None else rows[mask[rows]]
    return sp.csr_matrix((np.ones(len(idx), dtype=np.float32), (donor_code[idx], idx)), shape=(len(donors), len(obs)))


counts = {}
for name, mask in subsets.items():
    indicator_matrix = indicator(mask)
    counts[name] = np.asarray(indicator_matrix.sum(1)).ravel()
    for space, embedding in spaces.items():
        sums = indicator_matrix @ embedding
        with np.errstate(invalid="ignore"):
            means = sums / counts[name][:, None]
        np.save(f"{OUT}/{name}__{space}.npy", means.astype(np.float32))

# raw expression: donor means + the notebook's random subsample, one pass over the chunks
sample_mask = (obs.disease.isin(["lung adenocarcinoma", "normal"])).to_numpy()
positions = np.flatnonzero(sample_mask)
np.random.seed(4)
sample = positions[np.random.choice(np.arange(len(positions)), size=int(1e4))]  # replace=True, as in the notebook
np.save(f"{OUT}/sample_index.npy", sample)
unique_sample = np.unique(sample)

raw_sums = {name: None for name in subsets}
sample_rows = {}
offset = 0
for chunk in CHUNK_ORDER:
    adata = ad.read_h5ad(f"{SCRATCH}/luca/luca_chunk{chunk}.h5ad")
    n = adata.n_obs
    X = sp.csr_matrix(adata.X)
    rows = np.arange(offset, offset + n)
    for name, mask in subsets.items():
        local = np.flatnonzero(mask[offset:offset + n])
        if len(local):
            indicator_local = sp.csr_matrix((np.ones(len(local), dtype=np.float32), (donor_code[offset + local], local)), shape=(len(donors), n))
            part = (indicator_local @ X).toarray()
            raw_sums[name] = part if raw_sums[name] is None else raw_sums[name] + part
    in_chunk = unique_sample[(unique_sample >= offset) & (unique_sample < offset + n)]
    for row in in_chunk:
        sample_rows[row] = X[row - offset].toarray().ravel().astype(np.float32)
    offset += n
    print("chunk", chunk, "done", flush=True)

for name in subsets:
    np.save(f"{OUT}/{name}__raw.npy", (raw_sums[name] / counts[name][:, None]).astype(np.float32))
np.save(f"{OUT}/sample_X.npy", np.stack([sample_rows[row] for row in sample]))

meta = obs.loc[luad].groupby("donor_id").agg(
    stage=("uicc_stage", "first"), study=("study", "first"), dataset=("dataset", "first"),
    n_samples=("sample", "nunique"), age=("age", "first"), sex=("sex", "first"), ever_smoker=("ever_smoker", "first"),
    platform=("platform", "first"), assay=("assay", "first"),
    origin_main=("origin", lambda s: s.mode().iloc[0] if s.notna().any() else None),
    n_cells=("cell_id", "size")).reindex(donors)
for name in subsets:
    meta[f"n_cells_{name}"] = counts[name]
meta.to_csv(f"{OUT}/donors.csv")
print(meta.head().to_string())

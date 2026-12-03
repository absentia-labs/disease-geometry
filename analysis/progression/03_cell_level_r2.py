"""Reproduce the cell-level stage-ordering R^2 of Figure 6 (luca_geometry.ipynb, part 1) and measure its sensitivity.

Procedure of the notebook: 10,000 LUAD+normal cells drawn at random (seed 4, with replacement); a straight line in each
coordinate system from the mean of stage I cells to the mean of stage IV cells; 100 points along it; at each point the
mean UICC stage of the k=100 nearest cells; R^2 against the line y = 1 + 3t.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances, r2_score

SCRATCH = os.environ.get("DG_SCRATCH", os.path.expanduser("~/.cache/dg_scratch"))
STAGE = {"non-cancer": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "III or IV": 3.5}
K, T = 100, np.linspace(0, 1, 100)

obs = pd.read_parquet(f"{SCRATCH}/luca_obs.parquet")
obsm = np.load(f"{SCRATCH}/luca_obsm.npz")
spaces = {"Polygene (ckpt 600k)": np.load(f"{SCRATCH}/emb/polygene_embeddings.npy"),
          "Polygene (ckpt 1.5M)": np.load(f"{SCRATCH}/emb/lung_cancer_atlas_embeddings.npy"),
          "scANVI": obsm["X_scANVI"], "UMAP": obsm["X_umap"]}  # X_scVI has NaN for 18,289 cells and is not compared in the paper
stage = obs.uicc_stage.map(STAGE).to_numpy()


def r2_for(coordinates, index):
    stages = stage[index]
    start = coordinates[stages == 1].mean(0)
    end = coordinates[stages == 4].mean(0)
    path = start + T[:, None] * (end - start)
    nearest = np.argsort(pairwise_distances(path, coordinates), axis=-1)[:, :K]
    return r2_score(1 + 3 * T, [stages[row].mean() for row in nearest])


# 1. exact reproduction (seed 4, same sample)
sample = np.load(f"{SCRATCH}/donor_means/sample_index.npy")
print("sample: %d draws, %d unique cells, %d unique donors" % (len(sample), len(set(sample)), obs.donor_id.iloc[sample].nunique()))
print("NaN stage in sample:", int(np.isnan(stage[sample]).sum()))
raw = np.load(f"{SCRATCH}/donor_means/sample_X.npy")
exact = {"Raw counts": r2_for(raw, sample)}
for name, embedding in spaces.items():
    exact[name] = r2_for(embedding[sample], sample)
print("\nExact reproduction (seed 4):")
for name, value in exact.items():
    print(f"  {name:22s} R2 = {value:6.3f}")

# 2. sensitivity to the random subsample (other seeds, same procedure; raw counts omitted)
positions = np.flatnonzero(obs.disease.isin(["lung adenocarcinoma", "normal"]))
rows = []
for seed in range(30):
    rng = np.random.RandomState(seed)
    index = positions[rng.choice(np.arange(len(positions)), size=int(1e4))]
    rows.append({name: r2_for(embedding[index], index) for name, embedding in spaces.items()} | {"seed": seed})
sensitivity = pd.DataFrame(rows).set_index("seed")
print("\nR2 over 30 random subsamples of 10,000 cells (mean, sd, min, max):")
print(sensitivity.agg(["mean", "std", "min", "max"]).T.round(3).to_string())
sensitivity.to_csv(f"{SCRATCH}/cell_level_r2_seeds.csv")

# 3. what defines the path: endpoints are stage I and stage IV means; test only the intermediate (II, III) positions
index = sample
for name in ["Polygene (ckpt 600k)", "scANVI"]:
    coordinates, stages = spaces[name][index], stage[index]
    start, end = coordinates[stages == 1].mean(0), coordinates[stages == 4].mean(0)
    path = start + T[:, None] * (end - start)
    nearest = np.argsort(pairwise_distances(path, coordinates), axis=-1)[:, :K]
    observed = np.array([stages[row].mean() for row in nearest])
    middle = (T > 0.2) & (T < 0.8)
    print(f"\n{name}: R2 restricted to the middle of the path (0.2<t<0.8): {r2_score((1 + 3 * T)[middle], observed[middle]):.3f}")

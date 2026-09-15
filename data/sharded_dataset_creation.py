import os
import json
import math
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData
from anndata.experimental import read_elem, sparse_dataset
from tqdm import tqdm

data_path = "/media/lleger/LaCie1/cellxgene/"
output_path = "/media/rohola/ssd_storage/primary/"
shard_size = 10_000

phenotypes = ['development_stage', 'cell_type', 'disease', 'assay', 'tissue', 'sex']
polygene_vocabulary = json.load(open("polygene_vocabulary.json"))
vocabularies = {phenotype: set(polygene_vocabulary[phenotype]) for phenotype in phenotypes}

standard_categories = ["assay", "cell_type", "development_stage", "sex", "disease", "tissue",
                       "is_primary_data", "donor_id", "observation_joinid", "suspension_type"]
standard_categories = set(standard_categories) | {category + "_ontology_term_id" for category in phenotypes}

os.makedirs(output_path, exist_ok=True)


def in_vocabulary(series, vocabulary):
    ok = {value for value in series.unique()
          if vocabulary.issuperset(set(value.split(" || ")) - {"unknown"})}
    return series.isin(ok)


def is_counts(group):
    values = np.asarray((group["data"] if isinstance(group, h5py.Group) else group)[:100]).ravel()
    return values.min() >= 0 and np.all(np.mod(values, 1) == 0)

progress = tqdm(sorted(os.listdir(data_path)))

done = sorted(set([file.split('_chunk')[0] for file in os.listdir(output_path)]))[:-1]
for filename in progress:
    dataset_id = filename.split(".")[0]
    if dataset_id in done: 
        continue
    progress.set_description(f"{os.path.getsize(data_path + filename) / 1e9:.1f} GB")
    
    with h5py.File(data_path + filename, "r") as handle:

        observations = read_elem(handle["obs"])
        observations["dataset_id"] = dataset_id
        extra = observations.drop(columns=standard_categories | {"dataset_id"})
        observations = observations[list(standard_categories) + ["dataset_id"]]
        selected = np.flatnonzero(np.logical_and.reduce(
            [in_vocabulary(observations[phenotype], vocabularies[phenotype]).to_numpy() for phenotype in phenotypes]
            + [observations["is_primary_data"].to_numpy(dtype=bool)]
        ))
        #np.random.default_rng(0).shuffle(selected)
        if selected.size == 0:
            continue
        raw = "raw" in handle and is_counts(handle["raw"]["X"])
        if not raw and not is_counts(handle["X"]):
            raise ValueError(f"{dataset_id}: no raw counts in raw.X or X")

        layer = handle["raw"]["X"] if raw else handle["X"]
        variables = read_elem(handle["raw"]["var"] if raw else handle["var"])
        if not variables.index.str.startswith("ENS").all():
            raise ValueError(f"{dataset_id}: var index is not Ensembl")
        matrix = sparse_dataset(layer) if layer.attrs["encoding-type"].endswith("_matrix") else layer

        for index in tqdm(range(math.ceil(len(selected) / shard_size)), desc="split"):
            rows = selected[index * shard_size:(index + 1) * shard_size]
            AnnData(
                X=sp.csr_matrix(matrix[rows]).astype(np.uint32),
                obs=observations.iloc[rows].copy(),
                var=variables,
                obsm={"extra": extra.iloc[rows].copy()},
            ).write_h5ad(f"{output_path}{dataset_id}_chunk{index:05d}.h5ad")

import pandas as pd, scanpy as sc, numpy as np
import os, math
from joblib import Parallel, delayed
from tqdm import tqdm

dataset_path = "/media/rohola/ssd_storage/primary/"
output_path = "/home/lleger/Documents/primary/"
os.makedirs(output_path, exist_ok=True)

files = os.listdir(dataset_path)
files = files[:int(0.5*len(files))]
assert files, f"no files in {dataset_path}"
bucket_size = 50  # shards
shard_size = 10_000
number_of_jobs = 4

np.random.shuffle(files)

def lazy_shuffle(job):
    bucket_files = files[job * bucket_size:(job + 1) * bucket_size]

    data = sc.concat([sc.read_h5ad(dataset_path + file) for file in bucket_files], join="outer")
    data.obsm.clear()
    data = data[np.random.permutation(data.n_obs)]

    for index in range(math.ceil(data.n_obs / shard_size)):
        data[index * shard_size:(index + 1) * shard_size].copy() \
            .write_h5ad(f"{output_path}job{job}_chunk{index}.h5ad")

Parallel(number_of_jobs)(delayed(lazy_shuffle)(job) for job in tqdm(range(math.ceil(len(files) / bucket_size))))

for chunk, file in enumerate(os.listdir(output_path)):
    os.rename(output_path + file, f"{output_path}cxg_chunk{chunk}.h5ad")
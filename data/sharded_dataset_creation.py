import argparse
import os
import json
import math
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
import cellxgene_census
from anndata import AnnData
from anndata.experimental import read_elem, sparse_dataset
from joblib import Parallel, delayed
from skmisc.loess import loess
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--data-path", default="/media/lleger/LaCie1/cellxgene/")
parser.add_argument("--output-path", default="/media/rohola/ssd_storage/primary/")
parser.add_argument("--shuffled-output-path", default="/home/lleger/Documents/primary/")
parser.add_argument("--shard-size", type=int, default=10_000)
parser.add_argument("--bucket-size", type=int, default=30)
parser.add_argument("--census-version", default="2025-11-17")
args = parser.parse_args()

data_path = args.data_path
output_path = args.output_path
shuffled_output_path = args.shuffled_output_path
shard_size = args.shard_size
bucket_size = args.bucket_size # shards
census_version = args.census_version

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


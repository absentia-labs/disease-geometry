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

## HVG script :
path = output_path
files = os.listdir(path)
n_jobs = 8

def mean_variance(file):
    adata = sc.read_h5ad(path + file)
    return pd.DataFrame({"N": adata.X.shape[0],
                         "sum": np.bincount(adata.X.indices, adata.X.data, adata.shape[1]),
                         "squared_sum": np.bincount(adata.X.indices, adata.X.data**2, adata.shape[1])},
                        index=adata.var.index)

running_counts = pd.concat(tqdm(Parallel(n_jobs, return_as="generator_unordered")(
    delayed(mean_variance)(file) for file in files), total=len(files))).groupby(level=0).sum()

N = running_counts["N"]
mean = running_counts["sum"] / N
var = (running_counts["squared_sum"] - running_counts["sum"]**2 / N) / (N - 1)

keep = (mean > 0) & (var > 0)
fit = loess(np.log10(mean[keep]), np.log10(var[keep]), span=0.3, degree=2)
fit.fit()
expected_sd = pd.Series(np.sqrt(10**fit.outputs.fitted_values), index=mean.index[keep])

def residual_variance(file):
    adata = sc.read_h5ad(path + file)
    genes = adata.var.index
    counts = adata.X
    gene_mean = mean.reindex(genes).values
    gene_sd = expected_sd.reindex(genes).values
    clip = np.sqrt(N.reindex(genes).values)
    zero_score = -gene_mean / gene_sd
    score = np.minimum((counts.data - gene_mean[counts.indices]) / gene_sd[counts.indices], clip[counts.indices])
    return pd.Series(counts.shape[0] * zero_score**2 + np.bincount(counts.indices, score**2 - zero_score[counts.indices]**2, len(genes)), index=genes)

squared_sum = pd.concat(tqdm(Parallel(n_jobs, return_as="generator_unordered")(
    delayed(residual_variance)(file) for file in files), total=len(files))).groupby(level=0).sum()
hvg = (squared_sum.reindex(expected_sd.index) / (N[expected_sd.index] - 1)).sort_values(ascending=False)


pd.to_pickle(hvg, "hvg.pkl")
json.dump(hvg.to_dict(), open("hvg.json", "w"))

with cellxgene_census.open_soma(census_version=census_version) as census:
    var = cellxgene_census.get_var(
        census, "homo_sapiens",
        column_names=["feature_id", "feature_name", "feature_type"],
    )

json.dump(dict(zip(var.feature_id, var.feature_name)), open("ensembl_to_name.json", "w"))
json.dump(dict(zip(var.feature_id, var.feature_type)), open("ensembl_to_biotype.json", "w"))

dataset_path = output_path
os.makedirs(shuffled_output_path, exist_ok=True)

files = os.listdir(dataset_path)
assert files, f"no files in {dataset_path}"
number_of_jobs = 8

np.random.shuffle(files)
files = files[:int(0.5*len(files))]

hvg = json.load(open('hvg.json'))
genes = list(hvg.keys())

def reindex(adata):
    idx = adata.var_names.get_indexer(genes)
    X = sp.hstack([adata.X, sp.csr_matrix((adata.n_obs, 1), dtype=adata.X.dtype)], format="csc")
    out = ad.AnnData(X[:, np.where(idx < 0, X.shape[1] - 1, idx)].tocsr(), obs=adata.obs.copy())
    out.var_names = genes
    return out

def lazy_shuffle(job):
    bucket_files = files[job * bucket_size:(job + 1) * bucket_size]

    data = sc.concat([reindex(sc.read_h5ad(dataset_path + file)) for file in bucket_files], join="outer")
    data.obsm.clear()
    data = data[np.random.permutation(data.n_obs)]

    for index in range(math.ceil(data.n_obs / shard_size)):
        data[index * shard_size:(index + 1) * shard_size].copy() \
            .write_h5ad(f"{shuffled_output_path}job{job}_chunk{index}.h5ad")

Parallel(number_of_jobs)(delayed(lazy_shuffle)(job) for job in tqdm(range(math.ceil(len(files) / bucket_size))))

for chunk, file in enumerate(os.listdir(shuffled_output_path)):
    os.rename(shuffled_output_path + file, f"{shuffled_output_path}cxg_chunk{chunk}.h5ad")

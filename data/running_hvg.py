## HVG script :
import argparse, json
from tqdm import tqdm
import cellxgene_census
from skmisc.loess import loess
from joblib import Parallel, delayed
import os, numpy as np, pandas as pd, scanpy as sc

parser = argparse.ArgumentParser()
parser.add_argument("--output-path", default="/media/rohola/ssd_storage/primary/")
parser.add_argument("--census-version", default="2025-11-17")
args = parser.parse_args()

## HVG script:

path = args.output_path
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

json.dump(hvg.to_dict(), open("hvg.json", "w"))

with cellxgene_census.open_soma(census_version=args.census_version) as census:
    var = cellxgene_census.get_var(
        census, "homo_sapiens",
        column_names=["feature_id", "feature_name", "feature_type"],
    )

json.dump(dict(zip(var.feature_id, var.feature_name)), open("ensembl_to_name.json", "w"))
json.dump(dict(zip(var.feature_id, var.feature_type)), open("ensembl_to_biotype.json", "w"))

import argparse
import os, math, json, shutil
import numpy as np, pandas as pd, scanpy as sc
from joblib import Parallel, delayed
import scipy.sparse as sp
from tqdm import tqdm
import anndata as ad

parser = argparse.ArgumentParser()
parser.add_argument("--output-path", default="/media/rohola/ssd_storage/primary/")
parser.add_argument("--donor-covariates-path", default="donor_covariates.pkl")
parser.add_argument("--train-test-split", default=0.7)
parser.add_argument("--shuffled-output-path", default="/home/lleger/Documents/cxg/")
parser.add_argument("--shard-size", type=int, default=10_000)
parser.add_argument("--bucket-size", type=int, default=50)
parser.add_argument("--min_genes", type=int, default=200)
parser.add_argument("--min_umi", type=int, default=0)
parser.add_argument("--subset", type=float, default=1)
args = parser.parse_args()

np.random.seed(0)

dataset_path = args.output_path
shuffled_output_path = args.shuffled_output_path
shard_size = args.shard_size
bucket_size = args.bucket_size
number_of_jobs = 4

hvg = json.load(open('../model/vocab/hvg.json'))
genes = list(hvg.keys())
gene_index = pd.Index(genes)

train_test_split = args.train_test_split
donor_covariates = pd.read_pickle(args.donor_covariates_path)

assignment = {}
for donors in donor_covariates['donor_counts'].sort_values(key=lambda s: s.map(lambda d: sum(d.values())), ascending=False):
    total, train = sum(donors.values()), sum(n for d, n in donors.items() if assignment.get(d) == 'train')
    for d, n in donors.items():
        if d not in assignment:
            assignment[d] = 'train' if (len(donors) == 1 and np.random.rand() < train_test_split) or (len(donors) > 1 and train < train_test_split * total) else 'test'
            train += n * (assignment[d] == 'train')

train_donors = {d for d, s in assignment.items() if s == 'train'}
test_donors = {d for d, s in assignment.items() if s == 'test'}

files = os.listdir(dataset_path)
np.random.shuffle(files)
files = files[:int(args.subset*len(files))] #optional subset

def normalize_gene_expression(adata, noisy_count=args.min_umi):
    result = adata[np.diff(adata.X.indptr) >= args.min_genes].copy()
    print("removed", adata.n_obs - result.n_obs)
    matrix = result.X.astype(np.float32, copy=True)

    totals = np.asarray(matrix.sum(axis=1)).flatten()
    matrix.data *= np.repeat(10_000 / totals, np.diff(matrix.indptr))
    np.log1p(matrix.data, out=matrix.data)

    matrix.data[result.X.data <= noisy_count] = 0
    matrix = matrix.rint().astype(np.uint8)        
    matrix.eliminate_zeros()
    print("removed noisy values", len(result.X.data) - len(matrix.data))

    result.X = matrix
    return result

def reindex(adata):
    adata.obs['donor_key'] = adata.obs['dataset_id'].astype(str) + " & " + adata.obs['donor_id'].astype(str)
    X = sp.csr_matrix(adata.X)
    new_col = gene_index.get_indexer(adata.var_names)[X.indices]  # -1 = gene not in `genes`
    keep = new_col >= 0
    indptr = np.concatenate(([0], np.cumsum(keep)))[X.indptr]
    X = sp.csr_matrix((X.data[keep], new_col[keep], indptr), shape=(adata.n_obs, len(genes)))
    ordered = ad.AnnData(X, obs=adata.obs.copy())
    ordered.var_names = genes
    return normalize_gene_expression(ordered)


# train / test / eval live side by side under the shuffled output path; leftovers are
# the sub-shard remainders each job produces, repacked into full shards at the end.
split_paths = {split: os.path.join(shuffled_output_path, f"primary_{split}") + os.sep
               for split in ("train", "test")}
eval_path = os.path.join(shuffled_output_path, "primary_eval") + os.sep
leftover_paths = {split: os.path.join(shuffled_output_path, "_leftover", split) + os.sep
                  for split in split_paths}

for path in list(split_paths.values()) + list(leftover_paths.values()) + [eval_path]:
    os.makedirs(path, exist_ok=True)

def stack(parts):
    """Concatenate parts that already share `genes` as their var axis."""
    if len(parts) == 1:
        return parts[0]
    return ad.AnnData(
        X=sp.vstack([part.X for part in parts], format="csr"),
        obs=pd.concat([part.obs for part in parts]),
        var=parts[0].var.copy(),
    )

def write_shards(data, path, prefix, leftover_path):
    """Write full `shard_size` shards; hand the remainder to `leftover_path`."""
    full = data.n_obs // shard_size
    for index in range(full):
        data[index * shard_size:(index + 1) * shard_size].copy() \
            .write_h5ad(f"{path}{prefix}{index:05d}.h5ad")

    remainder = data[full * shard_size:]
    if remainder.n_obs:
        remainder.copy().write_h5ad(f"{leftover_path}{prefix}00000.h5ad")

def lazy_shuffle(job):
    bucket_files = files[job * bucket_size:(job + 1) * bucket_size]

    data = stack([reindex(sc.read_h5ad(dataset_path + file)) for file in bucket_files])
    data = data[np.random.default_rng(job).permutation(data.n_obs)]

    is_train = data.obs['donor_key'].isin(train_donors).to_numpy()
    for split, mask in (("train", is_train), ("test", ~is_train)):
        write_shards(data[mask], split_paths[split], f"job{job}_chunk",
                     leftover_path=leftover_paths[split])


Parallel(number_of_jobs)(delayed(lazy_shuffle)(job) for job in tqdm(range(math.ceil(len(files) / bucket_size))))

def repack(split):
    leftover_path, path = leftover_paths[split], split_paths[split]
    leftovers = sorted(os.listdir(leftover_path))
    np.random.default_rng(0).shuffle(leftovers)          # don't chain adjacent buckets

    buffer, count, index = [], 0, 0
    for file in tqdm(leftovers, desc=f"repack {split}"):
        buffer.append(sc.read_h5ad(leftover_path + file))
        count += buffer[-1].n_obs

        while count >= shard_size:
            merged = stack(buffer)
            merged = merged[np.random.default_rng(index).permutation(merged.n_obs)]
            merged[:shard_size].copy().write_h5ad(f"{path}repack_chunk{index:05d}.h5ad")
            buffer, count, index = [merged[shard_size:].copy()], count - shard_size, index + 1

    if count:                                            # single ragged tail per split
        stack(buffer).copy().write_h5ad(f"{path}repack_chunk{index:05d}.h5ad")

    shutil.rmtree(leftover_path)

for split in split_paths:
    repack(split)

# eval is the first shard of the test split, moved out before test is renumbered
test_path = split_paths["test"]
shutil.move(test_path + sorted(os.listdir(test_path))[0], f"{eval_path}cxg_eval.h5ad")

for split, path in split_paths.items():
    for chunk, file in enumerate(sorted(os.listdir(path))):
        os.rename(path + file, f"{path}cxg_chunk{chunk:05d}.h5ad")
    print(split, "shards:", len(os.listdir(path)))

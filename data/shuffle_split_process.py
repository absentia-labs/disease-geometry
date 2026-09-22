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
import cellxgene_census
import pandas as pd
import gc

with cellxgene_census.open_soma(census_version="2025-11-17") as census:
    datasets = census["census_info"]["datasets"].read().concat().to_pandas()

    human_ids = (
        census["census_data"]["homo_sapiens"].obs
        .read(column_names=["dataset_id"])
        .concat()
        .to_pandas()["dataset_id"]
        .unique()
    )

human_datasets = datasets[datasets["dataset_id"].isin(human_ids)]
#human_datasets.to_pickle("study_metadata.pkl")
print(human_datasets['dataset_total_cell_count'])
print("Cells identified: ", human_datasets[human_datasets['dataset_total_cell_count'] > int(1e4)]['dataset_total_cell_count'].sum())

selected = human_datasets[human_datasets["dataset_total_cell_count"] > int(1e4)]["dataset_id"].tolist()

data_path = "/media/lleger/LaCie1/cellxgene/"

import scanpy as sc
from tqdm import tqdm
import os

saved = 0
pbar = tqdm(selected[::-1])

for dataset_id in pbar:
    output = data_path + f"{dataset_id}.h5ad"
    if os.path.exists(output):
        try: 
            if sc.read_h5ad(output, backed="r").n_obs > 0:
                print('valid')
                continue
        except (OSError, RuntimeError, ValueError): print('error')

        os.remove(output)


    cellxgene_census.download_source_h5ad(
        dataset_id=dataset_id,
        to_path=output,
        census_version="2025-11-17",
    )
    pbar.set_description(f"Downloaded {saved} cells")


import os
import h5py
import pandas as pd
from tqdm import tqdm
from anndata.experimental import read_elem

data_path = "/media/lleger/LaCie1/cellxgene/"
standard_categories = ["assay", "cell_type", "development_stage", "sex", "disease", "tissue",
                       "self_reported_ethnicity", "is_primary_data", "donor_id",
                       "observation_joinid", "suspension_type"]

expected = set(standard_categories) | {category + "_ontology_term_id" for category in standard_categories}
disease_dataset_info = []

for filename in tqdm(sorted(os.listdir(data_path))):
    with h5py.File(data_path + filename, "r") as handle:
        columns = set(handle["obs"].attrs["column-order"])
        disease = pd.Series(read_elem(handle["obs"]["disease"]))

    if disease.empty: continue
    counts = disease.value_counts().to_dict()
    if set(counts) - {"normal"}:
        disease_dataset_info.append([filename.split(".")[0], counts, columns - expected])
    
disease_dataset_info = pd.DataFrame(disease_dataset_info, columns=["dataset_id", "counts", "additional_obs"])
disease_dataset_info.to_csv("disease_datasets_additional_obs.csv")

import os
import math
import h5py
import pandas as pd
from tqdm import tqdm
from anndata.experimental import read_elem

data_path = "/media/lleger/LaCie1/cellxgene/"
output_path = "/media/lleger/LaCie1/cellxgene_metadata_shards/"
shard_size = int(1e4)
standard_categories = ["assay", "cell_type", "development_stage", "sex", "disease", "tissue",
           "is_primary_data", "donor_id", "observation_joinid", "suspension_type"]

standard_categories  = set(standard_categories) | {category + "_ontology_term_id" for category in ["cell_type", "disease", "tissue"]}
print(standard_categories)
os.makedirs(output_path, exist_ok=True)

for filename in tqdm(sorted(os.listdir(data_path))):
    dataset_id = filename.split(".")[0]

    with h5py.File(data_path + filename, "r") as handle:
        observations = pd.DataFrame({column: read_elem(handle["obs"][column]) for column in standard_categories})

    observations["dataset_id"] = dataset_id
    number_of_shards = math.ceil(len(observations) / shard_size)

    for index in range(number_of_shards):
        shard = observations.iloc[index * shard_size:(index + 1) * shard_size]
        shard.to_pickle(f"{output_path}{dataset_id}_{index:05d}.pkl")

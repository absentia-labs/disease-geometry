<!-- 
Readme structure:
- Module description
- Table Pipeline overview 4 columns [file, purpose, outputs, inputs]
- Usage (example)
- Method notes / Caveats / issues
-->

# Dataset creation

In this module, we provide the necessary scripts to generate the dataset analyzed in the paper, from downloading raw count matrices to filtering out rare labels rolling up the ontology hierarchy. We also provide the plotting script to reproduce the metadata count plots.

> `dataset_provenance.csv` provides a full metadata description of the dataset diversity with cell and donor counts per (dataset_id, disease, tissue, assay )-tuple. It contains some additional population statistics with each entry and the corresponding study DOI.

## Pipeline overview

| File | Purpose | Inputs | Outputs |
|---|---|---|---|
| `data_collection.py` | downloads cells from CellxGene platform | CellxGene Census version and minimum dataset size for filtering, default: $10^4$ |  `<output path>/<dataset_id>.h5ad` |
| `vocabulary_selection.py` | selects phenotype vocabulary and creates a coarse ontology map for ambiguous labels | metadata shards and minimum number of donors per label, default: 15 | `polygene_vocabulary.json`, `coarse_ontology_map.json` |
| `sharded_dataset_creation.py` | filters cells to the vocabulary and writes them as uniform raw count shards | downloaded datasets and shard size, default: $10^4$ cells | `<output path>/<dataset_id>_chunk<i>.h5ad` |
| `running_hvg.py` | ranks genes by residual variance in a streaming pass over the shards and pulls the Ensembl gene annotations | filtered shards and CellxGene Census version | `hvg.json`, `ensembl_to_name.json`, `ensembl_to_biotype.json` |
| `metadata_counts.py` | donor wise covariate train-test split and dataset overview plots | metadata shards and train-test split fraction, default: 0.7 | `donor_covariates.pkl`, `overview.svg`, `dataset_provenance.csv` |
| `shuffle_split_normalize.py` | reindexes the shards to the gene vocabulary, normalizes counts, lazily shuffles and splits donor wise into train, test and eval | filtered shards, `hvg.json`, `donor_covariates.pkl`, train-test split fraction, default: 0.7, shard size, default: $10^4$ cells, lazy shuffle bucket size, default: 50 shards, minimum UMI count per cell, default: 300, and noisy count threshold, default: 3 | `<shuffled output path>/primary_train/cxg_chunk<i>.h5ad`, `primary_test/cxg_chunk<i>.h5ad`, `primary_eval/cxg_eval.h5ad` |

## Usage

```bash
python data_collection.py --output-path "your-path" \
                          --output-metadata-shards-path "your-metadata-path" \
                          --shard-size 1e4 \
                          --min-dataset-size 1e4 \
                          --census-version "2025-11-17"

python vocabulary_selection.py --metadata-path "your-metadata-path" \
                               --min-donor-counts 15

python sharded_dataset_creation.py --data-path "your-path" \
                                   --output-path "your-filtered-path" \
                                   --shard-size 1e4

python running_hvg.py --output-path "your-filtered-path" \
                      --census-version "2025-11-17"

python metadata_counts.py --metadata-path "your-metadata-path" \
                          --train-test-split 0.7

python shuffle_split_normalize.py --output-path "your-filtered-path" \
                                  --shuffled-output-path "your-shuffled-path" \
                                  --donor-covariates-path "donor_covariates.pkl" \
                                  --train-test-split 0.7 \
                                  --shard-size 1e4 \
                                  --bucket-size 50 \
                                  --min_umi 300 \
                                  --noisy_genes 3
```

> `shuffle_split_normalize.py` runs after `metadata_counts.py`, since the split follows the donor assignment in `donor_covariates.pkl`, and reads the gene vocabulary from `../model/vocab/hvg.json`. The eval set is the first shard of the test split, held out of `primary_test` before its shards are renumbered.

**System requirements**: 5TB of disk space. scRNA-seq datasets size 2.2TB and downstream processing requires an additional 2.8TB (filtering + shuffling). Metadata occupies 8GB

## Metadata summary plot

<!-- 
Method notes
things like specific parameter choices
and caveats and known issues and limitations
ADD sanity check on HVG cool plot
-->
![Donor coverage per label](../assets/tissue_overview.png)

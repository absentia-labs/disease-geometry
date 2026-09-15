# Information geometry reveals the organization of human diseases in single cell foundation models

<!--
Readme structure:
1. Title + one-line summary
2. Abstract / overview (+ Figure 1)
3. Repository structure
4. Installation
5. Data
6. Model weights / checkpoints
7. Quickstart
8. Reproducing the paper
9. Citation
-->

A geometric framework that places diseases, cell types, and tissues on a unified
statistical manifold, turning categorical disease labels into continuous
pathological coordinates.

[![arXiv](https://img.shields.io/badge/arXiv-504.13044v1-b31b1b.svg)](https://arxiv.org/abs/2504.13044v1)
<!--[![journal](https://img.shields.io/badge/journal-DOI-blue)](<url>)-->
<!--[![weights](https://img.shields.io/badge/weights-HuggingFace-yellow)](<url>)-->

## Overview

![Manifold overview](assets/figure1.png)
**Overview of the theoretical and computational framework. (a) Aggregation of 1,528 publicly available single‐cell RNA-seq datasets spanning 78 million cells across 60 diseases, 616 annotated cell types, 128 tissues, 116 age groups, and 20 assay modalities. (b) Multimodal masked-denoising transformer that integrates discrete tokens for age, sex, cell identity, tissue, disease status, and assay type with gene-expression inputs to learn a unified embedding space. (c) Reconstruction of the underlying statistical manifold $M$ of cellular configurations, with local tangent spaces $T_pM$, captures perturbations around each state. (d) Extraction of ``disease direction'' vectors, mapping transitions from healthy to diseased cell states, enabling quantification and comparison of pathological trajectories. (e) Summary statistics of the diseases represented in this study**

## Repository structure

```
.
├── analysis/                                   # downstream geometric analyses
│   ├── analogies/
│   │   └── parallel_transport.py               # transport of disease vectors across the manifold
│   ├── embeddings/
│   │   ├── convergence.py                      # embedding convergence diagnostics
│   │   ├── manifold_construction.py            # statistical manifold from model embeddings
│   │   └── vector_fields.py                    # disease-direction / perturbation vector fields
│   ├── endotypes/
│   │   └── persistent_homology.py              # topological partitioning into endotypes
│   └── geodesics/
│       └── information_geometry_integrated_gradients.py   # geodesic attribution along pathological paths
├── assets/
│   └── figure1.png                             # figures used in this README
├── data/                                       # acquisition + preprocessing (see data/README.md)
│   ├── data_collection.py                      # CELLxGENE Census pull
│   ├── dataset_provenance.csv                  # source datasets and accessions
│   ├── metadata_counts.py                      # label / covariate summary statistics
│   ├── README.md
│   ├── running_hvg.py                          # streaming highly-variable-gene selection
│   ├── sharded_dataset_creation.py             # tokenized, sharded training set
│   └── vocabulary_selection.py                 # gene + metadata vocabulary construction
├── model/
│   ├── architecture/
│   │   ├── model.py                            # multimodal masked-denoising transformer
│   │   └── polygene_architecture.json          # architecture hyperparameters
│   ├── eval/
│   │   ├── accuracy_plotting.py
│   │   └── metrics.py                          # reconstruction + label-prediction metrics
│   ├── train_utils/
│   │   ├── data_collators.py                   # masking / denoising collation
│   │   ├── datasets.py
│   │   ├── sharded_trainer.py                  # trainer over sharded datasets
│   │   └── tokenizer.py                        # gene and covariate tokenization
│   ├── vocab/                                  # frozen vocabularies and ontology maps
│   │   ├── age_map.json
│   │   ├── coarse_ontology_map.json
│   │   ├── ensembl_to_biotype.json
│   │   ├── ensembl_to_name.json
│   │   ├── hvg.json
│   │   └── polygene_vocabulary.json
│   ├── configs.py                              # training / model configs
│   ├── main.py                                 # training entrypoint
│   └── train.sh                                # launch script
├── README.md
└── requirements.txt
```

## Installation

```bash
<conda env create -f environment.yml / uv sync / poetry install>
```

| | |
|---|---|
| Python | `<3.x>` |
| CUDA | `<x.y>` |
| PyTorch | `<x.y>` |

Reference hardware — what the paper was run on:

| Stage | GPU | VRAM | RAM | Disk |
|---|---|---|---|---|
| Full embedding (78M cells) | `<N× A100 80GB>` | `<x GB>` | `<x GB>` | `<x TB>` |
| Downstream analyses | `<1× GPU / CPU-only>` | `<x GB>` | `<x GB>` | `<x GB>` |
| Quickstart | none | — | `<x GB>` | `<x GB>` |

## Data

| Source | Contents | Access |
|---|---|---|
| CELLxGENE Census `<YYYY-MM-DD>` | single-cell transcriptomes | public, downloaded by `data/` |
| `<GEO / accession>` | `<perturbation / temporal cohorts>` | `<public / controlled>` |
| `<ontology + phenotype text>` | disease and cell-type descriptors | `<source>` |

We `<do not>` redistribute raw data. Run the acquisition pipeline:

```bash
cd data && <runner command>
```

Preprocessing details, parameters, and dropped-label caveats: [`data/README.md`](data/README.md).
Expected artifact: `processed/hvg.h5ad` — raw counts in `<layer>`, `.obs` carrying
`donor_id`, `cell_type_ontology_term_id`, `tissue`, `disease`.

Restricted sources `<X>` require `<DUA / dbGaP accession>`; scripts expect them at `<path>`.

## Model weights

| Artifact | Size | SHA256 | Link |
|---|---|---|---|
| Manifold encoder (ours) | `<x GB>` | `<hash>` | `<HF / Zenodo>` |
| `<Base foundation model>` `<version>` | `<x GB>` | `<hash>` | `<upstream url>` |

```bash
<download command>
```

`<Base model>` is third-party — see `<upstream license>`. We release only the
`<adapter / projection head / full fine-tune>` on top of it.

## Quickstart

Embeds a bundled demo subset (`<N>` cells, `<x MB>`) and writes pathological
coordinates. CPU-only, `<~x minutes>`.

```bash
<download demo + weights command>
python scripts/embed.py --input examples/demo.h5ad \
                        --checkpoint checkpoints/<name>.pt \
                        --output demo_coords.h5ad
```

```python
import anndata as ad
adata = ad.read_h5ad("demo_coords.h5ad")
adata.obsm["X_manifold"]        # pathological coordinates
adata.obs["endotype"]           # assigned endotype
```

Walkthrough with plots: [`notebooks/00_quickstart.ipynb`](notebooks/00_quickstart.ipynb).

## Reproducing the paper

Intermediate outputs are provided at `<link>` — download them to skip the
expensive stages and run any notebook directly.

| Figure | Notebook / script | Needs | Runtime |
|---|---|---|---|
| Fig. 1 | `notebooks/01_manifold_overview.ipynb` | embeddings | `<x min>` |
| Fig. 2 | `notebooks/02_disease_organization.ipynb` | embeddings | `<x min>` |
| Fig. 3 | `notebooks/03_endotypes.ipynb` | embeddings | `<x min>` |
| Fig. 4 | `notebooks/04_geodesics.ipynb` | embeddings + staging labels | `<x min>` |
| Fig. 5 | `notebooks/05_perturbation_fields.ipynb` | embeddings + perturbation data | `<x min>` |
| Supp. `<n>` | `<path>` | `<...>` | `<...>` |

Training from scratch (`<x GPU-hours>` on `<hardware>`):

```bash
python scripts/train.py --config configs/paper/<name>.yaml
```

## Citation

```bibtex
@article{<key>,
  title   = {<title>},
  author  = {<authors>},
  journal = {<journal>},
  year    = {<year>},
  doi     = {<doi>}
}
```
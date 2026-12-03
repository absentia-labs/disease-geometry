# Information geometry reveals the organization of human disease

A geometric and topological framework that places diseases, cell types, and tissues on the statistical manifold induced by single-cell foundation model, turning categorical disease annotations into continuous pathological coordinates.

## Table of contents

1. [Overview](#overview)
2. [Repository structure](#repository-structure)
3. [Installation](#installation)
4. [Data](#data)
5. [Model weights and checkpoints](#model-weights-and-checkpoints)
6. [Quickstart: loading checkpoints and embedding cells](#quickstart-loading-checkpoints-and-embedding-cells)
7. [Reproducing the paper](#reproducing-the-paper)
8. [Known path caveats](#known-path-caveats)
9. [Citation](#citation)
10. [License](#license)

## Overview

![Manifold overview](assets/figure1.png)

**Overview of the theoretical and computational framework.** **(a)** Aggregation of 1,092 publicly available single-cell RNA-seq datasets from CELLxGENE Census (`2025-11-17`) spanning 78 million filtered primary cells (from 98 million raw cells) across 60 diseases, 613 annotated cell types, 128 tissues, 116 age groups, and 20 assay modalities. **(b)** Multimodal masked-denoising Transformer (`Polygene`) that integrates discrete tokens for age, sex, cell identity, tissue, disease status, and assay type with binned gene-expression tokens during training; at inference all metadata tokens are masked so embeddings are computed from gene expression alone. **(c)** Reconstruction of the statistical manifold $\mathcal{M}$ of predicted disease distributions equipped with the Fisher--Rao metric and local tangent spaces $T_p\mathcal{M}$. **(d)** Extraction and parallel transport of disease vectors and Fisher--Rao geodesics mapping transitions between healthy and pathological cellular states. **(e)** Summary statistics of the diseases and tissues represented in the corpus.

## Repository structure

The repository separates **data acquisition and preprocessing** (`data/`), **model architecture and training** (`model/`), and **embedding-space geometric and topological analyses** (`analysis/`):

| Directory / file | Role | Description |
|---|---|---|
| `data/` | Data pipeline | CELLxGENE Census download, 15-donor vocabulary filtering, ontology roll-up, streaming Seurat v3 HVG ranking, donor-wise 70/30 covariate split, and CPTT normalization (see [`data/README.md`](data/README.md)) |
| `data/dataset_provenance.csv` | Dataset metadata | Per-dataset provenance table (**Supplementary Data 1**: 852 `(dataset_id, disease, general_tissue, assay)` entries across 342 surviving CELLxGENE `dataset_id`s and 189 collection DOIs, with cell/donor counts, age/sex summary, and train/test donor split) |
| `model/` | Model training & eval | `Polygene` and curvature-regularized DistilBERT encoder architectures (`unit_sphere_constraint`, tied prediction head), `GeneTokenizer`, sharded trainer, and evaluation metrics |
| `analysis/embeddings/` | Manifold & fields | Extraction of masked disease-token embeddings, Fisher--Rao manifold construction, convergence diagnostics (`CKA` and `MkNN`), and vector-field analyses |
| `analysis/endotypes/` | Persistent homology | Vietoris--Rips $H_0$ persistent homology, persistent entropy, Colless merge-tree imbalance, and bootstrap endotype stability |
| `analysis/analogies/` | Parallel transport | Disease-vector extraction and Levi--Civita parallel transport across cell types |
| `analysis/geodesics/` | Geodesics & IGIG | Fisher--Rao geodesic optimization, progression-label extraction across staged cohorts, and Information Geometry Integrated Gradients (`IGIG`) |
| `analysis/progression/` | LuCA stage evaluation | CELLxGENE overlap verification, donor-wise split lookup, cell-neighborhood $R^2$, and leave-one-donor-out / leave-one-study-out / held-out-donor stage ordering on the LuCA LUAD atlas |

```
.
├── analysis/
│   ├── analogies/
│   │   └── parallel_transport.py
│   ├── embeddings/
│   │   ├── convergence.py
│   │   ├── manifold_construction.py
│   │   ├── manifold_construction_curvature.py
│   │   └── vector_fields.py
│   ├── endotypes/
│   │   └── persistent_homology.py
│   ├── geodesics/
│   │   ├── collect_progression_labels.py
│   │   └── information_geometry_integrated_gradients.py
│   └── progression/
│       ├── 00_census_overlap.py
│       ├── 01_assemble_luca.py
│       ├── 02_aggregate_donors.py
│       ├── 03_cell_level_r2.py
│       ├── 04_donor_level_stage_ordering.py
│       ├── 05_luca_covariate_tables.py
│       ├── 06_make_supplement_tex.py
│       ├── 07_train_test_status.py
│       ├── 08_heldout_donor_stage_ordering.py
│       └── results/
├── assets/
│   ├── figure1.png
│   └── tissue_overview.png
├── data/
│   ├── README.md
│   ├── data_collection.py
│   ├── dataset_provenance.csv
│   ├── datasets_additional_obs.csv
│   ├── metadata_counts.py
│   ├── running_hvg.py
│   ├── sharded_dataset_creation.py
│   ├── shuffle_split_normalize.py
│   └── vocabulary_selection.py
├── model/
│   ├── architecture/
│   │   ├── curvature.json
│   │   ├── curvature.py
│   │   ├── curvature2.py
│   │   ├── model.py
│   │   └── polygene.json
│   ├── eval/
│   │   ├── accuracy_plotting.py
│   │   └── metrics.py
│   ├── train_utils/
│   │   ├── data_collators.py
│   │   ├── datasets.py
│   │   ├── sharded_trainer.py
│   │   ├── tokenizer.py
│   │   └── vectorized_tokenizer.py
│   ├── vocab/
│   │   ├── age_map.json
│   │   ├── coarse_ontology_map.json
│   │   ├── ensembl_to_biotype.json
│   │   ├── ensembl_to_name.json
│   │   ├── hvg.json
│   │   └── polygene_vocabulary.json
│   ├── config.py
│   ├── main.py
│   ├── train.sh
│   ├── train-curvature.sh
│   └── train-curvature2.sh
├── LICENSE
├── README.md
└── requirements.txt
```

## Installation

Create a Python `3.10` environment and install the pinned dependencies from `requirements.txt`. Ensure the parent directory of `disease_geometry` is on `PYTHONPATH` (or install in editable mode) so `disease_geometry.*` imports resolve cleanly:

```bash
conda create -n disease-geometry python=3.10 -y
conda activate disease-geometry
pip install -r requirements.txt
export PYTHONPATH="$(cd .. && pwd):${PYTHONPATH}"
```

| Requirement | Tested version |
|---|---|
| Python | `3.10` |
| PyTorch | `2.4.1` (CUDA 12.x for FlashAttention-2 training; CPU/MPS supported for small-scale inference) |
| Transformers / Accelerate | `4.44.2` / `0.34.2` |
| AnnData / Scanpy | `0.10.9` / `1.9.1` |

Reference hardware used for the paper:

| Stage | GPU | Disk / RAM notes |
|---|---|---|
| Corpus preprocessing (98M raw -> 78M filtered cells) | CPU-only | ~5 TB disk (2.2 TB raw shards + 2.8 TB filtered/shuffled shards), 64+ GB RAM |
| Full training & corpus embedding | 1--4x NVIDIA A100 / H100 (bf16 + FlashAttention-2) | Reads sharded `.h5ad` chunks (`10,000` cells/shard) |
| Downstream manifold & LuCA progression analyses | 1x GPU (16--24 GB VRAM) or CPU-only on precomputed embeddings | <32 GB RAM |

## Data

| Source | Contents | Access |
|---|---|---|
| CELLxGENE Census (`2025-11-17`) | Primary human scRNA-seq count matrices (1,092 datasets queried; 342 surviving `dataset_id`s across 189 collection DOIs contributing 78M cells across 11,478 donors after 15-donor label filter) | Public via `cellxgene-census`; downloaded and normalized by [`data/`](data/README.md) |
| Lung Cancer Atlas (`LuCA`, Salcher et al.) | Stage-annotated LUAD single-cell cohort (76,472 stage-annotated LUAD cells across 150 staged donors / 151 total LUAD donors, 10 studies) | Public on CELLxGENE (`1e6a6ef9-7ec9-4c90-bbfb-2ad3c3165fd1` / `232f6a5a-a04c-4758-a6e8-88ab2e3a6e69`) and Hugging Face ([`Louis-Alexandre/LUAD_analysis`](https://huggingface.co/datasets/Louis-Alexandre/LUAD_analysis)); processed by `analysis/progression/` |
| Glioblastoma drug screen (`GSE148842`, Zhao et al.) | Perturbed human glioblastoma acute slice scRNA-seq (etoposide, panobinostat, and vehicle controls) | Public on NCBI GEO (`GSE148842`) |

We do not redistribute the full 78M-cell training shards because CELLxGENE Census is publicly accessible. Full step-by-step commands to download, filter, compute streaming HVGs, split by donor, and normalize shards are documented in [`data/README.md`](data/README.md). Per-dataset provenance and train/test donor counts are provided in [`data/dataset_provenance.csv`](data/dataset_provenance.csv) (**Supplementary Data 1**).

## Model weights and checkpoints

Pretrained weights, tokenizers (`tokenizer.pkl`), and test-set/LuCA embeddings used in the paper are hosted publicly on Hugging Face under [`https://huggingface.co/Louis-Alexandre`](https://huggingface.co/Louis-Alexandre) (see **Supplementary Table 12** in the Supplement for the exact figure-by-figure model and checkpoint provenance table):

| Artifact | Parameters | Hugging Face repository | Notes |
|---|---|---|---|
| `Polygene` (`polygene_large`, filtered corpus) | 17.4M total (2.8M encoder, `d=240`, 6 layers, 6 heads) | [`Louis-Alexandre/polygene_large`](https://huggingface.co/Louis-Alexandre/polygene_large) | Trained on 78M-cell $\ge 15$-donor filtered 60-disease corpus (`checkpoint-1700000`; Fig. 2a--c, Supp. Fig. A.2) |
| `Curvature` (`curvature_large`, filtered corpus) | 17.4M total (`d=240`, 6 layers, 6 heads) | [`Louis-Alexandre/curvature_large`](https://huggingface.co/Louis-Alexandre/curvature_large) | Unit-sphere `[CLS]` decoder variant on 78M-cell filtered corpus (`checkpoint-1700000`; Fig. 6c--f, Supp. Fig. A.4) |
| `Polygene` (pre-filter 71-disease embeddings) | 17.4M total (`d=240`, 6 layers, 6 heads) | [`Louis-Alexandre/LUAD_analysis`](https://huggingface.co/datasets/Louis-Alexandre/LUAD_analysis) | Precomputed LuCA stage-ordering (`checkpoint-600000`) & trajectory/sensitivity (`checkpoint-1500000`) embeddings |

Download checkpoints using `huggingface_hub`:

```bash
huggingface-cli download Louis-Alexandre/polygene_large --local-dir ./weights/polygene_large
huggingface-cli download Louis-Alexandre/curvature_large --local-dir ./weights/curvature_large
```

## Quickstart: loading checkpoints and embedding cells

At inference, all six metadata token positions (`disease`, `tissue`, `cell_type`, `sex`, `development_stage`, `assay`) are replaced by the `[MASK]` token so the disease embedding $z \in S^{d-1}$ is computed from gene expression alone:

```python
import torch
import anndata as ad
from disease_geometry.model.architecture.model import load_trained_model
from disease_geometry.model.train_utils.data_collators import collate_fn_wrapper

model, tokenizer = load_trained_model("./weights/polygene_large/", checkpoint_n=-1, device="cuda:0")
collate = collate_fn_wrapper(tokenizer)

adata = ad.read_h5ad("sample_cells.h5ad")
disease_idx = tokenizer.phenotype_types.index("disease")
mask_id = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)
n_pheno = len(tokenizer.phenotype_types)

inputs = []
for i in range(adata.n_obs):
    input_ids, token_type_ids, _ = tokenizer(adata[i])
    input_ids[:n_pheno] = mask_id  # mask all metadata tokens at inference
    inputs.append({
        "input_ids": input_ids,
        "token_type_ids": token_type_ids,
        "attention_mask": torch.ones_like(input_ids),
    })

batch = {k: v.to(model.device) for k, v in collate(inputs).items()}
with torch.inference_mode():
    out = model(**batch)
    z_disease = out.hidden_states[:, disease_idx]  # unit-norm embeddings on S^{d-1}
```

## Reproducing the paper

| Figure / Table | Script / module | Inputs needed |
|---|---|---|
| Fig. 1e, Supp. Fig. A.1 & `dataset_provenance.csv` | `data/metadata_counts.py` | Metadata shards & `polygene_vocabulary.json` |
| Fig. 2a--c & Supp. Fig. A.2 (landscape & tissue-stratified F1) | `analysis/embeddings/manifold_construction.py`, `model/eval/metrics.py`, `model/eval/accuracy_plotting.py` | Test-split shards + `polygene_large` checkpoint |
| Fig. 2d & Supp. Fig. A.3 (`CKA` & `MkNN` convergence) | `analysis/embeddings/convergence.py` | Reference + ablation checkpoints |
| Fig. 3 (persistent homology endotypes) | `analysis/endotypes/persistent_homology.py` | Sampled disease embeddings ($n = 10,000$ cells/disease) |
| Fig. 4 (disease vectors & parallel transport) | `analysis/analogies/parallel_transport.py` | Lung cancer & normal cell-type embeddings + `polygene_large` |
| Fig. 5 (Fisher--Rao fields, spectral entropy, log-volume) | `analysis/embeddings/vector_fields.py` | Lung cancer embeddings + readout matrix $W/\tau$ |
| Fig. 6a--f, Supp. Figs. A.4--A.7 & Supp. Tables 1--3 | `analysis/geodesics/information_geometry_integrated_gradients.py`, `analysis/geodesics/collect_progression_labels.py`, `analysis/progression/03_cell_level_r2.py` | Staged cohort / LuCA embeddings + `polygene_large` |
| Supp. Tables 4--11 (LuCA overlap, covariates & donor-level ordering) | `analysis/progression/00_census_overlap.py` through `08_heldout_donor_stage_ordering.py` | LuCA `.h5ad`, `data/donor_covariates.pkl`, precomputed embeddings (outputs cached in `analysis/progression/results/`) |
| Supp. Tables 12--13 (per-figure checkpoint provenance & parallel-transport summary with/without LCLC) | `analysis/analogies/parallel_transport.py` & [#model-weights-and-checkpoints](#model-weights-and-checkpoints) | Lung cancer embeddings & model checkpoints |

To retrain `Polygene` from scratch on normalized CELLxGENE shards, edit the local data and output paths in `model/train.sh` and launch from `model/`:

```bash
cd model && bash train.sh
```

## Known path caveats

- Several scripts in `analysis/` and `model/train.sh` still reference absolute filesystem paths on the authors' workstations (e.g., `/home/lleger/Documents/...` or `/media/rohola/ssd_storage/...`) for the 5,517 training shards, sorted test shards, and local checkpoint directories; edit those path variables at the top of each script to point to your local download directory.
- Legacy evaluation helpers in `model/eval/metrics.py` contain `erelab.polygene.*` imports from the original Polygene package; use `disease_geometry.model.*` (as in `analysis/embeddings/manifold_construction.py` and the quickstart above) when running from this repository.

## Citation

```bibtex
@article{khodaee2026information,
  title   = {Information Geometry Reveals the Organization of Human Disease},
  author  = {Khodaee, Farhan and Leger, Louis-Alexandre and Zandie, Rohola and Edelman, Elazer R.},
  year    = {2026}
}
```

## License

This project is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.

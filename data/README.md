<!-- 
Readme structure:
- Module description
- Table Pipeline overview 4 columns [file, purpose, outputs, inputs]
- Usage (example)
- Method notes / Caveats / issues
-->

# Dataset creation

In this module, we provide the necessary scripts to generate the dataset included in the paper, from downloading raw count matrices from CellxGene to filtering out rare labels rolling up the ontology hierarchy. We also provide the plotting script to reproduce the metadata count plots from the paper.

## Pipeline overview

| File | Purpose | Inputs | Outputs |
|---|---|---|---|
| `01_download.py` | Pull matching cells from Census | `configs/query.yaml` | `raw/census_<v>.h5ad` |
| `02_filter_donors.py` | Drop labels under donor threshold | `raw/census_<v>.h5ad` | `interim/filtered.h5ad`, `logs/label_summary.csv` |
| `03_rollup_ontology.py` | Collapse cell types to target granularity | `interim/filtered.h5ad`, `<ontology source>` | `interim/rolled.h5ad`, `logs/rollup_map.csv` |
| `04_hvg_seurat_v3.py` | Batch-aware HVG selection | `interim/rolled.h5ad` | `processed/hvg.h5ad` |

## Usage

```bash
# full pipeline — defaults reproduce the paper
<runner command>

# single stage
python 02_filter_donors.py --input raw/census_<v>.h5ad \
                           --min-donors <N> \
                           --output interim/filtered.h5ad
```

**System requirements**:

## Method notes

<!-- 
things like specific parameter choices
and caveats and known issues and limitations
-->
![Donor coverage per label](assets/donor_coverage.png)

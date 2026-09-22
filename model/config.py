"""
Parses user arguments into a config class.
"""

import os
import argparse
from dataclasses import dataclass
from braceexpand import braceexpand

@dataclass
class Config:

    # data or system parameters
    seed:int
    output_dir: str
    vocab_path: str
    donor_covariates_path: str

    shard_size: int
    data_paths: list[str]

    gene_biotype: str
    included_phenotypes: list[str]
    gene_expression_bins: list[float]
    num_top_genes_included: int

    max_sequence_length: int

    # model parameters and options
    dim: int
    n_layers: int
    sparse: bool # sparse autoencoding or fixed genes and ordering
    tied: bool # tied classification head and vocabulary matrix
    unit_sphere_constraint: bool # embeddings mapped onto hypersphere

    # training dynamics
    train_test_split: float
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float

    gene_mask_probability: float
    phenotype_mask_probability: float

    eval_steps: int # number of steps before doing an eval
    checkpoint_steps: int
    max_num_checkpoints: int

    best_metric: str
    use_flash_attn: bool
    dataloader_num_workers: int

    def __post_init__(self):
        self.data_paths = [path for paths in self.data_paths for path in braceexpand(paths)] # ability to cxg_chunk{0..2502}.h5ad


def parse_args(args: list[str] = None) -> Config:
    """
    Get command line arguments.

    Optional arguments to `parse_args`:
        args: If specified, will parse these `args`. Otherwise, defaults to `sys.argv`.
    """
    parser = argparse.ArgumentParser(description="arguments for training a transcriptomic language model")

    # data or system parameters
    parser.add_argument("--seed", type=int, help="seed to set all random generators to", default=42)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--vocab_path", type=str, default="disease_geometry/model/vocab/", help="path vocabulary helper JSON files")
    parser.add_argument("--donor_covariates_file_path", type=str, required=True, help="Path to the donor covariates produced by the metadata counts, used for the train/test donor split.")

    parser.add_argument("--shard_size", default=10000, type=int, help="The number of observations in each AnnData shard.")
    parser.add_argument("--data_paths", nargs="+", type=str, required=True, help="One or more (possibly `braceexpand`-able) paths to h5ad file(s).")

    parser.add_argument("--gene_biotype", type=str, default="protein_coding", help="The gene biotype to restrict the vocabulary to.")
    parser.add_argument("--included_phenotypes", nargs="*", type=str, help="The phenotypes to include in the model input from the anndata")
    parser.add_argument("--gene_expression_bins", nargs="+", type=float,
                        help="Provided `n` edges, will partition the gene expression values into `n + 1` bins, these edges are shared across all genes.",
                        default=[0.5, 1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--num_top_genes_included", type=int, default=int(1e5), help="The number of highest variable genes to use.")

    parser.add_argument("--max_sequence_length", type=int, default=2000, help="The maximum sequence length for the transformer.")

    # model parameters and options
    parser.add_argument("--dim", type=int, help="the hidden dimension of the transformer", default=42)
    parser.add_argument("--n_layers", type=int, help="the number of transformer layers", default=42)

    parser.add_argument("--sparse", action="store_true", help="drop 0 expression genes or always have top max length highly variable genes in order")
    parser.add_argument("--tied", action="store_true", help="tied embeddings and prediction head")
    parser.add_argument("--unit_sphere_constraint", action="store_true", help="map embeddings onto the unit hypersphere")

    # Neural Collapse Parameters
    #parser.add_argument("--monitor_collapse", action="store_true")

    # training dynamics
    parser.add_argument("--train_test_split", type=float, default=0.7, help="The fraction of donors assigned to the train split.")
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--weight_decay", type=float, required=True)
    parser.add_argument("--warmup_ratio", default=0.0, type=float)

    parser.add_argument("--gene_mask_probability", type=float, required=True, help="The probability a gene token will be masked.")
    parser.add_argument("--phenotype_mask_probability", type=float, required=True, help="The probability a phenotype token will be masked.")

    parser.add_argument("--eval_steps", type=int, required=True)
    parser.add_argument("--checkpoint_steps", type=int, required=True)
    parser.add_argument("--max_num_checkpoints", type=int, default=500, help="number of check points to save before overwriting oldest one")

    parser.add_argument("--best_metric", type=str, default="overall_f1", help="best metric to choose final model")
    parser.add_argument("--use_flash_attn", action="store_true", help="Whether to use Flash Attention 2. If true, also expects `fp16`.")
    parser.add_argument("--dataloader_num_workers", default=4, type=int)

    args = parser.parse_args(args)
    return Config(**vars(args))

import torch, transformers
def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    transformers.set_seed(seed)
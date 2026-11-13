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

    shard_size: int
    eval_data_path: list[str]
    train_data_path: list[str]

    gene_biotype: str
    included_phenotypes: list[str]
    gene_expression_bins: list[float]
    num_top_genes_included: int
    coarse_age: bool # to include if we want to predict a coarsified age phenotype with 5 year bins

    max_sequence_length: int

    # model parameters and options
    architecture: str # polygene or curvature
    model_config: str # path to json config
    dim: int
    n_layers: int
    head_hidden_layers: int # hidden layers in the curvature gene and phenotype decoders
    num_sampled_genes: int # curvature training targets: this many expressed and this many unexpressed genes per cell
    num_reconstruction_genes: int # curvature inference targets: the first genes of the vocabulary

    sparse: bool # sparse autoencoding or fixed genes and ordering
    tied: bool # tied classification head and vocabulary matrix
    unit_sphere_constraint: bool # embeddings mapped onto hypersphere
    head_dropout: float # curvature_uncertainty decoder dropout
    uncertainty_weight: float # curvature_uncertainty weight of the perturbation loss
    perturbation_angle: float # curvature_uncertainty maximum rotation of z
    temperature_range: list[float] # curvature_uncertainty target temperature at angle 0 and at the maximum angle

    # training dynamics
    epochs: float
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_steps: int
 
    #gene_mask_probability: float
    #phenotype_mask_probability: float

    eval_steps: int # number of steps before doing an eval
    checkpoint_steps: int
    max_num_checkpoints: int

    best_metric: str
    use_flash_attn: bool
    dataloader_num_workers: int

    def __post_init__(self):
        self.model_config = self.model_config or f"disease_geometry/model/architecture/{self.architecture}.json"
        self.train_data_path = [path for paths in self.train_data_path for path in braceexpand(paths)] # ability to cxg_chunk{0..2502}.h5ad
        self.eval_data_path = [path for paths in self.eval_data_path for path in braceexpand(paths)] # ability to cxg_chunk{0..2502}.h5ad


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

    parser.add_argument("--shard_size", default=10000, type=int, help="The number of observations in each AnnData shard.")
    parser.add_argument("--train_data_path", nargs="+", type=str, required=True, help="One or more (possibly `braceexpand`-able) paths to h5ad file(s).")
    parser.add_argument("--eval_data_path", nargs="+", type=str, required=True, help="One or more (possibly `braceexpand`-able) paths to h5ad file(s).")

    parser.add_argument("--gene_biotype", type=str, default="protein_coding", help="The gene biotype to restrict the vocabulary to.")
    parser.add_argument("--included_phenotypes", nargs="*", type=str, help="The phenotypes to include in the model input from the anndata")
    parser.add_argument("--gene_expression_bins", nargs="+", type=float,
                        help="Provided `n` edges, will partition the gene expression values into `n + 1` bins, these edges are shared across all genes.",
                        default=[0, 1, 2, 3, 4, 5, 6])
    parser.add_argument("--num_top_genes_included", type=int, default=int(1e5), help="The number of highest variable genes to use.")
    parser.add_argument("--coarse_age", action="store_true", help="coarsify development stage to 5 year bins")

    parser.add_argument("--max_sequence_length", type=int, default=2000, help="The maximum sequence length for the transformer.")

    # model parameters and options
    parser.add_argument("--architecture", type=str, choices=["polygene", "curvature", "curvature_uncertainty"], default="polygene", help="tied unit sphere head or curvature decoders")
    parser.add_argument("--model_config", type=str, help="path to model_config, defaults to architecture/{architecture}.json", default=None)
    parser.add_argument("--dim", type=int, help="the hidden dimension of the transformer", default=240)
    parser.add_argument("--n_layers", type=int, help="the number of transformer layers", default=42)
    parser.add_argument("--head_hidden_layers", type=int, help="the number of hidden layers in the curvature decoders", default=0)
    parser.add_argument("--num_sampled_genes", type=int, help="curvature training: expressed and unexpressed genes decoded per cell", default=500)
    parser.add_argument("--num_reconstruction_genes", type=int, help="curvature inference: first genes of the vocabulary decoded", default=1000)

    parser.add_argument("--sparse", action="store_true", help="drop 0 expression genes or always have top max length highly variable genes in order")
    parser.add_argument("--tied", action="store_true", help="tied embeddings and prediction head")
    parser.add_argument("--unit_sphere_constraint", action="store_true", help="map embeddings onto the unit hypersphere")
    parser.add_argument("--head_dropout", type=float, default=0.0, help="curvature_uncertainty: dropout in the decoders")
    parser.add_argument("--uncertainty_weight", type=float, default=0.0, help="curvature_uncertainty: weight of the perturbation loss, 0 disables it")
    parser.add_argument("--perturbation_angle", type=float, default=1.5707963, help="curvature_uncertainty: maximum rotation of z in radians")
    parser.add_argument("--temperature_range", nargs=2, type=float, default=[0.05, 20.0], help="curvature_uncertainty: target temperature at angle 0 and at the maximum angle")

    # Neural Collapse Parameters
    #parser.add_argument("--monitor_collapse", action="store_true")

    # training dynamics
    parser.add_argument("--epochs", type=float, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--weight_decay", type=float, required=True)
    parser.add_argument("--warmup_steps", default=2000, type=int)

    # unused for now because random probability for every batch
    #parser.add_argument("--gene_mask_probability", type=float, required=True, help="The probability a gene token will be masked.")
    #parser.add_argument("--phenotype_mask_probability", type=float, required=True, help="The probability a phenotype token will be masked.")

    parser.add_argument("--eval_steps", type=int, required=True)
    parser.add_argument("--checkpoint_steps", type=int, required=True)
    parser.add_argument("--max_num_checkpoints", type=int, default=500, help="number of check points to save before overwriting oldest one")

    parser.add_argument("--best_metric", type=str, default="Overall_test_donor_F1", help="best metric to choose final model")
    parser.add_argument("--use_flash_attn", action="store_true", help="Whether to use Flash Attention 2. If true, also expects `fp16`.")
    parser.add_argument("--dataloader_num_workers", default=4, type=int)

    args = parser.parse_args(args)
    return Config(**vars(args))

import torch, transformers
def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    transformers.set_seed(seed)
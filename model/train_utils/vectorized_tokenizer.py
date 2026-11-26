"""
Tokenizes a whole AnnData shard at once with array operations, giving the same tokens as GeneTokenizer cell by cell.
Expects genes already ordered as the tokenizer's vocabulary, as GeneTokenizer does; handles both sparse and dense (config.sparse) sequences.
"""
import numpy as np
import scipy.sparse
import torch
from anndata import AnnData
from torch.utils.data import Dataset

from .tokenizer import GeneTokenizer


class TokenizedShard(Dataset):
    """
    Tokens of every cell in a shard: a fixed prefix ([cls] and the phenotypes) and a slice of the shared gene token arrays.
    Indexing returns the same dictionary as tokenizing the cell with GeneTokenizer.
    """
    def __init__(self, prefix_ids: np.ndarray, prefix_types: np.ndarray, gene_ids: np.ndarray, gene_types: np.ndarray, starts: np.ndarray, ends: np.ndarray):
        self.prefix_ids, self.prefix_types = prefix_ids, prefix_types
        self.gene_ids, self.gene_types = gene_ids, gene_types
        self.starts, self.ends = starts, ends

    def __len__(self):
        return len(self.starts)

    @property
    def lengths(self) -> np.ndarray:
        return self.prefix_ids.shape[1] + self.ends - self.starts

    def __getitem__(self, index):
        start, end = self.starts[index], self.ends[index]
        input_ids = torch.from_numpy(np.concatenate([self.prefix_ids[index], self.gene_ids[start:end]]).astype(np.int64))
        token_type_ids = torch.from_numpy(np.concatenate([self.prefix_types, self.gene_types[start:end]]).astype(np.int64))
        return {"input_ids": input_ids, "token_type_ids": token_type_ids, "attention_mask": torch.ones_like(input_ids)}


def phenotype_token_ids(tokenizer: GeneTokenizer, adata: AnnData) -> np.ndarray:
    """ (cells, phenotypes) token ids: first label of comorbid annotations, unknown or missing labels masked, ages coarsened when configured """
    mask_id = tokenizer.token_to_id_map[tokenizer.mask_token]
    columns = []
    for phenotype in tokenizer.phenotype_types:
        if phenotype not in adata.obs.columns:
            columns.append(np.full(adata.n_obs, mask_id, dtype=np.int64))
            continue
        values = adata.obs[phenotype].astype(str).to_numpy()
        unique_values, inverse = np.unique(values, return_inverse=True)
        labels = [value.split(" || ")[0] for value in unique_values]
        tokens = [tokenizer.mask_token if label == "unknown" else label for label in labels]
        if phenotype == "development_stage" and tokenizer.config.coarse_age:
            tokens = [tokenizer.coarsify_age(token) for token in tokens]
        columns.append(np.asarray(tokenizer.convert_tokens_to_ids(tokens), dtype=np.int64)[inverse])
    return np.stack(columns, axis=1)


def tokenize_shard(tokenizer: GeneTokenizer, adata: AnnData) -> TokenizedShard:
    """ Same tokens as [tokenizer(adata[index]) for index in range(adata.n_obs)], computed for the whole shard at once """
    phenotype_ids = phenotype_token_ids(tokenizer, adata)
    phenotype_types = 1 + np.arange(len(tokenizer.phenotype_types))
    if tokenizer.cls_token:
        prefix_ids = np.concatenate([np.full((adata.n_obs, 1), tokenizer.token_to_id_map[tokenizer.cls_token]), phenotype_ids], axis=1)
        prefix_types = np.concatenate([[0], phenotype_types])
    else:
        prefix_ids, prefix_types = phenotype_ids, phenotype_types

    expression = scipy.sparse.csr_matrix(adata.X)[:, :tokenizer.config.num_top_genes_included]
    if tokenizer.config.sparse: data, indices, indptr = expression.data, expression.indices, expression.indptr
    else:
        dense = expression[:, :max(tokenizer.config.max_sequence_length - prefix_ids.shape[1], 0)].toarray()
        data, indices, indptr = dense.ravel(), np.tile(np.arange(dense.shape[1]), dense.shape[0]), dense.shape[1] * np.arange(dense.shape[0] + 1)

    bins = tokenizer.config.gene_expression_bins
    expression_bins = np.clip(np.digitize(data, bins, right=False) - 1, 0, len(bins) - 1)
    gene_ids = (tokenizer.token_to_id_map["bin_0"] + expression_bins).astype(np.int32)
    gene_types = (tokenizer.gene_token_type_offset + indices).astype(np.int32)

    starts = indptr[:-1]
    ends = np.minimum(indptr[1:], starts + max(tokenizer.config.max_sequence_length - prefix_ids.shape[1], 0))
    return TokenizedShard(prefix_ids, prefix_types, gene_ids, gene_types, starts, ends)

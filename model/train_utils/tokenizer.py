import json
import torch
import torch.nn.functional as F
import numpy as np
import scipy.sparse
from disease_geometry.model.config import Config

def _prepend_bin(arr):
    """
    Prepends 'bin_' to every element of a numpy array.
    E.g. [1, 1, 2, 3] -> ['bin_1', 'bin_1', 'bin_2', 'bin_3']
    """
    return np.char.add("bin_", arr.astype(str))

class GeneTokenizer:
    """ Tokenizer for individual AnnData cells. """
    def __init__(self, config: Config):
        """
        Initializes the vocabulary. This includes:
            - special tokens (currently 4)
            - phenotype tokens, loaded from config.vocab_path
            - binned expression tokens (currently `len(config.bin_edges)`)
        """
        self.config = config

        self.phenotype_vocabulary = json.load(open(config.vocab_path + "polygene_vocabulary.json"))
        self.coarse_ontology_map = json.load(open(config.vocab_path + "coarse_ontology_map.json"))
        self.age_map = json.load(open(config.vocab_path + "age_map.json"))
        self.hvg = list(json.load(open(config.vocab_path + "hvg.json")).keys()) #self.gene_type_id_map
        self.biotype = json.load(open(config.vocab_path + "ensembl_to_biotype.json")) #self.gene_type_id_map

        if self.config.gene_biotype: self.hvg = [ensembl for ensembl in self.hvg if self.biotype.get(ensembl, "unknown") == self.config.gene_biotype] 

        self.flattened_tokens = ["[mask]", "[pad]"]  # special tokens
        self.mask_token, self.pad_token = self.flattened_tokens
        self.cls_token = "[cls]" if self.config.architecture.startswith("curvature") else None
        if self.cls_token: self.flattened_tokens.append(self.cls_token)

        self.age_bins = np.linspace(0, 100, num=21, dtype=int) #TODO: make modulable
        if self.config.coarse_age:
            # a bit clunky -- needs better unknown handling
            self.phenotype_vocabulary['development_stage'] = [self.coarsify_age(label) for label in self.phenotype_vocabulary['development_stage'] if self.coarsify_age(label) != self.mask_token] 


        # sort for consistency, so that all tokenizers initialized on identical vocab have the same `token_to_id_map`

        self.phenotype_types = sorted([phenotype for phenotype in self.config.included_phenotypes if phenotype in self.phenotype_vocabulary])
        for phenotype_type in self.phenotype_types:
            self.flattened_tokens.extend(self.phenotype_vocabulary[phenotype_type])

        # For clarity, the gene expression tokens will be: 'bin_0', 'bin_1', 'bin_2', ..., 'bin_n'
        # 'bin_0' corresponds to not expressed genes and should not be included in the input, but helpful for MLM
        self.flattened_tokens.extend(_prepend_bin(np.arange(len(self.config.gene_expression_bins))).tolist())  # Important! - breaking backwards compatability by adding bin_0
        self.token_to_id_map = {token: i for i, token in enumerate(self.flattened_tokens)}
        self.coarse_ontology_map = {phenotype: {self.token_to_id_map[coarse_label]: torch.tensor([self.token_to_id_map[child]
                                            for child in self.coarse_ontology_map[phenotype][coarse_label]])
                                            for coarse_label in self.coarse_ontology_map[phenotype]}
                                            for phenotype in self.coarse_ontology_map}

    def __call__(self, cell) -> tuple[torch.LongTensor, torch.LongTensor]:
        """

        Represents `cell` (AnnData row) as a sequence of tokens: combination of `token_value_ids` and `token_type_ids`.

        E.g.
                           [MASK] [AGE_TOKEN] [CELL_TOKEN] ... [TISSUE_TOKEN] gene0 gene100 ... gene57991
        `input_ids` =      [0,   16,         32,          ... 256,           276,  275,    ... 276,     ]
        `token_type_ids` = [0,   1,          2,           ... 5,             6,    106,    ... 57992,   ]

        Returns:
            (input_ids, token_type_ids)
        """
        # Genes are pre-ordered by descending variability which excludes the need to re-order columns cells[:, self.hvg]
        cell = cell[:, :self.config.num_top_genes_included]

        token_value_ids = []  # Will have special tokens, phenotypic tokens, and gene expression tokens
        token_type_ids = []

        # e.g. [AGE_TOKEN] [CELL_TOKEN] ... [TISSUE_TOKEN] # no special treatment for unknown cell type mapping to "native cell"
        # the split deals with comobordity, the label rewards are different
        token_value_ids.extend([cell.obs[phenotype_type].item().split(' || ')[0] if phenotype_type in cell.obs.columns and
                                cell.obs[phenotype_type].item().split(' || ')[0] != "unknown" else self.mask_token
                                for phenotype_type in self.phenotype_types])
        
        # Distinct token_type_id for each phenotype token
        token_type_ids.extend([1 + self.phenotype_types.index(phenotype_type) for phenotype_type in self.phenotype_types])

        # e.g. gene0 gene100 ... gene57991
        expression_ids, gene_ids = self._bin_genes(cell.X, self.config.sparse)
        token_value_ids.extend(_prepend_bin(expression_ids))
        token_type_ids.extend(self.gene_token_type_offset + gene_ids)

        token_value_ids, token_type_ids = token_value_ids[:self.config.max_sequence_length], token_type_ids[:self.config.max_sequence_length]


        if self.config.coarse_age: token_value_ids[self.phenotype_types.index('development_stage')] = self.coarsify_age(token_value_ids[self.phenotype_types.index('development_stage')])
        if self.cls_token: token_value_ids, token_type_ids = [self.cls_token, *token_value_ids][:self.config.max_sequence_length], [0, *token_type_ids][:self.config.max_sequence_length] # shares special token_type_id 0

        labels = token_value_ids[:]
        return (torch.LongTensor(self.convert_tokens_to_ids(token_value_ids)), torch.LongTensor(token_type_ids), labels)

    def _bin_genes(self, sparse_expr_arr: scipy.sparse.csr_matrix, sparse=True) -> tuple:
        """
        Args:
            sparse_expr_arr: the sparse matrix containing the gene expression levels for a single cell

        Returns: (expression_ids, gene_ids)
            expression_ids: the indices of gene expression bins, with
                expression_ids[i] corresponding to the expression level of gene gene_ids[i]
            gene_ids: the indices of the expressed genes
        """
        if sparse:
            # We avoid loading the dense gene expression array
            gene_ids = sparse_expr_arr.indices  # corresponds to the indices of genes with nonzero expression
            gene_expression = sparse_expr_arr.data  # corresponds to the gene expression values for these genes
        else:
            gene_expression = sparse_expr_arr.toarray()[0] 
            gene_ids = np.arange(gene_expression.shape[0])

        gene_expression_ids = np.clip(np.digitize(gene_expression, self.config.gene_expression_bins, right=False)-1, a_min=0, a_max=len(self.config.gene_expression_bins)-1) 
        return gene_expression_ids, gene_ids

    def coarsify_age(self, development_stage: str, ):
        if not development_stage in self.age_map: return self.mask_token
        numerical = self.age_map[development_stage]
        bin = np.clip(np.digitize(numerical, self.age_bins)-1, a_min=0, a_max=len(self.age_bins))
        return str([5*bin, 5*(bin+1)])

    def process_ontology(self, labels: torch.Tensor) -> torch.Tensor:
        targets = F.one_hot(labels, self.vocab_size).bool()
        for i, phenotype_type in enumerate(list(self.coarse_ontology_map.keys())):
            coarse_map = self.coarse_ontology_map[phenotype_type]
            for row, label_id in enumerate(labels[:, i].tolist()):
                if label_id in coarse_map:
                    targets[row, i, coarse_map[label_id]] = True
        return targets
    
    def _convert_token_to_id(self, token: str) -> int:
        return self.token_to_id_map[token]  # will fail on unknown tokens

    def convert_tokens_to_ids(self, tokens):
        """
        If tokens is a string, returns the integer index it corresponds to in the vocabulary.
        If tokens is a list of strings, returns the list of indices each string corresponds to in the vocabulary.
        """
        if isinstance(tokens, str):
            return self._convert_token_to_id(tokens)
        else:
            return list(map(self._convert_token_to_id, tokens))

    def get_phenotypic_tokens_mask(self, token_type_ids: torch.LongTensor) -> torch.Tensor:
        """
        Returns:
            A tensor of booleans: True for a phenotype token, False for a special/gene token.
        """
        return torch.ge(token_type_ids, 1) & torch.lt(token_type_ids, self.gene_token_type_offset)

    def get_gene_tokens_mask(self, token_type_ids: torch.LongTensor) -> torch.Tensor:
        """
        Returns:
            A tensor of booleans: True for a gene expression (bin_id) token, False for a special/phenotype token.
        """
        return torch.ge(token_type_ids, self.gene_token_type_offset)

    @property
    def vocab_size(self) -> int:
        """ Number of unique `input_ids` """
        return len(self.flattened_tokens)

    @property
    def type_vocab_size(self) -> int:
        """ Number of unique `token_type_ids` """
        return self.gene_token_type_offset + self.config.num_top_genes_included
    
    @property
    def num_genes(self) -> int:
        """ Number of genes actually tokenized, `hvg` may be shorter than `num_top_genes_included` """
        return min(len(self.hvg), self.config.num_top_genes_included)

    @property
    def gene_token_type_offset(self): # token_type_id for gene 0, after accounting for special and phenotype tokens
        return 1 + len(self.phenotype_types)

    def save_pretrained(self, output_dir):
        pass

import torch
from dataclasses import dataclass
from typing import Any, Dict, List
from .tokenizer import GeneTokenizer
from transformers.data.data_collator import DataCollatorForLanguageModeling

# We expect SEQ_KEYS in every example, and their tensors should have the same length
SEQ_KEYS = {"input_ids", "token_type_ids", "attention_mask"}

def collate_fn_wrapper(tokenizer:GeneTokenizer):
    """
    Trainer expects a function that takes in just `examples`, so using a wrapper to pass in other arguments.
    """
    def collate_fn(examples: List[Dict[str, Any]]) -> dict[str, torch.Tensor]:
        """
        Pads all examples in a batch to the same length, which is guaranteed to be a multiple of `pad_to_multiple_of`,
        if specified. Enforces strong assumptions about the examples; specifically, each example should take the form:
        {
            "input_ids": torch.Tensor of size (seq_len,) 
            "token_type_ids": torch.Tensor of size (seq_len,)
            "attention_mask": torch.Tensor of size (seq_len,)
            (and optionally) "labels": torch.Tensor of size (len,)
        }
        """
        all_keys = examples[0].keys()  # assuming all examples have the same keys, is verified later
        assert all(key in all_keys for key in SEQ_KEYS) 

        # `max_length` is the length of the longest sequence in the batch, or at most `self.tokenizer.config.max_length`
        max_length = max(len(example["input_ids"]) for example in examples)

        batch = {key: [] for key in all_keys}
        for example in examples:
            for key in all_keys:
                tensor = example[key]
                if len(tensor) < max_length:  # pad example to `max_length`
                    if key == "input_ids":  # add `pad_token`s
                        tensor = torch.cat([tensor, torch.full(
                            [max_length - len(tensor)],
                            fill_value=tokenizer.convert_tokens_to_ids(tokenizer.pad_token),
                            dtype=torch.long,
                            device=tensor.device
                        )])
                    else:
                        tensor = torch.cat([tensor, torch.zeros(  # same code for token ids & attn
                            [max_length - len(tensor)],
                            dtype=torch.long,
                            device=tensor.device
                        )])
                batch[key].append(tensor)

        for key in all_keys:
            batch[key] = torch.stack(batch[key])

        return batch

    return collate_fn

import numpy as np
def torch_mask_tokens(batch, tokenizer: GeneTokenizer):
    """
    Modified version of `DataCollatorForLanguageModeling.torch_mask_tokens`

    Masking strategy for phenotype tokens:
        We mask phenotype tokens randomly with `phenotype_mask_prob`.
    
    Masking strategy for gene tokens:
        We mask gene tokens randomly with `gene_mask_prob`.
        For each sequence in a batch, we randomly swap expressed genes with not expressed ones with (1 / 2*(tokenizer.num_bins + 1)) probability.
    """

    batch["labels"] = batch["input_ids"].clone() # reconstruct input mode
    phenotype_mask_prob, genotype_mask_prob = np.random.uniform(0, 1, size=2)

    #phenotype masking
    phenotypic_tokens_mask = tokenizer.get_phenotypic_tokens_mask(batch["token_type_ids"]) & (batch["input_ids"] != tokenizer.convert_tokens_to_ids(tokenizer.mask_token))
    if phenotype_mask_prob > 0:
        phenotype_prob_matrix = torch.zeros(batch["labels"].shape).masked_fill(phenotypic_tokens_mask, value=phenotype_mask_prob)
        phenotype_masked_indices = torch.bernoulli(phenotype_prob_matrix).bool()
        batch["input_ids"][phenotype_masked_indices] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

        # implements a 10% random labeling of unmasked phenotypes, so our model doesn't blindly trust given phenotypes
        unmasked_phenotypes = phenotypic_tokens_mask & ~phenotype_masked_indices
        random_unmasked_indices = unmasked_phenotypes & torch.bernoulli(torch.full(batch["labels"].shape, 0.25)).bool()
        random_tokens = [tokenizer.convert_tokens_to_ids(np.random.choice(tokenizer.phenotype_vocabulary[tokenizer.phenotype_types[idx - 1]]))
                          for idx in batch["token_type_ids"][random_unmasked_indices].tolist()]
        batch["input_ids"][random_unmasked_indices] = torch.tensor(random_tokens, dtype=batch["input_ids"].dtype)

    #gene masking
    gene_tokens_mask = tokenizer.get_gene_tokens_mask(batch["token_type_ids"])
    if genotype_mask_prob > 0:
        gene_prob_matrix = torch.zeros(batch["input_ids"].shape).masked_fill(gene_tokens_mask, value=genotype_mask_prob)
        gene_masked_indices = torch.bernoulli(gene_prob_matrix).bool()
        batch["input_ids"][gene_masked_indices] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)


@dataclass
class DataCollator(DataCollatorForLanguageModeling):
    tokenizer: GeneTokenizer

    def torch_call(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Specifically adapted for IterableAnnDataset.
        Pads examples in a batch using `collate_fn` and additionally masks tokens (see `torch_mask_tokens`).
        """
        assert isinstance(examples[0], dict)
        batch = collate_fn_wrapper(self.tokenizer)(examples)

        torch_mask_tokens(batch, self.tokenizer)

        return batch

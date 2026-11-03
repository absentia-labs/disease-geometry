import torch
from dataclasses import dataclass
from torch.nn.utils.rnn import pad_sequence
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

    Masking strategy:
        We mask tokens randomly with uniform coverage
    """
    batch["labels"] = torch.full_like(batch["input_ids"], -100, dtype=torch.long)
    phenotype_mask_prob, genotype_mask_prob = np.random.uniform(0, 1, size=2)
    

    #phenotype masking
    phenotypic_tokens_mask = tokenizer.get_phenotypic_tokens_mask(batch["token_type_ids"]) & (batch["input_ids"] != tokenizer.convert_tokens_to_ids(tokenizer.mask_token))
    batch['labels'][phenotypic_tokens_mask] = batch['input_ids'][phenotypic_tokens_mask].clone()
    if phenotype_mask_prob > 0:
        phenotype_prob_matrix = torch.zeros(batch["labels"].shape).masked_fill(phenotypic_tokens_mask, value=phenotype_mask_prob)
        phenotype_masked_indices = torch.bernoulli(phenotype_prob_matrix).bool()
        batch["input_ids"][phenotype_masked_indices] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)

    #gene masking
    gene_tokens_mask = tokenizer.get_gene_tokens_mask(batch["token_type_ids"]) # on token types wont detect pad because pad token_type_id == 0
    batch['labels'][gene_tokens_mask] = batch['input_ids'][gene_tokens_mask].clone()
    if genotype_mask_prob > 0:
        gene_prob_matrix = torch.zeros(batch["input_ids"].shape).masked_fill(gene_tokens_mask, value=genotype_mask_prob)
        gene_masked_indices = torch.bernoulli(gene_prob_matrix).bool()
        batch["input_ids"][gene_masked_indices] = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)


def sample_reconstruction_targets(batch, tokenizer: GeneTokenizer):
    """
    Replaces the unmasked `labels` with targets decoded from [cls]:
        every phenotype (-100 if unknown), `num_sampled_genes` expressed genes from the input
        and `num_sampled_genes` unexpressed genes (bin_0) from the rest of the gene vocabulary.
    """
    labels, number_of_phenotypes, offset, n = batch.pop("labels"), len(tokenizer.phenotype_types), tokenizer.gene_token_type_offset, tokenizer.config.num_sampled_genes
    label_type_ids, label_ids = [], []
    for example_labels, token_type_ids in zip(labels, batch["token_type_ids"]):
        expressed = token_type_ids >= offset
        unexpressed = torch.ones(tokenizer.num_genes).index_fill_(0, token_type_ids[expressed] - offset, 0)
        sampled_expressed = expressed.nonzero().squeeze(1)[torch.randperm(int(expressed.sum()))[:n]]
        label_type_ids.append(torch.cat([token_type_ids[1:1 + number_of_phenotypes], token_type_ids[sampled_expressed], offset + torch.multinomial(unexpressed, n)]))
        label_ids.append(torch.cat([example_labels[1:1 + number_of_phenotypes], example_labels[sampled_expressed] - tokenizer.token_to_id_map["bin_0"], torch.zeros(n, dtype=torch.long)]))
    batch["label_type_ids"], batch["label_ids"] = pad_sequence(label_type_ids, batch_first=True), pad_sequence(label_ids, batch_first=True, padding_value=-100)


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
        if self.tokenizer.cls_token: sample_reconstruction_targets(batch, self.tokenizer)

        return batch

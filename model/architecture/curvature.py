"""
Essentially an adaptation of BERT where the positional embeddings are removed.
However, this is implemented by overriding DistilBERT classes because only DistilBERT supports Flash Attention.
Hence, there is significantly more code because vanilla DistilBERT has no `token_type_ids`.
"""

from typing import Optional, Tuple, Union

import os
import torch
import pickle
import transformers
from torch import nn
from transformers.utils import logging
from transformers.activations import get_activation
from transformers.modeling_outputs import MaskedLMOutput
from disease_geometry.model.train_utils.tokenizer import GeneTokenizer
logger = logging.get_logger(__name__)


class Embeddings(nn.Module):
    """
    Forked `BertEmbeddings`
    An expressed gene is the sum of:
        the "token_value", which represents the expression level 
        the "token_type", which represents the identification of a gene, which acts as a sort of positional embedding
    """

    def __init__(self, config, tokenizer: GeneTokenizer):
        super().__init__()
        self.config = config
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        self.token_type_embeddings = nn.Embedding(tokenizer.type_vocab_size, config.hidden_size)
        self.token_value_embeddings = nn.Embedding(tokenizer.vocab_size, config.hidden_size, 
                                                   padding_idx=tokenizer.token_to_id_map[tokenizer.pad_token])


    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:

        token_values = self.token_value_embeddings(input_ids)
        token_types = self.token_type_embeddings(token_type_ids)
        embeddings = token_values + token_types

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings
    

class Curvature(transformers.DistilBertPreTrainedModel):
    """
    Similar to `DistilBertModel` but with `Embeddings`
    and allowing `token_type_ids` argument in `forward()`.
    Untied, unconstrained latent space decoded by separate gene and phenotype MLPs.
    """
    def __init__(self, config: transformers.PretrainedConfig, tokenizer: GeneTokenizer = None):
        super().__init__(config)
        self.tokenizer = tokenizer
        self.embeddings = Embeddings(config, tokenizer)

        self.encoder = transformers.models.distilbert.modeling_distilbert.Transformer(config)
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"

        mlp = lambda out: nn.Sequential(*sum([[nn.Linear(config.dim, config.dim), nn.GELU()] for _ in range(config.head_hidden_layers)], []), nn.Linear(config.dim, out))
        self.gene_decoder = mlp(len(tokenizer.config.gene_expression_bins))
        self.phenotype_decoder = nn.ModuleDict({phenotype: mlp(tokenizer.vocab_size) for phenotype in tokenizer.phenotype_types})

        self.number_of_phenotypes = len(tokenizer.phenotype_types)
        allowed_phenotypes = torch.zeros(self.number_of_phenotypes, tokenizer.vocab_size, dtype=torch.bool)
        for phenotype_index, phenotype in enumerate(tokenizer.phenotype_types):
            allowed_phenotypes[phenotype_index, tokenizer.convert_tokens_to_ids(tokenizer.phenotype_vocabulary[phenotype])] = True
        ontology_expansion = torch.eye(tokenizer.vocab_size, dtype=torch.bool)
        for phenotype_ontology in tokenizer.coarse_ontology_map.values():
            for coarse_label, fine_labels in phenotype_ontology.items():
                ontology_expansion[coarse_label, fine_labels] = True
        self.register_buffer("allowed_phenotypes", allowed_phenotypes, persistent=False)
        self.register_buffer("ontology_expansion", ontology_expansion, persistent=False)
        self.register_buffer("reconstruction_type_ids", torch.cat([torch.arange(1, 1 + self.number_of_phenotypes), tokenizer.gene_token_type_offset + torch.arange(tokenizer.config.num_reconstruction_genes)]), persistent=False)

        self.loss_function = nn.CrossEntropyLoss(label_smoothing=0)
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        label_type_ids: Optional[torch.LongTensor] = None,
        label_ids: Optional[torch.LongTensor] = None,

        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[MaskedLMOutput, Tuple[torch.Tensor, ...]]:
        r"""
        label_type_ids (`torch.LongTensor` of shape `(batch_size, label_length)`, *optional*):
            token_type_ids of the targets, phenotypes first then genes, 0 for padding.
            Defaults to reconstructing every phenotype and the first `num_reconstruction_genes` genes.
        label_ids (`torch.LongTensor` of shape `(batch_size, label_length)`, *optional*):
            phenotype vocab ids then gene expression bins, -100 for unknown or padding.
        Each target is decoded from the latent representation plus its token_type embedding as a positional encoding.
        """
        
        x = self.embeddings(input_ids, token_type_ids) if inputs_embeds is None else inputs_embeds
         
        distilbert_output = self.encoder(x=x, attn_mask=attention_mask, output_hidden_states=True, head_mask=[None] * self.config.num_hidden_layers)
        latent_representation = distilbert_output[0]

        label_type_ids = self.reconstruction_type_ids.expand(latent_representation.size(0), -1) if label_type_ids is None else label_type_ids
        embeddings = latent_representation[:, :1] + self.embeddings.token_type_embeddings(label_type_ids) # (B, L, D), [cls] + positional encoding of each target
        phenotype_embeddings, gene_embeddings = embeddings[:, :self.number_of_phenotypes], embeddings[:, self.number_of_phenotypes:]
        phenotype_logits = torch.stack([self.phenotype_decoder[phenotype](phenotype_embeddings[:, i]) for i, phenotype in enumerate(self.tokenizer.phenotype_types)], dim=1).masked_fill(~self.allowed_phenotypes, -torch.inf) # (B, P, V)
        gene_logits = self.gene_decoder(gene_embeddings) # (B, G, bins)

        loss = None
        if label_ids is not None:
            phenotype_labels, gene_labels = label_ids[:, :self.number_of_phenotypes], label_ids[:, self.number_of_phenotypes:]
            known = phenotype_labels != -100 # coarse labels accept any of their fine children via ontology_expansion
            phenotype_loss = -phenotype_logits[known].log_softmax(-1).masked_fill(~self.ontology_expansion[phenotype_labels[known]], -torch.inf).logsumexp(-1).mean()
            loss = phenotype_loss + self.loss_function(gene_logits.flatten(0, 1), gene_labels.flatten())

        return MaskedLMOutput(
            loss=loss,
            logits=(phenotype_logits, gene_logits),
            hidden_states=latent_representation,
        )


def load_trained_model(directory, checkpoint_n=-1, device="cuda:0", flash_attention=False):
    with open(directory + "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    checkpoint_numbers = sorted([x for x in os.listdir(directory) if x.startswith('checkpoint-')], key=lambda x: int(x.split('-')[1]), reverse=False)
    print('loading', checkpoint_numbers[checkpoint_n])

    attention_kwargs = {"attn_implementation": "flash_attention_2", "torch_dtype": torch.bfloat16} if flash_attention else {}
    model = Curvature.from_pretrained(directory + checkpoint_numbers[checkpoint_n],tokenizer=tokenizer, ignore_mismatched_sizes=True, **attention_kwargs)
    model.to(device); model.eval()

    return model, tokenizer

def print_num_parameters(model, vocab_matrix=False):
    total = sum(parameter.numel() for name, parameter in model.named_parameters() if "embeddings" not in name or vocab_matrix)

    print("num params:", f"{total/ 1_000_000:.2f}M")

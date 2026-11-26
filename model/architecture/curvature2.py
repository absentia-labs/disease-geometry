"""
Curvature with the [cls] latent z on the unit sphere decoding tissue, cell type, disease and genes, the other phenotypes decoded from their own tokens,
gene loss split into highly expressed, normally expressed and unexpressed groups.
"""

from typing import Optional, Tuple, Union

import os
import torch
import pickle
import transformers
from torch import nn
from transformers.modeling_outputs import MaskedLMOutput
from disease_geometry.model.architecture.curvature import Embeddings
from disease_geometry.model.train_utils.tokenizer import GeneTokenizer


class Curvature2(transformers.DistilBertPreTrainedModel):
    """
    config.latent_phenotypes are decoded from z, the other phenotypes from their token outputs.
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
        self.loss_function = nn.CrossEntropyLoss(reduction="none")

        self.number_of_phenotypes = len(tokenizer.phenotype_types)
        self.latent_phenotypes = [index for index, phenotype in enumerate(tokenizer.phenotype_types) if phenotype in config.latent_phenotypes]
        self.token_phenotypes = [index for index, phenotype in enumerate(tokenizer.phenotype_types) if phenotype not in config.latent_phenotypes]
        allowed_phenotypes = torch.zeros(self.number_of_phenotypes, tokenizer.vocab_size, dtype=torch.bool)
        for phenotype_index, phenotype in enumerate(tokenizer.phenotype_types):
            allowed_phenotypes[phenotype_index, tokenizer.convert_tokens_to_ids(tokenizer.phenotype_vocabulary[phenotype])] = True
        ontology_expansion = torch.eye(tokenizer.vocab_size, dtype=torch.bool)
        for phenotype_ontology in tokenizer.coarse_ontology_map.values():
            for coarse_label, fine_labels in phenotype_ontology.items():
                ontology_expansion[coarse_label, fine_labels] = True
        self.register_buffer("allowed_phenotypes", allowed_phenotypes, persistent=False)
        self.register_buffer("ontology_expansion", ontology_expansion, persistent=False)
        self.register_buffer("reconstruction_type_ids", torch.cat([1 + torch.tensor(self.latent_phenotypes), tokenizer.gene_token_type_offset + torch.arange(tokenizer.config.num_reconstruction_genes)]), persistent=False)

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
            token_type_ids of the targets, phenotypes first then genes, 0 for padding. Only the latent phenotypes' and the genes' type ids are used.
            Defaults to the latent phenotypes and the first `num_reconstruction_genes` genes.
        label_ids (`torch.LongTensor` of shape `(batch_size, label_length)`, *optional*):
            phenotype vocab ids then gene expression bins, -100 for unknown or padding.
        """
        x = self.embeddings(input_ids, token_type_ids) if inputs_embeds is None else inputs_embeds
        latent_representation = self.encoder(x=x, attn_mask=attention_mask, output_hidden_states=True, head_mask=[None] * self.config.num_hidden_layers)[0]
        z = nn.functional.normalize(latent_representation[:, 0], dim=-1)
        latent_type_ids = self.reconstruction_type_ids.expand(z.size(0), -1) if label_type_ids is None else torch.cat([label_type_ids[:, self.latent_phenotypes], label_type_ids[:, self.number_of_phenotypes:]], dim=1)

        embeddings = z.unsqueeze(1) + self.embeddings.token_type_embeddings(latent_type_ids)
        phenotype_logits = torch.stack([self.phenotype_decoder[phenotype](embeddings[:, self.latent_phenotypes.index(index)] if index in self.latent_phenotypes else latent_representation[:, 1 + index])
                                        for index, phenotype in enumerate(self.tokenizer.phenotype_types)], dim=1).masked_fill(~self.allowed_phenotypes, -torch.inf)
        gene_logits = self.gene_decoder(embeddings[:, len(self.latent_phenotypes):])

        loss = None
        if label_ids is not None:
            phenotype_labels, gene_labels, high = label_ids[:, :self.number_of_phenotypes], label_ids[:, self.number_of_phenotypes:].flatten(), self.tokenizer.config.high_expression_bin
            phenotype_loss = lambda indices: -phenotype_logits[:, indices][phenotype_labels[:, indices] != -100].log_softmax(-1).masked_fill(
                ~self.ontology_expansion[phenotype_labels[:, indices][phenotype_labels[:, indices] != -100]], -torch.inf).logsumexp(-1).mean()
            gene_loss = self.loss_function(gene_logits.flatten(0, 1), gene_labels) # 0 where -100
            gene_groups = (gene_labels >= high, (gene_labels > 0) & (gene_labels < high), gene_labels == 0) # highly, normally and unexpressed
            loss = phenotype_loss(self.latent_phenotypes) + phenotype_loss(self.token_phenotypes) + sum((gene_loss * group).sum() / group.sum().clamp(min=1) for group in gene_groups)

        return MaskedLMOutput(
            loss=loss,
            logits=(phenotype_logits, gene_logits),
            hidden_states=z,
        )


def load_trained_model(directory, checkpoint_n=-1, device="cuda:0", flash_attention=False):
    with open(directory + "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    checkpoint_numbers = sorted([x for x in os.listdir(directory) if x.startswith('checkpoint-')], key=lambda x: int(x.split('-')[1]), reverse=False)
    print('loading', checkpoint_numbers[checkpoint_n])

    attention_kwargs = {"attn_implementation": "flash_attention_2", "torch_dtype": torch.bfloat16} if flash_attention else {}
    model = Curvature2.from_pretrained(directory + checkpoint_numbers[checkpoint_n], tokenizer=tokenizer, ignore_mismatched_sizes=True, **attention_kwargs)
    model.to(device); model.eval()

    return model, tokenizer

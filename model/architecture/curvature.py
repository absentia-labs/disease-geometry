"""

Architecture for modified Polygene to decode back to gene space and compare with sister models

"""


from typing import Optional, Tuple, Union

import os
import torch
import pickle
import numpy as np
import transformers
from torch import nn
from scipy.optimize import linear_sum_assignment
from transformers.utils import logging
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


class RotaryEmbedding(nn.Module):
    def __init__(self, dimension: int, base: float = 10000.0):
        super().__init__()
        self.register_buffer("inverse_frequency", 1.0 / base ** (torch.arange(0, dimension, 2).float() / dimension), persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(hidden_states.size(1), device=hidden_states.device, dtype=self.inverse_frequency.dtype)
        angles = torch.outer(positions, self.inverse_frequency).repeat_interleave(2, dim=-1).to(hidden_states.dtype)
        even, odd = hidden_states[..., 0::2], hidden_states[..., 1::2]
        rotated_half = torch.stack((-odd, even), dim=-1).flatten(-2)
        return hidden_states * angles.cos() + rotated_half * angles.sin()


class HierarchicalGenePrediction(nn.Module):
    def __init__(self, dimension: int, gene_clusters, gene_token_type_offset: int):
        super().__init__()
        gene_clusters = torch.as_tensor(gene_clusters, dtype=torch.long)
        number_of_genes = gene_clusters.numel()
        pad_gene_cluster = int(gene_clusters.max()) + 1

        gene_cluster_sizes = torch.bincount(gene_clusters, minlength=pad_gene_cluster)
        gene_cluster_starts = torch.cumsum(gene_cluster_sizes, dim=0) - gene_cluster_sizes
        genes_sorted_by_cluster = torch.argsort(gene_clusters, stable=True)
        gene_rank_in_cluster = torch.empty_like(gene_clusters)
        gene_rank_in_cluster[genes_sorted_by_cluster] = torch.arange(number_of_genes) - gene_cluster_starts[gene_clusters[genes_sorted_by_cluster]]

        token_type_to_gene_cluster = torch.full((gene_token_type_offset + number_of_genes,), pad_gene_cluster, dtype=torch.long)
        token_type_to_gene_cluster[gene_token_type_offset:] = gene_clusters
        token_type_to_gene_rank = torch.zeros(gene_token_type_offset + number_of_genes, dtype=torch.long)
        token_type_to_gene_rank[gene_token_type_offset:] = gene_rank_in_cluster

        gene_cluster_token_types = torch.zeros(pad_gene_cluster + 1, int(gene_cluster_sizes.max()), dtype=torch.long)
        gene_cluster_token_types[gene_clusters, gene_rank_in_cluster] = gene_token_type_offset + torch.arange(number_of_genes)
        valid_gene_ranks = torch.arange(gene_cluster_token_types.size(1)) < torch.cat([gene_cluster_sizes, torch.ones(1, dtype=torch.long)]).unsqueeze(1)

        self.register_buffer("token_type_to_gene_cluster", token_type_to_gene_cluster, persistent=False)
        self.register_buffer("token_type_to_gene_rank", token_type_to_gene_rank, persistent=False)
        self.register_buffer("gene_cluster_token_types", gene_cluster_token_types, persistent=False)
        self.register_buffer("valid_gene_ranks", valid_gene_ranks, persistent=False)

        self.gene_cluster_head = nn.Linear(dimension, pad_gene_cluster + 1)
        self.gene_cluster_embeddings = nn.Embedding(pad_gene_cluster + 1, dimension)
        self.gene_rank_head = nn.Linear(dimension, gene_cluster_token_types.size(1))

    def forward(self, hidden_states: torch.Tensor, gene_targets: Optional[torch.Tensor] = None):
        gene_cluster_logits = self.gene_cluster_head(hidden_states)
        conditioning_gene_cluster = self.token_type_to_gene_cluster[gene_targets] if gene_targets is not None else gene_cluster_logits.argmax(dim=-1)
        gene_rank_logits = self.gene_rank_head(hidden_states + self.gene_cluster_embeddings(conditioning_gene_cluster))
        gene_rank_logits = gene_rank_logits.masked_fill(~self.valid_gene_ranks[conditioning_gene_cluster], torch.finfo(gene_rank_logits.dtype).min)
        return gene_cluster_logits, gene_rank_logits, conditioning_gene_cluster

    def gene_log_probabilities(self, hidden_states: torch.Tensor, candidate_genes: torch.Tensor) -> torch.Tensor:
        gene_cluster_log_probabilities = self.gene_cluster_head(hidden_states).log_softmax(dim=-1)
        candidate_gene_clusters = self.token_type_to_gene_cluster[candidate_genes]
        unique_gene_clusters, candidate_cluster_index = torch.unique(candidate_gene_clusters, return_inverse=True)
        gene_rank_logits = self.gene_rank_head(hidden_states.unsqueeze(1) + self.gene_cluster_embeddings(unique_gene_clusters))
        gene_rank_log_probabilities = gene_rank_logits.masked_fill(~self.valid_gene_ranks[unique_gene_clusters], torch.finfo(gene_rank_logits.dtype).min).log_softmax(dim=-1)
        return gene_cluster_log_probabilities[:, candidate_gene_clusters] + gene_rank_log_probabilities[:, candidate_cluster_index, self.token_type_to_gene_rank[candidate_genes]]

    def loss(self, gene_cluster_logits: torch.Tensor, gene_rank_logits: torch.Tensor, gene_targets: torch.Tensor) -> torch.Tensor:
        gene_cluster_loss = nn.functional.cross_entropy(gene_cluster_logits.flatten(0, -2), self.token_type_to_gene_cluster[gene_targets].flatten())
        gene_rank_loss = nn.functional.cross_entropy(gene_rank_logits.flatten(0, -2), self.token_type_to_gene_rank[gene_targets].flatten())
        return gene_cluster_loss + gene_rank_loss

    def predict(self, conditioning_gene_cluster: torch.Tensor, gene_rank_logits: torch.Tensor) -> torch.Tensor:
        return self.gene_cluster_token_types[conditioning_gene_cluster, gene_rank_logits.argmax(dim=-1)]


class Curvature(transformers.DistilBertPreTrainedModel):
    def __init__(self, config: transformers.PretrainedConfig, tokenizer: GeneTokenizer = None, gene_clusters=None):
        super().__init__(config)
        self.tokenizer = tokenizer
        self.number_of_phenotypes = len(tokenizer.phenotype_types)
        self.gene_sequence_length = tokenizer.config.max_sequence_length - self.number_of_phenotypes
        self.embeddings = Embeddings(config, tokenizer)

        self.encoder = transformers.models.distilbert.modeling_distilbert.Transformer(config)
        self.decoder = transformers.models.distilbert.modeling_distilbert.Transformer(config)
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"

        self.prediction_head = nn.Linear(config.dim, tokenizer.vocab_size, bias=False)
        self.prediction_head.weight = self.embeddings.token_value_embeddings.weight
        self.temperature = nn.Parameter(torch.tensor(0.07))

        allowed_phenotypes = torch.zeros(self.number_of_phenotypes, tokenizer.vocab_size, dtype=torch.bool)
        for phenotype_index, phenotype in enumerate(tokenizer.phenotype_types):
            allowed_phenotypes[phenotype_index, tokenizer.convert_tokens_to_ids(tokenizer.phenotype_vocabulary[phenotype])] = True
        self.register_buffer("allowed_phenotypes", allowed_phenotypes, persistent=False)
        ontology_expansion = torch.eye(tokenizer.vocab_size, dtype=torch.bool)
        for phenotype_ontology in tokenizer.coarse_ontology_map.values():
            for coarse_label, fine_labels in phenotype_ontology.items():
                ontology_expansion[coarse_label, fine_labels] = True
        self.register_buffer("ontology_expansion", ontology_expansion, persistent=False)
        self.register_buffer("allowed_expression", torch.tensor([token.startswith("bin_") for token in tokenizer.flattened_tokens]), persistent=False)

        gene_clusters = np.load("/home/lleger/Documents/absentia/disease_geometry/model/vocab/gene_clusters_20_480.npy") if gene_clusters is None else gene_clusters
        self.positional_encoding = RotaryEmbedding(config.dim)
        self.gene_head = HierarchicalGenePrediction(config.dim, gene_clusters, tokenizer.gene_token_type_offset)
        self.post_init()

    def encode(self, embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        encoder_output = self.encoder(x=embeddings, attn_mask=attention_mask, head_mask=[None] * self.config.num_hidden_layers)[0]
        latent_representation = torch.sum(encoder_output * attention_mask.unsqueeze(-1), dim=1, keepdim=True) / torch.sum(attention_mask.unsqueeze(-1), dim=1, keepdim=True)
        return latent_representation / torch.norm(latent_representation, dim=-1, keepdim=True)

    def decode_slots(self, latent_representation: torch.Tensor) -> torch.Tensor:
        expanded_latent = self.positional_encoding(latent_representation.expand(-1, self.gene_sequence_length, -1))
        return self.decoder(x=expanded_latent, attn_mask=torch.ones(expanded_latent.shape[:2], device=expanded_latent.device, dtype=torch.long), head_mask=[None] * self.config.num_hidden_layers)[0]

    @torch.no_grad()
    def match_slots(self, decoded: torch.Tensor, token_type_ids: torch.Tensor, labels: torch.Tensor):
        gene_tokens = self.tokenizer.get_gene_tokens_mask(token_type_ids)
        matched_genes = torch.zeros(decoded.shape[:2], dtype=torch.long, device=decoded.device)
        matched_expression = torch.full(decoded.shape[:2], -100, dtype=torch.long, device=decoded.device)
        for cell_index in range(decoded.size(0)):
            expressed_genes, expression_levels = token_type_ids[cell_index, gene_tokens[cell_index]], labels[cell_index, gene_tokens[cell_index]]
            if expressed_genes.numel() == 0: continue
            matching_cost = -self.gene_head.gene_log_probabilities(decoded[cell_index], expressed_genes)
            slot_indices, gene_indices = linear_sum_assignment(matching_cost.float().cpu().numpy())
            slot_indices, gene_indices = torch.as_tensor(slot_indices, device=decoded.device), torch.as_tensor(gene_indices, device=decoded.device)
            matched_genes[cell_index, slot_indices] = expressed_genes[gene_indices]
            matched_expression[cell_index, slot_indices] = expression_levels[gene_indices]
        return matched_genes, matched_expression

    def predict_slots(self, decoded: torch.Tensor, gene_targets: Optional[torch.Tensor] = None):
        gene_cluster_logits, gene_rank_logits, conditioning_gene_cluster = self.gene_head(decoded, gene_targets)
        predicted_genes = self.gene_head.predict(conditioning_gene_cluster, gene_rank_logits)

        gene_conditioned = decoded + self.embeddings.token_type_embeddings(gene_targets if gene_targets is not None else predicted_genes)
        expression_logits = self.prediction_head(gene_conditioned / torch.norm(gene_conditioned, dim=-1, keepdim=True)) / self.temperature
        expression_logits = expression_logits.masked_fill(~self.allowed_expression, -1e9)
        return gene_cluster_logits, gene_rank_logits, predicted_genes, expression_logits

    def decode(self, latent_representation: torch.Tensor):
        return self.predict_slots(self.decode_slots(latent_representation))

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,

        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[MaskedLMOutput, Tuple[torch.Tensor, ...]]:
        embeddings = self.embeddings(input_ids, token_type_ids) if inputs_embeds is None else inputs_embeds
        attention_mask = attention_mask if attention_mask is not None else torch.ones(embeddings.shape[:2], device=embeddings.device, dtype=torch.long)

        latent_representation = self.encode(embeddings, attention_mask)
        phenotype_logits = self.prediction_head(latent_representation) / self.temperature
        phenotype_logits = phenotype_logits.masked_fill(~self.allowed_phenotypes, -1e9)

        decoded = self.decode_slots(latent_representation)
        gene_targets, expression_targets = self.match_slots(decoded, token_type_ids, labels) if labels is not None else (None, None)
        gene_cluster_logits, gene_rank_logits, predicted_genes, expression_logits = self.predict_slots(decoded, gene_targets)

        loss = None
        if labels is not None:
            phenotype_labels = labels[:, :self.number_of_phenotypes]
            known_phenotypes = phenotype_labels != -100
            accepted_phenotypes = self.ontology_expansion[phenotype_labels.clamp(min=0)]
            phenotype_log_likelihood = torch.logsumexp(phenotype_logits.log_softmax(dim=-1).masked_fill(~accepted_phenotypes, float("-inf")), dim=-1)
            phenotype_loss = -phenotype_log_likelihood[known_phenotypes].sum() / known_phenotypes.sum().clamp(min=1)
            gene_loss = self.gene_head.loss(gene_cluster_logits, gene_rank_logits, gene_targets)
            expression_loss = nn.functional.cross_entropy(expression_logits.flatten(0, 1), expression_targets.flatten(), ignore_index=-100)
            loss = phenotype_loss + gene_loss + expression_loss

        return MaskedLMOutput(
            loss=loss,
            logits=(phenotype_logits, predicted_genes, expression_logits),
            hidden_states=latent_representation.squeeze(1),
        )

    def save_pretrained(self, save_directory, **kwargs):
        """
        Override to handle tied weights before saving.
        """
        original_weight = self.prediction_head.weight
        self.prediction_head.weight = nn.Parameter(original_weight.clone())

        super().save_pretrained(save_directory, **kwargs)

        self.prediction_head.weight = self.embeddings.token_value_embeddings.weight


def load_trained_model(directory, checkpoint_n=-1, device="cuda:0"):

    with open(directory + "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    checkpoint_numbers = sorted([x for x in os.listdir(directory) if x.startswith('checkpoint-')], key=lambda x: int(x.split('-')[1]), reverse=False)
    print('loading', checkpoint_numbers[checkpoint_n])

    model = Curvature.from_pretrained(directory + checkpoint_numbers[checkpoint_n],tokenizer=tokenizer, ignore_mismatched_sizes=True)
    model.to(device); model.eval()

    return model, tokenizer

def print_num_parameters(model, vocab_matrix=False):
    total = sum(parameter.numel() for name, parameter in model.named_parameters() if "embeddings" not in name or vocab_matrix)

    print("num params:", f"{total/ 1_000_000:.2f}M")

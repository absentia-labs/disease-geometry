"""
Curvature with the [cls] latent z on a sphere of learnable radius, dropout in the decoders,
and a regularizer whose phenotype targets go from one-hot to uniform as z is rotated away from a cell.
"""

import os
import math
import pickle
import torch
import transformers
import torch.nn.functional as F
from torch import nn
from typing import Optional
from transformers.modeling_outputs import MaskedLMOutput
from disease_geometry.model.architecture.curvature import Curvature, Embeddings, print_num_parameters


class CurvatureUncertainty(transformers.DistilBertPreTrainedModel):
    def __init__(self, config: transformers.PretrainedConfig, tokenizer=None):
        super().__init__(config)
        self.tokenizer = tokenizer
        self.embeddings = Embeddings(config, tokenizer)
        self.encoder = transformers.models.distilbert.modeling_distilbert.Transformer(config)
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"

        mlp = lambda out: nn.Sequential(*[module for _ in range(config.head_hidden_layers) for module in (nn.Linear(config.dim, config.dim), nn.GELU(), nn.Dropout(config.head_dropout))], nn.Linear(config.dim, out))
        self.gene_decoder = mlp(len(tokenizer.config.gene_expression_bins))
        self.phenotype_decoder = nn.ModuleDict({phenotype: mlp(tokenizer.vocab_size) for phenotype in tokenizer.phenotype_types})
        self.radius = nn.Parameter(torch.tensor(math.sqrt(config.dim)))

        self.number_of_phenotypes = len(tokenizer.phenotype_types)
        allowed_phenotypes = torch.zeros(self.number_of_phenotypes, tokenizer.vocab_size, dtype=torch.bool)
        for index, phenotype in enumerate(tokenizer.phenotype_types):
            allowed_phenotypes[index, tokenizer.convert_tokens_to_ids(tokenizer.phenotype_vocabulary[phenotype])] = True
        ontology_expansion = torch.eye(tokenizer.vocab_size, dtype=torch.bool)
        for ontology in tokenizer.coarse_ontology_map.values():
            for coarse_label, fine_labels in ontology.items():
                ontology_expansion[coarse_label, fine_labels] = True
        self.register_buffer("allowed_phenotypes", allowed_phenotypes, persistent=False)
        self.register_buffer("ontology_expansion", ontology_expansion, persistent=False)
        self.register_buffer("reconstruction_type_ids", torch.cat([torch.arange(1, 1 + self.number_of_phenotypes), tokenizer.gene_token_type_offset + torch.arange(tokenizer.config.num_reconstruction_genes)]), persistent=False)

        self.loss_function = nn.CrossEntropyLoss()
        self.post_init()

    def phenotype_logits(self, embeddings):
        return torch.stack([decoder(embeddings[:, index]) for index, decoder in enumerate(self.phenotype_decoder.values())], 1).masked_fill(~self.allowed_phenotypes, -torch.inf)

    def uncertainty_loss(self, z, phenotype_labels):
        """
        z is rotated by an angle θ ~ U(0, θmax) along a random great circle,
        the target puts logit 1/T on the accepted labels and 0 on the rest, with T = Tmin (Tmax / Tmin)^(θ / θmax).
        """
        maximum_angle, (minimum_temperature, maximum_temperature) = self.config.perturbation_angle, self.config.temperature_range
        unit = F.normalize(z, dim=-1)
        noise = torch.randn_like(unit)
        tangent = F.normalize(noise - (noise * unit).sum(-1, keepdim=True) * unit, dim=-1)
        angle = maximum_angle * torch.rand(len(z), 1, device=z.device)
        perturbed = self.radius.detach() * (torch.cos(angle) * unit + torch.sin(angle) * tangent)

        temperature = minimum_temperature * (maximum_temperature / minimum_temperature) ** (angle / maximum_angle)
        accepted = self.ontology_expansion[phenotype_labels.clamp(min=0)]
        target = (accepted / temperature[:, :, None]).masked_fill(~self.allowed_phenotypes, -torch.inf).softmax(-1)

        embeddings = perturbed[:, None] + self.embeddings.token_type_embeddings(self.reconstruction_type_ids[:self.number_of_phenotypes])
        log_probabilities = self.phenotype_logits(embeddings).log_softmax(-1).masked_fill(~self.allowed_phenotypes, 0)
        divergence = (torch.xlogy(target, target) - target * log_probabilities).sum(-1)
        return divergence[phenotype_labels != -100].mean()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        label_type_ids: Optional[torch.LongTensor] = None,
        label_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> MaskedLMOutput:
        x = self.embeddings(input_ids, token_type_ids) if inputs_embeds is None else inputs_embeds
        hidden_states = self.encoder(x=x, attn_mask=attention_mask, output_hidden_states=True, head_mask=[None] * self.config.num_hidden_layers)[0]
        z = self.radius * F.normalize(hidden_states[:, 0], dim=-1)

        label_type_ids = self.reconstruction_type_ids.expand(len(z), -1) if label_type_ids is None else label_type_ids
        embeddings = z[:, None] + self.embeddings.token_type_embeddings(label_type_ids)
        phenotype_logits = self.phenotype_logits(embeddings[:, :self.number_of_phenotypes])
        gene_logits = self.gene_decoder(embeddings[:, self.number_of_phenotypes:])

        loss = None
        if label_ids is not None:
            phenotype_labels, gene_labels = label_ids[:, :self.number_of_phenotypes], label_ids[:, self.number_of_phenotypes:]
            known = phenotype_labels != -100
            phenotype_loss = -phenotype_logits[known].log_softmax(-1).masked_fill(~self.ontology_expansion[phenotype_labels[known]], -torch.inf).logsumexp(-1).mean()
            loss = phenotype_loss + self.loss_function(gene_logits.flatten(0, 1), gene_labels.flatten())
            if self.training and self.config.uncertainty_weight:
                loss = loss + self.config.uncertainty_weight * self.uncertainty_loss(z.detach(), phenotype_labels)

        return MaskedLMOutput(loss=loss, logits=(phenotype_logits, gene_logits), hidden_states=torch.cat([z[:, None], hidden_states[:, 1:]], 1))


def enable_mc_dropout(model):
    for module in model.phenotype_decoder.modules():
        if isinstance(module, nn.Dropout): module.train()


def load_trained_model(directory, checkpoint_n=-1, device="cuda:0"):
    with open(directory + "tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)
    checkpoints = sorted([name for name in os.listdir(directory) if name.startswith("checkpoint-")], key=lambda name: int(name.split("-")[1]))
    print("loading", checkpoints[checkpoint_n])
    architecture = transformers.AutoConfig.from_pretrained(directory + checkpoints[checkpoint_n]).architectures[0]
    model = {"Curvature": Curvature, "CurvatureUncertainty": CurvatureUncertainty}[architecture].from_pretrained(directory + checkpoints[checkpoint_n], tokenizer=tokenizer)
    model.to(device); model.eval()
    return model, tokenizer

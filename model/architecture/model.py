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
    

# TODO regress heads and genes on specific token value matrices. 
class Polygene(transformers.DistilBertPreTrainedModel):
    """
    Similar to `DistilBertModel` but with `Embeddings`
    and allowing `token_type_ids` argument in `forward()`.
    """
    def __init__(self, config: transformers.PretrainedConfig, tokenizer: GeneTokenizer = None):
        #config.vocab_size, config.type_vocab_size = tokenizer.vocab_size, tokenizer.type_vocab_size
        super().__init__(config)
        self.tokenizer = tokenizer
        self.embeddings = Embeddings(config, tokenizer)

        self.encoder = transformers.models.distilbert.modeling_distilbert.Transformer(config)
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"

        self.prediction_head = nn.Linear(config.dim, tokenizer.vocab_size, bias=False)
        self.prediction_head.weight = self.embeddings.token_value_embeddings.weight
        self.temperature = nn.Parameter(torch.tensor(0.07)) # constraining to the unit sphere creates some vanishing gradient issues

        self.post_init()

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
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should be in `[-100, 0, ...,
            config.vocab_size]` (see `input_ids` docstring) Tokens with indices set to `-100` are ignored (masked), the
            loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states)
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers)

        x = self.embeddings(input_ids, token_type_ids) if inputs_embeds is None else inputs_embeds
         
        distilbert_output = self.encoder(
            x=x,
            attn_mask=attention_mask,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=return_dict,
        )
        hidden_state_embeddings = distilbert_output[0]
        hidden_state_embeddings = hidden_state_embeddings / torch.norm(hidden_state_embeddings, dim=-1, keepdim=True)
        
        prediction_logits = self.prediction_head(hidden_state_embeddings) # (B, S, V)
        prediction_logits = prediction_logits / self.temperature

        not_padding_mask = labels != self.tokenizer.token_to_id_map[self.tokenizer.pad_token]
        phenotype_mask = self.tokenizer.get_phenotypic_tokens_mask(token_type_ids)
        target_mask = self.tokenizer.process_ontology(labels)
        token_loss = prediction_logits.logsumexp(-1) - prediction_logits.masked_fill(~target_mask, float("-inf")).logsumexp(-1)

        phenotype_loss = token_loss[not_padding_mask & phenotype_mask].mean().nan_to_num()
        gene_loss = token_loss[not_padding_mask & ~phenotype_mask].mean().nan_to_num()
        mlm_loss = phenotype_loss + gene_loss

        return MaskedLMOutput(
            loss=mlm_loss,
            logits=prediction_logits,
            hidden_states=hidden_state_embeddings,
        )

    def save_pretrained(self, save_directory, **kwargs):
        """
        Override to handle tied weights before saving.
        """
        original_weight = self.prediction_head[-1].weight
        self.prediction_head[-1].weight = nn.Parameter(original_weight.clone())

        super().save_pretrained(save_directory, **kwargs)

        self.prediction_head[-1].weight = self.embeddings.token_value_embeddings.weight


def load_trained_model(directory, checkpoint_n=-1, device="cuda:0"):

    with open(directory + "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    
    checkpoint_numbers = sorted([x for x in os.listdir(directory) if x.startswith('checkpoint-')], key=lambda x: int(x.split('-')[1]), reverse=False)
    print('loading', checkpoint_numbers[checkpoint_n])

    model = Polygene.from_pretrained(directory + checkpoint_numbers[checkpoint_n], ignore_mismatched_sizes=True)
    model.to(device); model.eval()

    return model, tokenizer
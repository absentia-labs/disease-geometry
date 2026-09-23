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
from transformers.activations import get_activation
from transformers.utils import logging
from transformers.modeling_outputs import MaskedLMOutput
from erelab.polygene.data_utils.tokenization import GeneTokenizer
logger = logging.get_logger(__name__)


class PositionlessEmbeddings(nn.Module):
    """
    Forked `BertEmbeddings`
    An expressed gene is the sum of:
        the "word_embedding", which represents the expression level (i.e. bin number)
        the "token_type_embedding", which represents the specific gene

    Therefore, in our case we will likely have significantly more distinct token_types (genes) than words (bins).
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_value_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None: return inputs_embeds
        inputs_embeds = self.token_value_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)

        embeddings = inputs_embeds + token_type_embeddings

        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings
    

class Polygene(transformers.DistilBertPreTrainedModel):
    """
    Similar to `DistilBertModel` but with `PositionlessEmbeddings`
    and allowing `token_type_ids` argument in `forward()`.
    """
    def __init__(self, config: transformers.PretrainedConfig, tokenizer: GeneTokenizer = None):
        super().__init__(config)
        self.mlm_loss_fct = nn.CrossEntropyLoss(label_smoothing=0)

        # add this :    
        # model_config.vocab_size = tokenizer.vocab_size; model_config.type_vocab_size = tokenizer.type_vocab_size
        # model_config.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
        # add unit sphere and tied from tokenizer config
        if not hasattr(config, "tied"):
            self.config.tied = False
        if not hasattr(config, "head_hidden_layers"):
            self.config.head_hidden_layers = 1
        if not hasattr(config, "unit_sphere_constraint"):
            self.config.unit_sphere_constraint = False
        if not hasattr(config, "updates_memory") or config.updates_memory is None: # Load in the checkpoint version
            config.updates_memory = { "token_values": [], "token_value_str": [], "token_type_of_values": [],}
        
        self.embeddings = PositionlessEmbeddings(config)  # changed to `PositionlessEmbeddings`
        self.transformer = transformers.models.distilbert.modeling_distilbert.Transformer(config) # Encoder
        self._use_flash_attention_2 = config._attn_implementation == "flash_attention_2"
        
        head_layers = [layer for _ in range(self.config.head_hidden_layers)
                        for layer in (nn.Linear(config.dim, config.dim), get_activation(config.activation))]
        self.prediction_head = nn.Sequential(*(head_layers + [
             nn.LayerNorm(config.dim, eps=1e-12) if not self.config.unit_sphere_constraint else nn.Identity(), 
             nn.Linear(config.dim, config.vocab_size, bias=False if self.config.tied else True), ]))
        
        # Tied weights in the prediction head and embedding layers
        self.prediction_head[-1].weight = self.embeddings.token_value_embeddings.weight

        if self.config.unit_sphere_constraint: self.temperature = nn.Parameter(torch.tensor(0.07))

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        neural_updates: Optional[dict] = None,
        tokenizer: Optional[GeneTokenizer] = None,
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
        head_mask = self.get_head_mask(head_mask, self.config.num_hidden_layers) # Prepare head mask if needed

        if self.training and any(neural_updates[n] for n in neural_updates): self.update_network(neural_updates, input_ids, tokenizer)
        if not self.training and tokenizer is not None and tokenizer.vocab_size < self.config.vocab_size:
            tokenizer.sync(self.config.updates_memory, num=self.config.vocab_size - len(self.config.updates_memory['token_value_str']))

        embeddings = self.embeddings( # (B, S, D)
            input_ids=input_ids,
            token_type_ids=token_type_ids, 
            inputs_embeds=inputs_embeds
        )  if inputs_embeds is None else inputs_embeds
         
        distilbert_output = self.transformer(
            x=embeddings,
            attn_mask=attention_mask,
            head_mask=head_mask,
            output_attentions=output_attentions,
            output_hidden_states=True,
            return_dict=return_dict,
        )
        hidden_state_embeddings = distilbert_output[0]

        if self.config.unit_sphere_constraint:
            hidden_state_embeddings = hidden_state_embeddings / torch.norm(hidden_state_embeddings, dim=-1, keepdim=True)

        prediction_logits = self.prediction_head(hidden_state_embeddings) # (B, S, V), V for vocabulary size

        if self.config.unit_sphere_constraint:
            prediction_logits = prediction_logits / self.temperature

        mlm_loss = self.mlm_loss_fct(prediction_logits.view(-1, prediction_logits.size(-1)), labels.view(-1)) if labels is not None else None
        
        return MaskedLMOutput(
            loss=mlm_loss,
            logits=prediction_logits,
            hidden_states=hidden_state_embeddings,
            #hidden_states=distilbert_output,
            #attentions=distilbert_output.attentions,  
        )

    def save_pretrained(self, save_directory, **kwargs):
        """
        Override to handle tied weights before saving.
        """
        original_weight = self.prediction_head[-1].weight
        self.prediction_head[-1].weight = nn.Parameter(original_weight.clone())

        super().save_pretrained(save_directory, **kwargs)

        self.prediction_head[-1].weight = self.embeddings.token_value_embeddings.weight


def load_trained_model(directory, checkpoint_n=-1):

    with open(directory + "tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    
    checkpoint_numbers = sorted([x for x in os.listdir(directory) if x.startswith('checkpoint-')], key=lambda x: int(x.split('-')[1]), reverse=False)
    print('loading', checkpoint_numbers[checkpoint_n])
    model = Polygene.from_pretrained(directory + checkpoint_numbers[checkpoint_n], ignore_mismatched_sizes=True)
    model.to("cuda:0")
    model.eval()
    return model, tokenizer
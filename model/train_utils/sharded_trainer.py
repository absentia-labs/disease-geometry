from typing import Optional

import numpy as np
import pandas as pd
import torch
import datasets
import transformers
from torch.utils.data import Dataset, DataLoader
from disease_geometry.model.train_utils.tokenizer import GeneTokenizer
from sklearn.metrics import accuracy_score, precision_score, recall_score

from transformers import TrainerCallback

class UnitSphereConstraint(TrainerCallback):
    def on_step_end(self, args, state, control, model=None, **kwargs):
        with torch.no_grad():
            embeddings_matrix = model.prediction_head[-1].weight # (V, d)
            embeddings_matrix /= torch.norm(embeddings_matrix, dim=-1, keepdim=True)
        return control

class ShardedTrainer(transformers.Trainer):
    """
    Modified Trainer for our use case of distributed training on multiple GPUs with a sharded IterableDataset.
    Instead of loading all batches on GPU 0 and dispatching the batches to other GPUs, each GPU loads its own batches.
    """
    def __init__(self, *args, tokenizer: GeneTokenizer = None, **kwargs):
        super().__init__(*args, **kwargs)

        self.tokenizer = tokenizer
        self.compute_metrics = self._compute_metrics
        self.preprocess_logits_for_metrics = self._preprocess_logits_argmax

    def get_train_dataloader(self) -> torch.utils.data.DataLoader:
        """
        Copied from Trainer.get_train_dataloader(), only last 2 lines modified.

        Assumes that `self.train_dataset` has already been filtered to the relevant shards for this process.
        In this case, we can directly wrap self.train_dataset in a DataLoader without considering distributed loading.
        """
        assert not self.args.dispatch_batches
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if transformers.is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        assert isinstance(train_dataset, torch.utils.data.IterableDataset), \
            "Assuming IterableDataset, normal Trainer should work for map-style datasets"

        return DataLoader(train_dataset, **dataloader_params)

    def get_eval_dataloader(self, eval_dataset: Optional[Dataset] = None) -> DataLoader:
        """
        copied from train dataloader 
        """
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset

        data_collator = self.data_collator
        if transformers.is_datasets_available() and isinstance(eval_dataset, datasets.Dataset):
            eval_dataset = self._remove_unused_columns(eval_dataset, description="evaluation")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="evaluation")

        dataloader_params = {
            "batch_size": self.args.eval_batch_size,
            "collate_fn": data_collator,
            "num_workers": 1, #self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "shuffle": False,
            "drop_last": False,
        }
        return DataLoader(eval_dataset, **dataloader_params)

    def _maybe_log_save_evaluate(self, tr_loss, grad_norm, model, trial, epoch, ignore_keys_for_eval):
        # checkpoint saving logarithmic in step number
        step = self.state.global_step

        if self.control.should_log and step > self._globalstep_last_logged:
            tr_loss_scalar = self._nested_gather(tr_loss).mean().item()
            tr_loss -= tr_loss
            logs = {
                "loss": round(tr_loss_scalar / (step - self._globalstep_last_logged), 4),
                "learning_rate": self._get_learning_rate(),
            }
            if grad_norm is not None:
                logs["grad_norm"] = grad_norm.detach().item() if isinstance(grad_norm, torch.Tensor) else grad_norm
            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = step
            self.store_flos()
            self.log(logs)
        
        logscale_checkpoints = (np.logspace(5, 7, num=10, base=10)/self.args.train_batch_size).astype(int).tolist()
        if step in logscale_checkpoints or (step > logscale_checkpoints[-1] and step % self.args.save_steps == 0):
                metrics = self.evaluate(ignore_keys=ignore_keys_for_eval)
                self.log(metrics)
                self._save_checkpoint(model, trial, metrics=metrics)
                self.control = self.callback_handler.on_save(self.args, self.state, self.control)

    def _compute_metrics(self, p: transformers.EvalPrediction):
        """
        Computes MLM accuracy from EvalPrediction object.

        Args:
            - p (EvalPrediction): An object containing the predictions and labels.

        Returns:
            - dict: A dictionary containing the accuracy under the key 'accuracy'.
        """
        self.tokenizer.sync(self.model.config.updates_memory, num=self.model.config.vocab_size - len(self.model.config.updates_memory['token_value_str']))
        metrics = {}

        # Extract predictions and labels from the EvalPrediction object
        predictions = p.predictions # (B, S) argmax from preprocess_logits
        labels = p.label_ids # (B, S)  B = shard size/ eval set size, S = max sequence length, filled with token IDs
        #inputs = p.inputs

        # Ignoring -100 used for non-masked tokens (pad, cls, eos tokens)
        mask_token_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
        mask = labels != -100
        overall_metrics = classification_metrics(predictions[mask], labels[mask]) # global masks flatten the array

        metrics.update({f"overall_{metric_name}": metric_val for metric_name, metric_val in overall_metrics.items()})

        # Compute metrics per phenotype type aka per token sequence column
        for i, phenotypic_type in enumerate(self.tokenizer.phenotypic_types):
            y_pred, y = predictions[:, i + 1], labels[:, i + 1]
            mask = y != -100
            if len(y[mask]):
                phenotype_metrics = classification_metrics(y_pred[mask], y[mask])
                metrics.update({f"{phenotypic_type}_{key}": value for key, value in phenotype_metrics.items()})

        # Metrics for genotype expression predictions (maybe only if theres gene masking)
        y_pred, y = predictions[:, self.tokenizer.gene_token_type_offset:], labels[:, self.tokenizer.gene_token_type_offset:]
        mask = y != -100
        if len(y[mask]):
            gene_metrics = classification_metrics(y_pred[mask], y[mask])
            metrics.update({f"Genotype_{key}": value for key, value in gene_metrics.items()})

        return metrics
    
    def _preprocess_logits_argmax(self, logits, labels):
        """
        We currently only need the top predicted class instead of all the logits,
        so this preprocessing saves significant memory.
        """
        if isinstance(logits, tuple):
            # should not happen for `GeneBert` variants, but other models may have extra tensors like `past_key_values`
            logits = logits[0]

        return logits.argmax(dim=-1) 
    
def classification_metrics(flat_preds: np.ndarray, flat_labels: np.ndarray) -> dict[str, float]:
        """
        Args:
            flat_preds: Flat numpy array of predictions (argmax of logits)
            flat_labels: Flat numpy array of labels, with the same shape as `flat_preds`
            Note that it is assumed that the labels corresponding to -100 have already been filtered out.

        Returns:
            Dictionary of different metric values ("accuracy", "precision", "recall", "f1").

        Note: Setting `average='macro'` for macro-average (average over classes)
        Using `zero_division=0` to handle cases where there are no true or predicted samples for a class
        """

        r = recall_score(flat_labels, flat_preds, average='macro', zero_division=0)
        p = precision_score(flat_labels, flat_preds, average='macro', zero_division=0)
        return {
            "accuracy": accuracy_score(flat_labels, flat_preds),
            "f1":  2 / ((1 / r) + (1 / p)) if r > 0 and p > 0 else 0
        }
from typing import Optional

import numpy as np
import pandas as pd
import torch
import datasets
import transformers
from torch.utils.data import Dataset, DataLoader
from disease_geometry.model.train_utils.tokenizer import GeneTokenizer
from sklearn.metrics import accuracy_score, f1_score, r2_score
from scipy.stats import pearsonr

from transformers import TrainerCallback

class UnitSphereConstraint(TrainerCallback):
    def on_step_end(self, args, state, control, model=None, **kwargs):
        with torch.no_grad():
            embeddings_matrix = model.prediction_head.weight # (V, d)
            embeddings_matrix /= torch.norm(embeddings_matrix, dim=-1, keepdim=True)
        return control

class ShardedTrainer(transformers.Trainer):
    """
    Modified Trainer for our use case of distributed training on multiple GPUs with a sharded IterableDataset.
    Instead of loading all batches on GPU 0 and dispatching the batches to other GPUs, each GPU loads its own batches.
    """
    def __init__(self, *args, tokenizer: GeneTokenizer = None, test_type=None, **kwargs):
        super().__init__(*args, **kwargs)

        self.tokenizer = tokenizer
        self.compute_metrics = self._compute_metrics
        self.preprocess_logits_for_metrics = self._preprocess_logits_argmax
        self.test_type = np.array(test_type)

    def get_train_dataloader(self) -> torch.utils.data.DataLoader:
        """
        Copied from Trainer.get_train_dataloader(), only last 2 lines modified.

        Assumes that `self.train_dataset` has already been filtered to the relevant shards for this process.
        In this case, we can directly wrap self.train_dataset in a DataLoader without considering distributed loading.
        """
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
        eval_dataset = self.eval_dataset
        data_collator = self.data_collator
        if transformers.is_datasets_available() and isinstance(eval_dataset, datasets.Dataset):
            eval_dataset = self._remove_unused_columns(eval_dataset, description="evaluation")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="evaluation")

        dataloader_params = {
            "batch_size": self.args.eval_batch_size,
            "collate_fn": data_collator,
            "num_workers": 1, 
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
            "shuffle": False, "drop_last": False,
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
        
        logscale_checkpoints = [1] + (np.logspace(5, 7, num=10, base=10)/self.args.train_batch_size).astype(int).tolist()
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
            - dict: A dictionary containing performance metrics of model inference on held out data.
        """
        if self.tokenizer.cls_token: return self._compute_cls_metrics(p)

        metrics = {}
        if self.test_type is not None:
            for qualifier in ["train_donor", "test_donor"]:
                predictions, labels, inputs = p.predictions, p.label_ids, p.inputs
                predictions, labels, inputs = predictions[self.test_type ==  qualifier], labels[self.test_type ==  qualifier], inputs[self.test_type ==  qualifier]

                masked = (inputs == self.tokenizer.token_to_id_map[self.tokenizer.mask_token]) & (labels != -100)
                phenotypes = np.arange(stop=inputs.shape[-1]) < len(self.tokenizer.phenotype_types)

                metrics.update(classification_metrics(predictions[masked], labels[masked], description=f"{qualifier}_Overall_")) # global masks flatten arrays
                metrics.update(classification_metrics(predictions[masked & phenotypes], labels[masked & phenotypes], description=f"{qualifier}_Phenotype_"))
                metrics.update(classification_metrics(predictions[masked & ~phenotypes], labels[masked & ~phenotypes], description=f"{qualifier}_Gene_"))

                for i, phenotype_type in enumerate(self.tokenizer.phenotype_types):
                    phenotype_type_mask = np.arange(stop=inputs.shape[-1]) == i
                    if len(labels[masked & phenotype_type_mask]):
                        metrics.update(classification_metrics(predictions[masked & phenotype_type_mask], labels[masked & phenotype_type_mask], description=f"{qualifier}_{phenotype_type.title()}_"))

                expression_bins = len(self.tokenizer.config.gene_expression_bins)
                for expression_level in range(1, expression_bins): # skip 0, it shouldn't be in data
                    gene_expression_mask = labels == self.tokenizer.token_to_id_map["bin_" + str(expression_level)]
                    if len(labels[masked & gene_expression_mask]):
                        metrics.update( classification_metrics(predictions[masked & gene_expression_mask], labels[masked & gene_expression_mask], description=f"{qualifier}_bin_" + str(expression_level) + "_") )

                metrics.update(classification_metrics(predictions, labels, description=f"{qualifier}_Reconstruction_"))

        return metrics

    def _compute_cls_metrics(self, p: transformers.EvalPrediction):
        """
        [cls] decoding metrics on the collator's sampled targets, where the input's (top `max_sequence_length`) expressed genes are ground truth and the rest silent:
            phenotype classification on masked phenotypes, gene expression bin classification and R2 / pearson rho, and joint reconstruction in vocab space.
        """
        metrics, number_of_phenotypes, mask_id = {}, len(self.tokenizer.phenotype_types), self.tokenizer.token_to_id_map[self.tokenizer.mask_token]
        (phenotype_predictions, gene_predictions), (_, labels), inputs = p.predictions, p.label_ids, p.inputs
        bin_offset = np.concatenate([np.zeros(number_of_phenotypes, dtype=int), np.full(labels.shape[1] - number_of_phenotypes, self.tokenizer.token_to_id_map["bin_0"])]) # gene bins -> vocab ids
        
        predictions = np.concatenate([phenotype_predictions, gene_predictions], axis=1)
        predictions, labels_vocab = np.where(predictions == -100, -100, predictions + bin_offset), np.where(labels == -100, -100, labels + bin_offset)

        if self.test_type is not None:
            for qualifier in ["train_donor", "test_donor"]:
                subset = self.test_type == qualifier
                phenotype_labels, phenotype_predicted = labels[subset, :number_of_phenotypes], phenotype_predictions[subset]
                masked = (inputs[subset, 1:1 + number_of_phenotypes] == mask_id) & (phenotype_labels != -100) # inputs offset by [cls]

                metrics.update(classification_metrics(phenotype_predicted[masked], phenotype_labels[masked], description=f"{qualifier}_Phenotype_"))
                for i, phenotype_type in enumerate(self.tokenizer.phenotype_types):
                    if masked[:, i].any(): metrics.update(classification_metrics(phenotype_predicted[masked[:, i], i], phenotype_labels[masked[:, i], i], description=f"{qualifier}_{phenotype_type.title()}_"))

                gene_labels = labels[subset, number_of_phenotypes:]
                known = gene_labels != -100
                metrics.update(classification_metrics(gene_predictions[subset][known], gene_labels[known], description=f"{qualifier}_Gene_"))
                metrics.update(regression_metrics(gene_predictions[subset][known], gene_labels[known], description=f"{qualifier}_Gene_"))

                metrics.update(classification_metrics(predictions[subset], labels_vocab[subset], description=f"{qualifier}_Reconstruction_"))

        return metrics

    def _preprocess_logits_argmax(self, logits, labels):
        prediction_logits = logits[0] if isinstance(logits, tuple) else logits
        if self.tokenizer.cls_token: return tuple(logits.argmax(dim=-1) for logits in prediction_logits) # (phenotype_logits, gene_logits)
        return prediction_logits.argmax(dim=-1)

def regression_metrics(y_pred: np.ndarray, y_true: np.ndarray, description="") -> dict[str, float]:

        y_pred, y_true = y_pred.reshape(-1), y_true.reshape(-1)
        return {
            f"{description}R2": r2_score(y_true, y_pred),
            f"{description}Pearson": pearsonr(y_true, y_pred).statistic
        }

def classification_metrics(y_pred: np.ndarray, y_true: np.ndarray, description="") -> dict[str, float]:

        y_pred, y_true = y_pred.reshape(-1), y_true.reshape(-1)
        return {
            f"{description}Accuracy": accuracy_score(y_true, y_pred),
            f"{description}F1": f1_score(y_true, y_pred, average="macro", zero_division=0)
        }
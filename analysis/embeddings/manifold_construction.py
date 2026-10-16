import os, sys
from disease_geometry.model.architecture.model import *

model_name = "polygene_large"
model, tokenizer = load_trained_model(f"/home/lleger/Documents/weights/{model_name}/", checkpoint_n=-1)
print_num_parameters(model, True)

import numpy as np, pandas as pd
from glob import glob
from tqdm import tqdm
from anndata import read_h5ad
from torch.utils.data import Dataset, DataLoader
from disease_geometry.model.train_utils.data_collators import collate_fn_wrapper

INPUT_DIRECTORY = "/home/lleger/Documents/cxg/primary_test_sorted/"
OUTPUT_DIRECTORY = f"/home/lleger/Documents/cxg/predictions/{model_name}/"
BATCH_SIZE = 64
NUM_WORKERS = 4
TOP_K = 5
GENE_MASK_LEVELS = (0.2, 0.4, 0.6, 0.8)  # swept on the chunk0 shard of every condition & tissue_general
GENE_METRICS = ("recall", "precision", "accuracy", "f1", "top3_recall")
torch.manual_seed(0)

phenotype_types = tokenizer.phenotype_types
number_of_phenotypes = len(phenotype_types)
disease_index = phenotype_types.index("disease")
mask_id = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)
bin_offset = tokenizer.token_to_id_map["bin_0"]
number_of_bins = tokenizer.vocab_size - bin_offset
id_to_token = np.array(tokenizer.flattened_tokens)
collate = collate_fn_wrapper(tokenizer)

allowed_vocabulary = torch.zeros(number_of_phenotypes, tokenizer.vocab_size, dtype=torch.bool, device=model.device)
for phenotype_index, phenotype in enumerate(phenotype_types):
    allowed_vocabulary[phenotype_index, tokenizer.convert_tokens_to_ids(tokenizer.phenotype_vocabulary[phenotype])] = True

class ShardDataset(Dataset):
    def __init__(self, shard):
        self.shard = shard

    def __len__(self):
        return self.shard.n_obs

    def __getitem__(self, index):
        input_ids, token_type_ids, _ = tokenizer(self.shard[index])
        return {"input_ids": input_ids, "token_type_ids": token_type_ids, "attention_mask": torch.ones_like(input_ids)}


def top_predictions(logits):
    return logits[:, :number_of_phenotypes].masked_fill(~allowed_vocabulary, -torch.inf).topk(TOP_K, dim=-1).indices


@torch.inference_mode()
def process_shard(shard_path, output_prefix, mask_levels=()):
    loader = DataLoader(ShardDataset(read_h5ad(shard_path)), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, collate_fn=collate, pin_memory=True)

    embeddings, labels, predictions = [], [], []
    gene_confusion = torch.zeros(len(mask_levels), number_of_bins, number_of_bins, dtype=torch.long, device=model.device)
    gene_top3 = torch.zeros(len(mask_levels), number_of_bins, dtype=torch.long, device=model.device)
    for batch in tqdm(loader, desc=os.path.basename(shard_path), leave=False):
        batch = {key: value.to(model.device, non_blocking=True) for key, value in batch.items()}
        input_ids = batch.pop("input_ids")
        forward = lambda masked_input_ids: model(input_ids=masked_input_ids, **batch)

        with torch.autocast("cuda", dtype=torch.float16):
            context_predictions = []
            for phenotype_index in range(number_of_phenotypes):
                masked_input_ids = input_ids.clone()
                masked_input_ids[:, phenotype_index] = mask_id
                context_predictions.append(top_predictions(forward(masked_input_ids).logits)[:, phenotype_index])

            masked_input_ids = input_ids.clone()
            masked_input_ids[:, :number_of_phenotypes] = mask_id
            hidden_output = forward(masked_input_ids)

            gene_tokens = tokenizer.get_gene_tokens_mask(batch["token_type_ids"])
            for level_index, level in enumerate(mask_levels):
                gene_mask = gene_tokens & (torch.rand(input_ids.shape, device=model.device) < level)
                top3_bins = forward(input_ids.masked_fill(gene_mask, mask_id)).logits[gene_mask][:, bin_offset:].topk(3, dim=-1).indices
                true_bins = input_ids[gene_mask] - bin_offset
                gene_confusion[level_index] += torch.bincount(true_bins * number_of_bins + top3_bins[:, 0], minlength=number_of_bins ** 2).view(number_of_bins, number_of_bins)
                gene_top3[level_index] += torch.bincount(true_bins[(top3_bins == true_bins[:, None]).any(1)], minlength=number_of_bins)

        embeddings.append(hidden_output.hidden_states[:, disease_index].half().cpu())
        labels.append(input_ids[:, :number_of_phenotypes].cpu())
        predictions.append(torch.cat([torch.stack(context_predictions, 1), top_predictions(hidden_output.logits)], 1).cpu())

    if mask_levels:
        np.save(f"{output_prefix}_gene_confusion.npy", gene_confusion.cpu().numpy())
        np.save(f"{output_prefix}_gene_top3.npy", gene_top3.cpu().numpy())
    np.save(f"{output_prefix}_disease_embeddings.npy", torch.cat(embeddings).numpy())
    np.save(f"{output_prefix}_labels.npy", torch.cat(labels).numpy().astype(np.int32))
    np.save(f"{output_prefix}_predictions.npy", torch.cat(predictions).numpy().astype(np.int32))  # saved last: marks the shard as done


def phenotype_metrics(labels, predictions):
    rows = []
    for phenotype_index, phenotype in enumerate(phenotype_types):
        known = labels[:, phenotype_index] != mask_id
        truth = labels[known, phenotype_index]
        row = {"phenotype": phenotype, "n": known.sum()}
        for suffix, offset in (("", 0), ("-hidden", number_of_phenotypes)):
            top = predictions[known, offset + phenotype_index]
            row[f"top1{suffix}"] = (top[:, 0] == truth).mean()
            row[f"top3{suffix}"] = (top[:, :3] == truth[:, None]).any(1).mean()
        row["majority_baseline"] = pd.Series(truth).value_counts(normalize=True).max()
        rows.append(row)
    return pd.DataFrame(rows).set_index("phenotype")


def gene_bin_metrics(confusion, top3):
    """(levels, bins, bins) confusion + (levels, bins) top-3 hits -> (bins, levels, GENE_METRICS)"""
    true_positives, support, predicted = np.diagonal(confusion, axis1=1, axis2=2), confusion.sum(2), confusion.sum(1)
    total = confusion.sum((1, 2))[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        recall, precision = true_positives / support, true_positives / predicted
        accuracy = (total - support - predicted + 2 * true_positives) / total  # one-vs-rest
        f1 = 2 * precision * recall / (precision + recall)
        top3_recall = top3 / support
    return np.stack([recall, precision, accuracy, f1, top3_recall], -1).transpose(1, 0, 2)


os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
output_prefixes, sweep_prefixes = [], []
for shard_path in tqdm(sorted(glob(os.path.join(INPUT_DIRECTORY, "*.h5ad"))), desc="shards"):
    output_prefix = os.path.join(OUTPUT_DIRECTORY, os.path.basename(shard_path).removesuffix(".h5ad"))
    sweep = output_prefix.endswith("_chunk0")
    if not os.path.exists(f"{output_prefix}_predictions.npy"):
        process_shard(shard_path, output_prefix, GENE_MASK_LEVELS if sweep else ())
    output_prefixes.append(output_prefix)
    if sweep: sweep_prefixes.append(output_prefix)

load = lambda suffix: np.concatenate([np.load(f"{prefix}_{suffix}.npy") for prefix in output_prefixes])
phenotype_results = phenotype_metrics(load("labels"), load("predictions"))
phenotype_results.to_pickle(os.path.join(OUTPUT_DIRECTORY, "phenotype_metrics.pkl"))

total = lambda suffix: sum(np.load(f"{prefix}_{suffix}.npy") for prefix in sweep_prefixes)
gene_results = gene_bin_metrics(total("gene_confusion"), total("gene_top3"))
np.save(os.path.join(OUTPUT_DIRECTORY, "gene_mask_sweep.npy"), gene_results)  # (bins, GENE_MASK_LEVELS, GENE_METRICS)
print(phenotype_results.round(3), sep="\n\n")
for level_index, level in enumerate(GENE_MASK_LEVELS):
    print(f"\nmasking {level}:\n", pd.DataFrame(gene_results[:, level_index], index=id_to_token[bin_offset:], columns=GENE_METRICS).round(3))

import os, sys
from disease_geometry.model.architecture.curvature_uncertainty import *

checkpoint = sys.argv[1] if len(sys.argv) > 1 else "checkpoint-1000000"
model_name = sys.argv[2] if len(sys.argv) > 2 else "curvature_large"
checkpoints = sorted([x for x in os.listdir(f"/home/lleger/Documents/weights/{model_name}/") if x.startswith('checkpoint-')], key=lambda x: int(x.split('-')[1]))
checkpoint = checkpoints[-1] if checkpoint == "last" else checkpoint
model, tokenizer = load_trained_model(f"/home/lleger/Documents/weights/{model_name}/", checkpoint_n=checkpoints.index(checkpoint))
print_num_parameters(model, True)

import numpy as np, pandas as pd
from tqdm import tqdm
from anndata import read_h5ad
from scipy.stats import pearsonr
from sklearn.metrics import f1_score, r2_score
from torch.utils.data import Dataset, DataLoader
from disease_geometry.model.train_utils.data_collators import collate_fn_wrapper

INPUT_DIRECTORY = "/home/lleger/Documents/cxg/primary_test_sorted/"
OUTPUT_DIRECTORY = f"/home/lleger/Documents/cxg/predictions/{model_name}/{checkpoint}/"
CONDITIONS = {"Alzheimer disease": ["Alzheimer disease_brain_chunk0", "Alzheimer disease_brain_chunk1"], "normal": ["normal_brain_chunk0", "normal_brain_chunk1"]}  # 2 sick, 2 healthy, 10k cells each
BATCH_SIZE = 32
NUM_WORKERS = 8
TOP_K = 5
torch.manual_seed(0)

phenotype_types = tokenizer.phenotype_types
number_of_phenotypes = len(phenotype_types)
number_of_genes = tokenizer.config.num_reconstruction_genes
gene_offset = tokenizer.gene_token_type_offset
mask_id = tokenizer.convert_tokens_to_ids(tokenizer.mask_token)
bin_offset = tokenizer.token_to_id_map["bin_0"]
bins = torch.arange(len(tokenizer.config.gene_expression_bins), device=model.device)
collate = collate_fn_wrapper(tokenizer)

class ShardDataset(Dataset):
    def __init__(self, shard):
        self.shard = shard

    def __len__(self):
        return self.shard.n_obs

    def __getitem__(self, index):
        input_ids, token_type_ids, _ = tokenizer(self.shard[index])
        return {"input_ids": input_ids, "token_type_ids": token_type_ids, "attention_mask": torch.ones_like(input_ids)}


def reconstruction_labels(input_ids, token_type_ids):
    """ true bins of the first `number_of_genes` genes, silent (bin_0) if absent from the (top `max_sequence_length`) input """
    gene_ids = token_type_ids - gene_offset
    reconstructed = (gene_ids >= 0) & (gene_ids < number_of_genes)
    labels = torch.zeros(input_ids.size(0), number_of_genes + 1, dtype=torch.long, device=input_ids.device) # last column collects the other tokens
    return labels.scatter_(1, gene_ids.masked_fill(~reconstructed, number_of_genes), (input_ids - bin_offset).masked_fill(~reconstructed, 0))[:, :number_of_genes]


@torch.inference_mode()
def process_shard(shard_path, output_prefix):
    loader = DataLoader(ShardDataset(read_h5ad(shard_path)), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, collate_fn=collate, pin_memory=True)

    embeddings, labels, predictions, gene_labels, gene_expectations = [], [], [], [], []
    for batch in tqdm(loader, desc=os.path.basename(shard_path), leave=False):
        batch = {key: value.to(model.device, non_blocking=True) for key, value in batch.items()}
        input_ids = batch.pop("input_ids")

        with torch.autocast("cuda", dtype=torch.float16):
            masked_input_ids = input_ids.clone()
            masked_input_ids[:, 1:1 + number_of_phenotypes] = mask_id # offset by [cls], genes left visible
            output = model(input_ids=masked_input_ids, **batch)
        phenotype_logits, gene_logits = output.logits

        embeddings.append(output.hidden_states[:, 0].half().cpu()) # [cls] latent, before adding the token_type positional encoding
        labels.append(input_ids[:, 1:1 + number_of_phenotypes].cpu())
        predictions.append(phenotype_logits.topk(TOP_K, dim=-1).indices.cpu())
        gene_labels.append(reconstruction_labels(input_ids, batch["token_type_ids"]).to(torch.int8).cpu())
        gene_expectations.append((gene_logits.float().softmax(dim=-1) * bins).sum(dim=-1).half().cpu())

    np.save(f"{output_prefix}_cls_embeddings.npy", torch.cat(embeddings).numpy())
    np.save(f"{output_prefix}_labels.npy", torch.cat(labels).numpy().astype(np.int32))
    np.save(f"{output_prefix}_gene_labels.npy", torch.cat(gene_labels).numpy())
    np.save(f"{output_prefix}_gene_expectations.npy", torch.cat(gene_expectations).numpy())
    np.save(f"{output_prefix}_predictions.npy", torch.cat(predictions).numpy().astype(np.int32))  # saved last: marks the shard as done


def phenotype_metrics(labels, predictions):
    rows = []
    for phenotype_index, phenotype in enumerate(phenotype_types):
        known = labels[:, phenotype_index] != mask_id
        truth, top = labels[known, phenotype_index], predictions[known, phenotype_index]
        row = {"phenotype": phenotype, "n": known.sum(), "f1_macro": f1_score(truth, top[:, 0], average="macro", zero_division=0), "f1_weighted": f1_score(truth, top[:, 0], average="weighted", zero_division=0)}
        for k in (1, 3, TOP_K):
            row[f"top{k}"] = (top[:, :k] == truth[:, None]).any(1).mean()
        row["majority_baseline"] = pd.Series(truth).value_counts(normalize=True).max()
        rows.append(row)
    return pd.DataFrame(rows).set_index("phenotype")


def gene_metrics(labels, expectations):
    """ expected bin vs true bin of the first `number_of_genes` genes: pooled over all cells x genes, and per cell """
    labels, expectations = labels.astype(np.float32), expectations.astype(np.float32)
    expressed = labels > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        per_cell = np.array([pearsonr(label, expectation).statistic for label, expectation in zip(labels, expectations)])
    return {"r2": r2_score(labels.ravel(), expectations.ravel()), "pearson": pearsonr(labels.ravel(), expectations.ravel()).statistic,
            "pearson_per_cell": np.nanmean(per_cell), "r2_expressed": r2_score(labels[expressed], expectations[expressed]), "pearson_expressed": pearsonr(labels[expressed], expectations[expressed]).statistic,
            "fraction_expressed": expressed.mean()}


os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
output_prefixes = {condition: [os.path.join(OUTPUT_DIRECTORY, shard) for shard in shards] for condition, shards in CONDITIONS.items()}
for shard in tqdm([shard for shards in CONDITIONS.values() for shard in shards], desc="shards"):
    output_prefix = os.path.join(OUTPUT_DIRECTORY, shard)
    if not os.path.exists(f"{output_prefix}_predictions.npy"):
        process_shard(os.path.join(INPUT_DIRECTORY, f"{shard}.h5ad"), output_prefix)

load = lambda prefixes, suffix: np.concatenate([np.load(f"{prefix}_{suffix}.npy") for prefix in prefixes])
groups = {"all": sum(output_prefixes.values(), []), **output_prefixes}
phenotype_results = pd.concat({group: phenotype_metrics(load(prefixes, "labels"), load(prefixes, "predictions")) for group, prefixes in groups.items()})
gene_results = pd.DataFrame({group: gene_metrics(load(prefixes, "gene_labels"), load(prefixes, "gene_expectations")) for group, prefixes in groups.items()}).T
phenotype_results.to_pickle(os.path.join(OUTPUT_DIRECTORY, "phenotype_metrics.pkl"))
gene_results.to_pickle(os.path.join(OUTPUT_DIRECTORY, "gene_metrics.pkl"))
print(phenotype_results.round(3), gene_results.round(3), sep="\n\n")

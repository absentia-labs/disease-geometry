import os, pickle
import numpy as np, pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from anndata import read_h5ad
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from umap import UMAP

model_name = "curvature_large"
checkpoints = ["checkpoint-3125", "checkpoint-1000000", "checkpoint-1600000"]
input_directory = "/home/lleger/Documents/cxg/primary_test_sorted/"
script_directory = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
shards = ["Alzheimer disease_brain_chunk0", "Alzheimer disease_brain_chunk1", "normal_brain_chunk0", "normal_brain_chunk1"]
colors = {"normal": "#5BA4B5", "Alzheimer disease": "#5B2A86"}
fine_grained = ["donor_key", "dataset_id", "tissue"]
seed, font_size, number_of_components = 3, 20, 50

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": "Liberation Sans",
    "mathtext.fontset": "cm",
})


def load_or_compute(file_name, compute):
    file_path = os.path.join(script_directory, file_name)
    if os.path.exists(file_path):
        return np.load(file_path)
    result = compute()
    np.save(file_path, result)
    return result


def fine_grained_colors(labels):
    """ husl palette shuffled so neighbouring groups get distinct hues """
    groups = pd.Series(labels).value_counts().index
    palette = np.array(sns.color_palette("husl", n_colors=len(groups)))[np.random.default_rng(seed).permutation(len(groups))]
    return palette[pd.Categorical(labels, categories=groups).codes]


tokenizer = pickle.load(open(f"/home/lleger/Documents/weights/{model_name}/tokenizer.pkl", "rb"))
id_to_token, disease_index = np.array(tokenizer.flattened_tokens), tokenizer.phenotype_types.index("disease")
obs = pd.concat([read_h5ad(input_directory + f"{shard}.h5ad", backed="r").obs[["disease", *fine_grained]] for shard in shards], ignore_index=True)
cell_colors = {"disease": np.array([plt.matplotlib.colors.to_rgb(colors[d]) for d in obs["disease"]]), **{column: fine_grained_colors(obs[column].astype(str).values) for column in fine_grained}}
order = np.random.default_rng(seed).permutation(len(obs)) # interleave groups so none is drawn on top


def draw(ax, embedding, color, xlabel, ylabel, title):
    ax.set_box_aspect(1)
    ax.scatter(*embedding[order, :2].T, c=color[order], s=1, lw=0, rasterized=True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_linewidth(2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=font_size)
    ax.set_ylabel(ylabel, fontsize=font_size)
    ax.set_title(title, fontsize=font_size, y=1.01)


fig, axes = plt.subplots(len(checkpoints), 5, figsize=(32, 6.8 * len(checkpoints)), layout="constrained")
for row, checkpoint in zip(axes, checkpoints):
    path = f"/home/lleger/Documents/cxg/predictions/{model_name}/{checkpoint}/"
    predicted_disease = id_to_token[np.concatenate([np.load(path + f"{shard}_predictions.npy") for shard in shards])[:, disease_index, 0]]
    f1 = dict(zip(colors, f1_score(obs["disease"], predicted_disease, labels=list(colors), average=None)))

    pca = PCA(n_components=number_of_components, svd_solver="full", random_state=seed)
    pca_embeddings = pca.fit_transform(np.concatenate([np.load(path + f"{shard}_cls_embeddings.npy") for shard in shards]).astype(np.float32))
    umap_embeddings = load_or_compute(f"{model_name}_{checkpoint}_umap_embeddings.npy", lambda: UMAP(
        n_neighbors=100, min_dist=1.5, spread=2, random_state=seed
    ).fit_transform(pca_embeddings))

    step = f"step {int(checkpoint.split('-')[1]):,}"
    disease_title = f"{step}, disease\nF1 normal = {f1['normal']:.2f}, Alzheimer = {f1['Alzheimer disease']:.2f}"
    draw(row[0], pca_embeddings, cell_colors["disease"], f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)", f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)", f"PCA, {disease_title}")
    draw(row[1], umap_embeddings, cell_colors["disease"], "UMAP 1", "UMAP 2", f"UMAP, {disease_title}")
    for ax, column in zip(row[2:], fine_grained):
        draw(ax, umap_embeddings, cell_colors[column], "UMAP 1", "UMAP 2", f"UMAP, {step}\n{column} ({obs[column].nunique()} groups)")

for condition, color in colors.items():
    axes[0, 0].scatter([], [], color=color, s=100, label=f"{condition.capitalize()} ({obs['donor_key'][obs['disease'] == condition].nunique()} donors, {(obs['disease'] == condition).sum():,} cells)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=font_size, loc="outside upper center", ncols=2)
for ax, letter in zip(axes.flat, "abcdefghijklmnopqrstuvwxyz"):
    ax.text(-0.08, 1.08, letter, transform=ax.transAxes, fontsize=font_size + 8, fontweight="bold", va="bottom", ha="right")
fig.suptitle(f"Alzheimer disease features learned from single-cell RNA transcripts, brain, {obs['donor_key'].nunique()} donors, {len(obs):,} cells\n"
             "Each point is a cell, embedded by the model's latent representation of its transcriptome (UMAP of the first {number_of_components} PCs)",
             fontsize=font_size + 6)
plt.savefig(os.path.join(script_directory, f"{model_name}_latent_representations.pdf"), dpi=400, bbox_inches="tight")
plt.show()

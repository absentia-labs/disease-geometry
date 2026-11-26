"""
Extracting disease progression labels for every donor in the diseases we consider:
"""
import os, re, ast
import numpy as np
import pandas as pd
import anndata as ad
from tqdm import tqdm

# Paths and progression columns
metadata_path = "/home/lleger/Documents/absentia/disease_geometry/data/datasets_additional_obs.csv"
source_path = "/media/rohola/ssd_storage/primary/"
output_path = "/home/lleger/Documents/absentia/disease_geometry/data/donor_stages.pkl"

progression_columns = {
    "braak_stage": ["Braak.stage", "BraakStage", "Braak", "path_braak_lb"],
    "uicc_stage": ["uicc_stage"],
    "egfr": ["eGFR", "Baseline eGFR (ml/min/1.73m2) (Binned)", "eGFR_(ml/min/1.73m2)"],
}
diseases = {"Alzheimer disease": "braak_stage", "Parkinson disease": "braak_stage", "chronic kidney disease": "egfr",
            "lung adenocarcinoma": "uicc_stage", "squamous cell lung carcinoma": "uicc_stage"}

# Datasets with a progression column
datasets = pd.read_csv(metadata_path, index_col=0)
datasets["counts"] = datasets["counts"].apply(ast.literal_eval)
datasets["additional_obs"] = datasets["additional_obs"].apply(lambda obs: ast.literal_eval(obs) if isinstance(obs, str) else set())

dataset_ids = {}
for disease, progression in diseases.items():
    for _, dataset in datasets.iterrows():
        found = [column for column in progression_columns[progression] if column in dataset["additional_obs"]]
        if disease in dataset["counts"] and found:
            dataset_ids[(dataset["dataset_id"], disease)] = found[0]
print(pd.Series([disease for _, disease in dataset_ids]).value_counts())

# Raw label per donor from the source shards, with the cells counted per tissue and cell type
source_files = os.listdir(source_path)
rows = []
for (dataset_id, disease), column in tqdm(dataset_ids.items()):
    for shard in sorted(f for f in source_files if f.startswith(dataset_id + "_chunk")):
        adata = ad.read_h5ad(source_path + shard, backed="r")
        table = pd.DataFrame({"donor_id": adata.obs["donor_id"].astype(str).values, "cell_disease": adata.obs["disease"].astype(str).values,
                              "value": adata.obsm["extra"][column].astype(str).values, "tissue": adata.obs["tissue"].astype(str).values,
                              "cell_type": adata.obs["cell_type"].astype(str).values})
        adata.file.close()
        table = table[table["cell_disease"].isin([disease, "normal"])]
        rows.append(table.value_counts().rename("cells").reset_index().assign(dataset_id=dataset_id, disease=disease, column=column))

donor_columns = ["dataset_id", "disease", "column", "donor_id", "cell_disease", "value"]
counts = pd.concat(rows)
stages = counts.groupby(donor_columns, as_index=False)["cells"].sum()
for breakdown in ["tissue", "cell_type"]:  # one {name: cells} dict per row, largest first
    per_donor = counts.groupby(donor_columns + [breakdown])["cells"].sum().reset_index()
    per_donor = [(*key, dict(zip(group[breakdown], group["cells"].astype(int))))
                 for key, group in per_donor.sort_values("cells", ascending=False).groupby(donor_columns, sort=False)]
    stages = stages.merge(pd.DataFrame(per_donor, columns=donor_columns + [breakdown]), on=donor_columns, how="left")
stages["progression"] = stages["disease"].map(diseases)
stages.to_pickle(output_path)
print("datasets without source shards:", sorted({dataset_id for dataset_id, _ in dataset_ids} - set(stages["dataset_id"])))


# Homogenize to numerical stages
stages = pd.read_pickle(output_path)

for (disease, column), table in stages.groupby(["disease", "column"]):
    print(disease, "|", column)
    print(table.groupby(["cell_disease", "value"]).agg(n_donors=("donor_id", "nunique"), cells=("cells", "sum")).to_string(), "\n")

def to_stage(value):
    value = str(value).replace("Braak", "").replace("ml/min/1.73m2", "").strip()
    stages = {"0": 0, "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "III or IV": 3.5, "non-cancer": 0, "non cancer": 0}
    if value in stages: return float(stages[value])
    if re.fullmatch(r"\d+(\.\d+)?", value): return float(value)
    if re.fullmatch(r"\d+-\d+", value): return np.mean([float(bound) for bound in value.split("-")]) + 0.5
    return np.nan

stages["stage"] = stages["value"].map(to_stage)
stages.loc[(stages["progression"] == "uicc_stage") & (stages["cell_disease"] == "normal"), "stage"] = 0.0  # non-cancer
for progression in progression_columns:
    stages[progression] = stages["stage"].where(stages["progression"] == progression)
stages.to_pickle(output_path)

# Checks
missing = stages.assign(missing_cells=stages["cells"].where(stages["stage"].isna(), 0))
missing = missing.groupby("disease").agg(n_donors=("donor_id", "size"), missing_donors=("stage", lambda s: s.isna().sum()), cells=("cells", "sum"), missing_cells=("missing_cells", "sum"))
missing["% donors NaN"], missing["% cells NaN"] = (100 * missing["missing_donors"] / missing["n_donors"]).round(1), (100 * missing["missing_cells"] / missing["cells"]).round(1)
print(missing.to_string(), "\n")
print("values without a stage:", stages[stages["stage"].isna()].groupby(["disease", "value"])["cells"].sum().to_dict(), "\n")
print("donors with more than one stage:", (stages.groupby(["dataset_id", "donor_id"])["stage"].nunique() > 1).sum(), "\n")

for disease, table in stages.groupby("disease"):
    print(disease, "|", diseases[disease])
    print(table.groupby(["stage", "cell_disease"]).agg(n_donors=("donor_id", "nunique"), cells=("cells", "sum")).to_string(), "\n")


# Donors and cells per stage in train and test
stages = pd.read_pickle(output_path)
splits = {"train": "/home/lleger/Documents/cxg/primary_train_metadata/obs.pkl", "test": "/home/lleger/Documents/cxg/primary_test_sorted_metadata/obs.pkl"}
split_path = "/home/lleger/Documents/absentia/disease_geometry/data/donor_stage_splits.pkl"

stages["donor_key"] = stages["dataset_id"] + " & " + stages["donor_id"]
counts = []
for split, path in splits.items():
    obs = pd.read_pickle(path)[["dataset_id", "donor_key", "disease", "tissue", "cell_type"]]
    obs = obs[obs["dataset_id"].isin(stages["dataset_id"].unique())]
    counts.append(obs.groupby(["donor_key", "disease", "tissue", "cell_type"], observed=True).size().rename("cells").reset_index()
                  .rename(columns={"disease": "cell_disease"}).assign(split=split))  # one row per donor, tissue and cell type
counts = pd.concat(counts).astype({"donor_key": str, "cell_disease": str, "tissue": str, "cell_type": str})
split_stages = counts.merge(stages[["donor_key", "cell_disease", "disease", "progression", "stage"]], on=["donor_key", "cell_disease"], how="inner")
split_stages.to_pickle(split_path)

unmatched = counts.merge(stages[["donor_key", "cell_disease"]].drop_duplicates(), on=["donor_key", "cell_disease"], how="left", indicator=True).query("_merge == 'left_only'")
print("cells of these datasets without a stage row (other diseases):", unmatched.groupby("cell_disease")["cells"].sum().to_dict(), "\n")
print(split_stages.dropna(subset=["stage"]).groupby(["disease", "stage", "split"]).agg(n_donors=("donor_key", "nunique"), cells=("cells", "sum")).unstack("split").to_string())


# Figure
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

split_stages = pd.read_pickle("/home/lleger/Documents/absentia/disease_geometry/data/donor_stage_splits.pkl")
splits = ["train", "test"]
egfr_ceiling = 90  # eGFR above this goes into one "90+" bin
n_breakdown, max_name_length = 8, 20  # rows per tissue / cell type list, characters before "…"
inch_per_stage = 0.4  # panel width per stage, so bars have the same width in every panel

def stage_label(progression, stage):
    if progression == "braak_stage": return ["0", "I", "II", "III", "IV", "V", "VI"][int(stage)]
    if progression == "uicc_stage": return {0: "non-\ncancer", 1: "I", 2: "II", 3: "III", 3.5: "III/IV", 4: "IV"}[stage]
    return f"{egfr_ceiling}+" if stage >= egfr_ceiling else f"{int(stage // 10 * 10)}–{int(stage // 10 * 10 + 9)}"

def shorten(name):
    return name if len(name) <= max_name_length else name[:max_name_length - 1] + "…"

def breakdown_text(table, column):
    # train / test cells of the staged donors per tissue or cell type, top n_breakdown + the rest, numbers right-aligned (monospace)
    counts = table.groupby([column, "split"])["cells"].sum().unstack(fill_value=0).reindex(columns=splits, fill_value=0)
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
    rows = [(shorten(name), *values) for name, values in zip(counts.index[:n_breakdown], counts.values[:n_breakdown])]
    if len(counts) > n_breakdown: rows.append((f"+{len(counts) - n_breakdown} more", *counts.values[n_breakdown:].sum(axis=0)))
    widths = [max(len(f"{row[i]:,}") for row in rows) for i in (1, 2)]
    header = f"{column.replace('_', ' ').capitalize():<{max_name_length}} {'train':>{widths[0]}} / {'test':>{widths[1]}}"
    return "\n".join([header] + [f"{name:<{max_name_length}} {train:>{widths[0]},} / {test:>{widths[1]},}" for name, train, test in rows])

split_stages.loc[split_stages["progression"] == "egfr", "stage"] = split_stages.loc[split_stages["progression"] == "egfr", "stage"].clip(upper=egfr_ceiling)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": "Liberation Sans", "mathtext.fontset": "cm"})
fontsize = 12  # large relative to the small panels
titles = {"Alzheimer disease": "Alzheimer disease", "Parkinson disease": "Parkinson disease", "chronic kidney disease": "Chronic kidney disease",
          "lung adenocarcinoma": "Lung adenocarcinoma", "squamous cell lung carcinoma": "Squamous cell lung carcinoma"}
xlabels = {"braak_stage": "Braak stage", "uicc_stage": "UICC stage", "egfr": "eGFR (ml/min/1.73 m²), high → low"}

palette = ["#6944A3", "#4779BD", "#32BDB5", "#68BF73", "#B8D936", "#F1C52F", "#FF7A38", "#FF5B59", "#ED3D91", "#C63A91"]
split_colors = {"train": "#4779BD", "test":"#FF5B59"}
tables, orders = {}, {}
for disease in titles:
    table = split_stages[split_stages["disease"] == disease].dropna(subset=["stage"])
    progression = table["progression"].iloc[0]
    tables[disease] = table.assign(label=[stage_label(progression, s) for s in table["stage"]])
    orders[disease] = sorted(tables[disease]["label"].unique(), key=lambda l: table.loc[tables[disease]["label"] == l, "stage"].iloc[0], reverse=progression == "egfr")
rows = [["Alzheimer disease", "Parkinson disease", "chronic kidney disease"], ["lung adenocarcinoma", "squamous cell lung carcinoma"]]
row_stages = [[len(orders[disease]) for disease in row] for row in rows]
width = inch_per_stage * max(sum(stages) for stages in row_stages) + 2
fig = plt.figure(figsize=(width, 10), dpi=150, layout="constrained")
for subfig, row, stages, letters in zip(fig.subfigures(2, 1, hspace=0.03), rows, row_stages, ["abc", "de"]):
    spare = max(sum(stages) for stages in row_stages) - sum(stages)  # empty column keeps bar widths equal across rows
    axes = subfig.subplots(2, len(row) + (spare > 0), height_ratios=[1, 0.9], width_ratios=stages + ([spare] if spare else []))
    for column, (disease, letter) in enumerate(zip(row, letters)):
        ax, box_ax = axes[0, column], axes[1, column]
        table, order = tables[disease], orders[disease]
        progression = table["progression"].iloc[0]
        grouped = table.groupby(["label", "split"]).agg(n_donors=("donor_key", "nunique"), cells=("cells", "sum"))
        for offset, split in zip([-0.2, 0.2], splits):
            cells = [grouped["cells"].get((label, split), 0) for label in order]
            donors = [grouped["n_donors"].get((label, split), 0) for label in order]
            bars = ax.bar(np.arange(len(order)) + offset, cells, width=0.4, color=split_colors[split], edgecolor="k", linewidth=0.6, label=split.capitalize())
            for bar, n in zip(bars, donors):
                if n: ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.15, str(n), ha="center", va="bottom", fontsize=fontsize - 3)
        ax.set_yscale("log"); ax.set_ylim(10, 8 * grouped["cells"].max()); ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_xticks(range(len(order)), order, fontsize=fontsize - 1, rotation=45 if progression == "egfr" else 0)
        ax.set_xlabel(xlabels[progression], fontsize=fontsize)
        ax.set_ylabel("Cells", fontsize=fontsize)
        ax.yaxis.grid(True, color="#d9d9d9", lw=0.6); ax.set_axisbelow(True)
        n_train, n_test = (table.loc[table["split"] == s, "donor_key"].nunique() for s in splits)
        ax.text(-0.32, 1.02, letter, transform=ax.transAxes, ha="right", va="bottom", fontsize=fontsize + 2, fontweight="bold")  # clear of wide titles
        ax.set_title(f"{titles[disease]}\n{n_train} train / {n_test} test donors", fontsize=fontsize)
        box_ax.axis("off")
        box_ax.text(0, 1, breakdown_text(table, "tissue") + "\n\n" + breakdown_text(table, "cell_type"), transform=box_ax.transAxes, ha="left", va="top",
                    fontsize=fontsize - 4, family="DejaVu Sans Mono", linespacing=1.2, bbox=dict(boxstyle="round,pad=0.25", facecolor="#efefef", edgecolor="none"))
    if spare:  # train / test legend in the empty space of the short row
        for spare_ax in axes[:, -1]: spare_ax.axis("off")
        legend = axes[0, -1].legend(*axes[0, 0].get_legend_handles_labels(), loc="center", fontsize=fontsize, frameon=True,
                                    title="Split (numbers above bars: donors)", title_fontsize=fontsize - 1)
        legend.get_frame().set_facecolor("#efefef"); legend.get_frame().set_edgecolor("none")
fig.suptitle("Donors and cells per disease progression stage, train and test splits\n(disease and normal donors of the staged datasets)", fontsize=fontsize + 2)
fig.savefig("/home/lleger/Documents/absentia/disease_geometry/analysis/geodesics/progression_stage_counts.png", dpi=400, bbox_inches="tight")
plt.show()

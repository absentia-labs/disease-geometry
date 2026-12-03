"""Render the LuCA LUAD tables (results/*.csv) as LaTeX for the supplementary material.

Writes manuscript/supplementary_luca_tables.tex, which Supplementary_Material_revisions.tex \\input's.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "..", "manuscript", "supplementary_luca_tables.tex")

STAGES = ["I", "II", "III", "III or IV", "IV"]


def esc(s):
    return str(s).replace("_", r"\_").replace("&", r"\&")


def table(df, caption, label, colfmt, header):
    lines = [r"\begin{table}[h!]", r"\centering", r"\small", r"\resizebox{\textwidth}{!}{%", rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for row in df:
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}", ""]
    return "\n".join(lines)


def num(x, d=0):
    return "--" if pd.isna(x) else f"{x:,.{d}f}"


tex = []

# 1. summary by stage
s = pd.read_csv(f"{RES}/luca_luad_by_stage_summary.csv", index_col=0)
rows = []
for stage, r in s.iterrows():
    age = f"{num(r.age_median, 1)} ({num(r.age_q1, 1)}--{num(r.age_q3, 1)})" if r.age_missing_donors < r.donors else "--"
    smoke = "--" if r.smoking_unknown_donors >= r.donors else num(r.pct_ever_smoker_of_known) + r"\%"
    rows.append([esc(stage), num(r.donors), num(r.samples), num(r.studies), num(r.cells), num(r.cells_per_donor_median),
                 age, f"{num(r.age_missing_donors)}", num(r.pct_female_of_known) + r"\%", smoke])
tex.append(table(rows,
                 r"\textbf{LUAD donors in the LuCA atlas by UICC stage.} Age is the median (interquartile range) over donors with a recorded age; sex and smoking are percentages of donors with a recorded value (``ever smoker'' includes current and former smokers). The ``III or IV'' stratum is a single study (Wu \& Zhou 2021). The stage of one donor is missing and is not shown.",
                 "tab:luca_summary", "lrrrrrcrrr",
                 ["Stage", "Donors", "Samples", "Studies", "Cells", "Cells/donor", "Age", "Age missing", "Female", "Ever smoker"]))

# 1b. training / test status of the LUAD donors (donor-wise split reproduced from data/donor_covariates.pkl)
ts = pd.read_csv(f"{RES}/luca_luad_train_test_by_stage.csv")
names = {"train": "Training split", "test": "Test split", "not in corpus": "Not in corpus"}
rows = []
for st in ["train", "test", "not in corpus"]:
    sub = ts[ts.status == st].set_index("stage")
    rows.append([r"\multicolumn{5}{l}{\textit{%s}} \\" % names[st]])
    for stage in STAGES + ["all LUAD"]:
        if stage in sub.index:
            r_ = sub.loc[stage]
            rows.append([esc(stage), num(r_.donors), num(r_.samples), num(r_.studies), num(r_.cells_hf)])
lines = [r"\begin{table}[h!]", r"\centering", r"\small", r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Stage & Donors & Samples & Studies & Cells (LuCA subset) \\", r"\midrule"]
for row in rows:
    lines.append(row[0] if len(row) == 1 else " & ".join(row) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}",
          r"\caption{\textbf{Training and test status of the stage-annotated LUAD donors in LuCA.} The donor-wise split of the corpus was reproduced from \texttt{data/donor\_covariates.pkl} with the released code (seed 0, 70/30; 7,924 training and 3,554 test donors), and the 43 LuCA donors found in the public test shards are all assigned to the test split. ``Not in corpus'' donors have no cells in the filtered corpus and were not seen in training. The ``all LUAD'' row in the training split totals 96 donors: the 95 stage-annotated LUAD donors summed across stages I to IV ($35 + 11 + 7 + 14 + 28 = 95$) plus one LUAD donor without a UICC stage annotation (giving 151 total LUAD donors and 150 stage-annotated LUAD donors across LuCA).}",
          r"\label{tab:luca_split}", r"\end{table}", ""]
tex.append("\n".join(lines))

# 2. donors by study
d = pd.read_csv(f"{RES}/luca_luad_donors_by_study.csv", index_col=0)
rows = [[esc(i)] + [num(d.loc[i, st]) for st in STAGES] for i in d.index]
rows.append([r"\textbf{Total}"] + [num(d[st].sum()) for st in STAGES])
tex.append(table(rows, r"\textbf{LUAD donors by study and stage in LuCA.}", "tab:luca_study", "lrrrrr", ["Study"] + STAGES))

# 3. cells by sample origin and tissue
o = pd.read_csv(f"{RES}/luca_luad_cells_by_sample_origin.csv", index_col=0)
t = pd.read_csv(f"{RES}/luca_luad_cells_by_tissue.csv", index_col=0)
o.index = [("not annotated" if str(i) == "nan" else str(i)) for i in o.index]
rows = [[esc(i)] + [num(o.loc[i, st]) for st in STAGES] for i in o.index]
rows.append([r"\midrule"] + [""] * 5)
rows += [[esc(i)] + [num(t.loc[i, st]) for st in STAGES] for i in t.index]
body = table(rows, r"\textbf{LUAD cells in LuCA by sample origin (top) and tissue (bottom) and stage.} Most stage IV cells come from metastatic samples (brain, lymph node, pleural effusion, liver, adrenal), whereas stage I to III cells come predominantly from lung.",
             "tab:luca_site", "lrrrrr", ["Sample origin / tissue"] + STAGES)
tex.append(body.replace(r"\midrule" + " & " * 5 + r" \\", r"\midrule", 1).replace(r"\midrule \\", r"\midrule"))

# 4. cell types and assay
for name, cap, lab, first in [
    ("cells_by_cell_type", r"\textbf{LUAD cells in LuCA by cell type and stage.}", "tab:luca_celltype", "Cell type"),
    ("cells_by_assay", r"\textbf{LUAD cells in LuCA by assay and stage.}", "tab:luca_assay", "Assay"),
]:
    c = pd.read_csv(f"{RES}/luca_luad_{name}.csv", index_col=0)
    rows = [[esc(i)] + [num(c.loc[i, st]) for st in STAGES] for i in c.index]
    tex.append(table(rows, cap, lab, "lrrrrr", [first] + STAGES))

# 5. donor-level evaluation
r = pd.read_csv(f"{RES}/donor_level_stage_ordering.csv")
spaces = ["Polygene (ckpt 600k)", "Polygene (ckpt 1.5M)", "scANVI", "Raw expression", "UMAP"]
space_labels = {
    "Polygene (ckpt 600k)": "Polygene (pre-filter, checkpoint-600000)",
    "Polygene (ckpt 1.5M)": "Polygene (pre-filter, checkpoint-1500000)",
}
rows = []
for sub in r.subset.unique():
    rs = r[r.subset == sub]
    rows.append([r"\multicolumn{7}{l}{\textit{%s} (%d donors, %d studies)} \\" % (esc(sub), rs.n_donors.iloc[0], rs.n_studies.iloc[0])])
    for sp in spaces:
        x = rs[rs.space == sp].iloc[0]
        rows.append([esc(space_labels.get(sp, sp)), f"{x.rho_LODO:.2f}", f"[{x.ci_lo:.2f}, {x.ci_hi:.2f}]", f"{x.rho_LOSO:.2f}",
                     f"[{x.loso_lo:.2f}, {x.loso_hi:.2f}]", f"{x.partial_rho_within_study:.2f}", f"{x.auc_III_gt_II:.2f}"])
lines = [r"\begin{table}[h!]", r"\centering", r"\small", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Representation & $\rho$ & 95\% CI & $\rho_{\mathrm{LOSO}}$ & 95\% CI & Within-study $\rho$ & AUC(III$>$II) \\", r"\midrule"]
for row in rows:
    lines.append(row[0] if len(row) == 1 else " & ".join(row) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}",
          r"\caption{\textbf{Donor-level stage ordering in LuCA LUAD.} Each donor (at least 20 cells, stage I to IV) is represented by the mean of its cells' representation and scored by its projection onto the stage I to stage IV axis, computed with that donor left out (leave-one-donor-out). $\rho$ is the Spearman correlation between donor score and stage, with a bootstrap 95\% interval over donors (2,000 resamples); permutation $p$-values (1,000 permutations) are at most 0.024, except for raw expression (0.088) and UMAP (0.158) on tumor cells of primary lung samples. $\rho_{\mathrm{LOSO}}$ holds out entire studies when computing the axis. Within-study $\rho$ is the partial correlation after removing study means. AUC(III$>$II) is the probability that a stage III donor scores higher than a stage II donor. Subsets: all cells; tumor cells only; AT2 and malignant cells; primary lung tumor samples (tissue lung, origin tumor\_primary); and tumor cells of those samples. \texttt{Polygene (pre-filter, checkpoint-600000)} and \texttt{Polygene (pre-filter, checkpoint-1500000)} are pre-filter 71-disease checkpoints (\texttt{Louis-Alexandre/LUAD\_analysis}), distinct from the publicly released filtered-corpus \texttt{checkpoint-1700000} (\texttt{Louis-Alexandre/polygene\_large}; see Table~\ref{tab:model_provenance}).}",
          r"\label{tab:luca_donor}", r"\end{table}", ""]
tex.append("\n".join(lines))

# 6. held-out donors
h = pd.read_csv(f"{RES}/donor_level_heldout_stage_ordering.csv")
spaces = ["Polygene (ckpt 600k)", "Polygene (ckpt 1.5M)", "scANVI", "Raw expression", "UMAP"]
lines = [r"\begin{table}[h!]", r"\centering", r"\small", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llcccc}", r"\toprule",
         r"Subset & Representation & Held-out donors $\rho$ [95\% CI] & Test split only $\rho$ [95\% CI] & Seen in training $\rho$ [95\% CI] \\", r"\midrule"]
def cell(x):
    return f"{x.rho:.2f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}]"
for sub in h.subset.unique():
    hs = h[h.subset == sub]
    n = {g: hs[hs.group == g].n_donors.iloc[0] for g in hs.group.unique()}
    lines.append(r"\multicolumn{5}{l}{\textit{%s}} \\" % (esc(sub)))
    lines.append(r"\multicolumn{2}{l}{\hspace{1em}number of donors} & %d & %d & %d \\" % (n["held-out (test + not in corpus)"], n["test split only"], n["seen in training (LODO)"]))
    for sp in spaces:
        r_ = hs[hs.space == sp]
        g = lambda name: cell(r_[r_.group == name].iloc[0])
        lines.append(" & ".join(["", esc(space_labels.get(sp, sp)), g("held-out (test + not in corpus)"), g("test split only"), g("seen in training (LODO)")]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}}",
          r"\caption{\textbf{Stage ordering for LUAD donors not seen in training.} The stage I to stage IV axis is computed from donors in the training split only, and held-out donors (test split and donors not in the corpus, with at least 20 cells) are scored on it. Seen donors are scored leave-one-donor-out among training donors. Spearman $\rho$ with stage I to IV and bootstrap 95\% intervals over donors. Numbers of donors by stage are in \texttt{results/donor\_level\_heldout\_stage\_ordering.csv}. Checkpoint naming follows Table~\ref{tab:model_provenance}.}",
          r"\label{tab:luca_heldout}", r"\end{table}", ""]
tex.append("\n".join(lines))

with open(OUT, "w") as f:
    f.write("% Generated by analysis/progression/06_make_supplement_tex.py; do not edit by hand.\n")
    f.write("\n".join(tex))
print("wrote", os.path.normpath(OUT))

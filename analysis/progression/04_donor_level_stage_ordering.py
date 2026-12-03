"""Donor-level evaluation of stage ordering along the stage I -> stage IV axis (Referee 1, Comment 5).

Unit of inference: the LUAD donor (UICC stage is constant within a donor in LuCA). Each donor is represented by the mean of
its cells' representation. For a held-out donor the axis is built from the OTHER donors only: a = mean(stage IV donors) -
mean(stage I donors), and the donor is placed at t = (m - mean_I) . a / |a|^2. Stage labels of the held-out donor (or, in the
leave-one-study-out variant, of its whole study) therefore never define the path it is scored on. Donors of stage II and III
never define the axis in any variant.

Statistics: Spearman rho between t and ordinal stage (I-IV); 95% CI by bootstrap over donors; permutation P value (stage labels
shuffled among donors, whole pipeline recomputed); within-study partial rho (study fixed effects removed from both ranks).
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

SCRATCH = os.environ.get("DG_SCRATCH", os.path.expanduser("~/.cache/dg_scratch"))
D = f"{SCRATCH}/donor_means"
MIN_CELLS = 20
N_BOOT, N_PERM = 2000, 1000
SPACES = {"pg600k": "Polygene (ckpt 600k)", "pg1500k": "Polygene (ckpt 1.5M)", "scANVI": "scANVI", "raw": "Raw expression", "umap": "UMAP"}
SUBSETS = {"all": "all cells", "tumor": "tumor cells only", "at2_malignant": "AT2 + malignant",
           "lung_primary": "primary lung tumor samples", "lung_primary_tumor": "primary lung, tumor cells"}
STAGE = {"I": 1, "II": 2, "III": 3, "IV": 4}

donors = pd.read_csv(f"{D}/donors.csv", index_col=0)


def lodo_t(M, stage, exclude):
    """exclude[j]: boolean mask over donors that may not contribute to the axis used for donor j."""
    t = np.full(len(M), np.nan)
    for j in range(len(M)):
        keep = ~exclude[j]
        low, high = keep & (stage == 1), keep & (stage == 4)
        a = M[high].mean(0) - M[low].mean(0)
        t[j] = (M[j] - M[low].mean(0)) @ a / (a @ a)
    return t


def lodo_t_fast(M, stage):
    """Vectorised leave-one-donor-out version (identical result to lodo_t with exclude = identity)."""
    low, high = (stage == 1).astype(float), (stage == 4).astype(float)
    mean_low = (M.T @ low)[None] - low[:, None] * M
    mean_low /= (low.sum() - low)[:, None]
    mean_high = (M.T @ high)[None] - high[:, None] * M
    mean_high /= (high.sum() - high)[:, None]
    a = mean_high - mean_low
    return ((M - mean_low) * a).sum(1) / (a * a).sum(1)


def partial_rho(t, stage, study):
    """Spearman correlation after removing study fixed effects from both ranks."""
    def residual(x):
        x = rankdata(x).astype(float)
        for s in np.unique(study):
            x[study == s] -= x[study == s].mean()
        return x
    return np.corrcoef(residual(t), residual(stage))[0, 1]


def boot_ci(statistic, n, rng):
    values = [statistic(rng.randint(0, n, n)) for _ in range(N_BOOT)]
    return np.nanpercentile(values, [2.5, 97.5])


rows, by_stage = [], []
for subset, subset_label in SUBSETS.items():
    for space, space_label in SPACES.items():
        M_all = np.load(f"{D}/{subset}__{space}.npy").astype(np.float64)
        ok = donors.stage.isin(STAGE) & (donors[f"n_cells_{subset}"] >= MIN_CELLS) & ~np.isnan(M_all).any(1)
        d = donors[ok]
        M, stage, study = M_all[ok.to_numpy()], d.stage.map(STAGE).to_numpy(), d.study.to_numpy()
        n = len(d)
        rng = np.random.RandomState(0)

        t = lodo_t_fast(M, stage)
        t_check = lodo_t(M, stage, np.eye(n, dtype=bool)) if n < 400 and M.shape[1] < 300 else t
        assert np.allclose(t, t_check)
        rho = spearmanr(t, stage)[0]
        lo, hi = boot_ci(lambda i: spearmanr(t[i], stage[i])[0], n, rng)
        null = []
        for _ in range(N_PERM):
            permuted = rng.permutation(stage)
            null.append(spearmanr(lodo_t_fast(M, permuted), permuted)[0])
        p_perm = (1 + np.sum(np.array(null) >= rho)) / (1 + N_PERM)

        same_study = study[:, None] == study[None, :]
        t_loso = lodo_t(M, stage, same_study)
        rho_loso = spearmanr(t_loso, stage)[0]
        lo2, hi2 = boot_ci(lambda i: spearmanr(t_loso[i], stage[i])[0], n, rng)
        partial = partial_rho(t, stage, study)
        partial_loso = partial_rho(t_loso, stage, study)

        # intermediate stages only (II vs III never define the axis): AUC of III > II
        mid = np.isin(stage, [2, 3])
        a_, b_ = t[stage == 3], t[stage == 2]
        auc = np.mean([(x > y) + 0.5 * (x == y) for x in a_ for y in b_])
        rows.append(dict(subset=subset_label, space=space_label, n_donors=n, n_studies=len(set(study)),
                         rho_LODO=rho, ci_lo=lo, ci_hi=hi, p_perm=p_perm,
                         rho_LOSO=rho_loso, loso_lo=lo2, loso_hi=hi2,
                         partial_rho_within_study=partial, partial_rho_LOSO=partial_loso, auc_III_gt_II=auc))
        by_stage.append(pd.DataFrame({"subset": subset_label, "space": space_label, "stage": stage, "t": t}).groupby(["subset", "space", "stage"]).t.mean().unstack())
        print(f"{subset_label:18s} {space_label:22s} n={n:3d} rho={rho:5.2f} [{lo:5.2f},{hi:5.2f}] p={p_perm:.3f} | "
              f"LOSO rho={rho_loso:5.2f} [{lo2:5.2f},{hi2:5.2f}] | within-study partial rho={partial:5.2f} (LOSO {partial_loso:5.2f}) | AUC(III>II)={auc:.2f}", flush=True)

result = pd.DataFrame(rows)
result.to_csv(f"{SCRATCH}/donor_level_stage_ordering.csv", index=False)
pd.concat(by_stage).to_csv(f"{SCRATCH}/donor_level_mean_t_by_stage.csv")
print("\nMean t by stage (LODO):")
print(pd.concat(by_stage).round(2).to_string())

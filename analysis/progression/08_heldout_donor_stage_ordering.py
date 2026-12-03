"""Stage ordering restricted to LuCA LUAD donors that Polygene did not see in training (Referee 1, Comments 4 and 5).

Donor status comes from 07_train_test_status.py (donor-wise split reproduced from data/donor_covariates.pkl):
  train          donors whose cells were in the training split of the polygene_large corpus
  test           donors assigned to the test split
  not in corpus  donors absent from the filtered corpus (their dataset/labels did not pass the filters, or only non-primary copies)
"Held-out" = test + not in corpus.

Design: the stage I -> IV axis is built from TRAIN donors only (a = mean(IV) - mean(I)). Held-out donors are scored on it,
t = (m - mean_I) . a / |a|^2, so neither their stage labels nor their cells define the path. Spearman rho with stage I-IV,
bootstrap CI over donors, permutation P (stage shuffled among held-out donors). For seen donors the usual leave-one-donor-out
score within train donors is used, for comparison.

CAVEAT: the embeddings come from checkpoint-600000 / -1500000 of the Fig. 6 run. The split reproduced here is the one shipped
with the released corpus code (seed 0, 70/30); whether that run used exactly this assignment must be confirmed by the authors.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCRATCH = os.environ.get("DG_SCRATCH", os.path.expanduser("~/.cache/dg_scratch"))
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
D = f"{SCRATCH}/donor_means"
MIN_CELLS, N_BOOT, N_PERM = 20, 2000, 2000
SPACES = {"pg600k": "Polygene (ckpt 600k)", "pg1500k": "Polygene (ckpt 1.5M)", "scANVI": "scANVI", "raw": "Raw expression", "umap": "UMAP"}
SUBSETS = {"all": "all cells", "tumor": "tumor cells only", "lung_primary": "primary lung tumor samples"}
STAGE = {"I": 1, "II": 2, "III": 3, "IV": 4}

donors = pd.read_csv(f"{D}/donors.csv", index_col=0)
status = pd.read_csv(f"{RES}/luca_donor_train_test_status.csv").set_index("donor_id").status
donors["status"] = status.reindex(donors.index)
assert donors.status.notna().all()


def score_heldout(M, stage, is_train, is_eval):
    low, high = is_train & (stage == 1), is_train & (stage == 4)
    m_low = M[low].mean(0)
    a = M[high].mean(0) - m_low
    return (M[is_eval] - m_low) @ a / (a @ a)


def score_lodo_within(M, stage, idx):
    """Leave-one-donor-out inside the set idx (boolean mask)."""
    out = []
    for j in np.flatnonzero(idx):
        keep = idx.copy()
        keep[j] = False
        low, high = keep & (stage == 1), keep & (stage == 4)
        a = M[high].mean(0) - M[low].mean(0)
        out.append((M[j] - M[low].mean(0)) @ a / (a @ a))
    return np.array(out)


def boot(t, s, rng):
    n = len(t)
    v = [spearmanr(t[i], s[i])[0] for i in (rng.randint(0, n, n) for _ in range(N_BOOT))]
    return np.nanpercentile(v, [2.5, 97.5])


rows = []
for subset, sl in SUBSETS.items():
    for space, spl in SPACES.items():
        M_all = np.load(f"{D}/{subset}__{space}.npy").astype(np.float64)
        ok = (donors.stage.isin(STAGE) & (donors[f"n_cells_{subset}"] >= MIN_CELLS) & ~np.isnan(M_all).any(1)).to_numpy()
        d, M = donors[ok], M_all[ok]
        stage = d.stage.map(STAGE).to_numpy()
        train = (d.status == "train").to_numpy()
        for group, mask in [("held-out (test + not in corpus)", (d.status != "train").to_numpy()),
                            ("test split only", (d.status == "test").to_numpy()),
                            ("seen in training (LODO)", train)]:
            rng = np.random.RandomState(0)
            s = stage[mask]
            t = score_lodo_within(M, stage, train) if "LODO" in group else score_heldout(M, stage, train, mask)
            rho = spearmanr(t, s)[0]
            lo, hi = boot(t, s, rng)
            null = [spearmanr(t, rng.permutation(s))[0] for _ in range(N_PERM)]
            p = (1 + np.sum(np.array(null) >= rho)) / (1 + N_PERM)
            c = {k: int((s == k).sum()) for k in (1, 2, 3, 4)}
            rows.append(dict(subset=sl, space=spl, group=group, n_donors=len(s), n_I=c[1], n_II=c[2], n_III=c[3], n_IV=c[4],
                             n_studies=d[mask].study.nunique(), rho=rho, ci_lo=lo, ci_hi=hi, p_perm=p))
            print(f"{sl:26s} {spl:22s} {group:32s} n={len(s):3d} (I/II/III/IV={c[1]}/{c[2]}/{c[3]}/{c[4]}) "
                  f"rho={rho:5.2f} [{lo:5.2f},{hi:5.2f}] p={p:.3f}", flush=True)

pd.DataFrame(rows).to_csv(f"{RES}/donor_level_heldout_stage_ordering.csv", index=False)

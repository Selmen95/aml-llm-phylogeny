"""Step 3b - phylogeny score on the 27 models only (human leaf removed).

By construction the human profile is the origin and sits at distance 5 from every model in the reference tree,
so one may ask whether that leaf inflates the agreement score. This script answers it from the pairwise machine
distances saved by step 3 (data/processed/pair_distances_*.csv), in a few seconds, without recomputing features:
UPGMA on the 27 x 27 distance matrix, cophenetic Spearman vs truth_distance, 2,000-permutation null.
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from common import GEN_NAMES, PROC, rng, save_json, truth_distance

N_PERM = 2000
TRUTH = np.array([[truth_distance(a, b) for b in GEN_NAMES] for a in GEN_NAMES], float)
idx = {s: i for i, s in enumerate(GEN_NAMES)}
out = {"n_models": len(GEN_NAMES), "n_perm": N_PERM}
for tag in ["semantic", "style", "main"]:
    pairs = pd.read_csv(PROC / f"pair_distances_{tag}.csv")
    D = np.zeros((len(GEN_NAMES), len(GEN_NAMES)))
    for a, b, d in pairs[["a", "b", "dist"]].itertuples(index=False):
        D[idx[a], idx[b]] = D[idx[b], idx[a]] = d
    coph = cophenet(linkage(squareform(D, checks=False), "average"))
    rho = spearmanr(coph, squareform(TRUTH)).correlation
    g = rng(13)
    null = np.array([spearmanr(coph, squareform(TRUTH[np.ix_(p, p)])).correlation
                     for p in (g.permutation(len(GEN_NAMES)) for _ in range(N_PERM))])
    out[tag] = {"coph_vs_truth_spearman": rho, "coph_perm_p": float((1 + (null >= rho).sum()) / (1 + N_PERM))}
    print(tag, round(rho, 3), out[tag]["coph_perm_p"])
save_json(out, "03b_no_human.json")

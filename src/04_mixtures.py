"""Step 4 - Gaussian mixtures and model-order selection.

A. Synthetic benchmark: do BIC / AIC / ICL / silhouette recover the true K, for well-specified (Gaussian) and
   misspecified (heavy-tailed Student-t) clusters, at several separations?
B. Real texts: GMM on the (PCA-reduced) text representations, with and without human-centring.
   Which K does each criterion pick, and do the clusters follow the generator, the lineage or the domain?
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture

from common import FIG, HUMAN, LINEAGE, PROC, SEED, rng, save_json
from textfeat import human_centre, load_blocks, main_subset, standardise_blocks


def criteria(X, gm, labels, sil_sample=3000, seed=SEED):
    n = len(X)
    bic, aic = gm.bic(X), gm.aic(X)
    tau = gm.predict_proba(X)
    ent = -(tau * np.log(np.clip(tau, 1e-300, None))).sum()
    icl = bic + 2 * ent
    k = len(np.unique(labels))
    sil = silhouette_score(X, labels, sample_size=min(sil_sample, n), random_state=seed) if k > 1 else np.nan
    return {"BIC": bic, "AIC": aic, "ICL": icl, "silhouette": sil}


def scan(X, ks, cov="full", seed=SEED, n_init=2):
    rows = []
    for k in ks:
        gm = GaussianMixture(k, covariance_type=cov, n_init=n_init, random_state=seed, reg_covar=1e-4,
                             max_iter=300).fit(X)
        lab = gm.predict(X)
        rows.append({"k": k, **criteria(X, gm, lab), "labels": lab})
    return rows


def pick(rows):
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "labels"} for r in rows])
    return {"BIC": int(df.loc[df.BIC.idxmin(), "k"]), "AIC": int(df.loc[df.AIC.idxmin(), "k"]),
            "ICL": int(df.loc[df.ICL.idxmin(), "k"]), "silhouette": int(df.loc[df.silhouette.idxmax(), "k"])}, df


# ------------------------------------------------------------------ A. synthetic benchmark
def make_mixture(k, sep, dist, n=1500, d=8, g=None):
    centers = g.normal(size=(k, d)) * sep
    lab = g.integers(0, k, n)
    if dist == "gauss":
        noise = g.normal(size=(n, d))
    else:  # Student-t with 3 dof, rescaled to unit variance
        noise = g.standard_t(3, size=(n, d)) / np.sqrt(3.)
    return centers[lab] + noise, lab


synth = []
g = rng(100)
for dist in ["gauss", "student_t3"]:
    for k_true in [3, 6, 10]:
        for sep in [1.0, 2.0, 4.0]:
            for rep in range(3):
                X, _ = make_mixture(k_true, sep, dist, g=g)
                ks = list(range(1, 2 * k_true + 5))
                picked, _ = pick(scan(X, ks, n_init=1, seed=rep))
                for crit, kh in picked.items():
                    synth.append({"dist": dist, "k_true": k_true, "sep": sep, "rep": rep, "criterion": crit,
                                  "k_hat": kh, "abs_err": abs(kh - k_true), "exact": kh == k_true})
    print("synthetic", dist, "done", flush=True)
synth = pd.DataFrame(synth)
synth.to_csv(PROC / "mixture_synthetic.csv", index=False)
syn_summary = synth.groupby(["dist", "sep", "criterion"]).agg(exact=("exact", "mean"), mae=("abs_err", "mean"),
                                                               bias=("k_hat", "mean")).reset_index()
syn_summary["bias"] = synth.assign(b=synth.k_hat - synth.k_true).groupby(["dist", "sep", "criterion"])["b"].mean().values

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, dist in zip(axes, ["gauss", "student_t3"]):
    s = syn_summary[syn_summary.dist == dist]
    for crit, c in zip(["BIC", "AIC", "ICL", "silhouette"], ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]):
        t = s[s.criterion == crit]
        ax.plot(t.sep, t.bias, "o-", label=crit, color=c)
    ax.axhline(0, color="k", lw=.8)
    ax.set_title({"gauss": "Gaussian clusters (well specified)", "student_t3": "Student-t(3) clusters (misspecified)"}[dist],
                 fontsize=9)
    ax.set_xlabel("cluster separation")
axes[0].set_ylabel("mean (K_hat - K_true)")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "fig_k_selection_synthetic.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ B. real texts
df, blocks = load_blocks("corpus", False)
m = main_subset(df)
df = df[m].reset_index(drop=True)
Zs = standardise_blocks({k: v[m] for k, v in blocks.items()})
src, dom = df["source"].to_numpy(), df["domain"].to_numpy()
lin = np.array([LINEAGE[s] for s in src])
real = {}
curves = {}
for variant in ["raw", "human_centred"]:
    X = Zs["combined"]
    if variant == "human_centred":
        X = human_centre(X, dom, src == HUMAN)
    Xp = PCA(20, random_state=SEED).fit_transform(X)
    rows = scan(Xp, [2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40], cov="full")
    picked, table = pick(rows)
    curves[variant] = table
    agree = []
    for r in rows:
        agree.append({"k": r["k"],
                      "NMI_source": normalized_mutual_info_score(src, r["labels"]),
                      "NMI_lineage": normalized_mutual_info_score(lin, r["labels"]),
                      "NMI_domain": normalized_mutual_info_score(dom, r["labels"]),
                      "ARI_lineage": adjusted_rand_score(lin, r["labels"]),
                      "ARI_domain": adjusted_rand_score(dom, r["labels"])})
    agree = pd.DataFrame(agree)
    real[variant] = {"picked_k": picked, "agreement": agree.to_dict(orient="records"),
                     "criteria": table.to_dict(orient="records")}
    print(variant, picked, flush=True)
    print(agree.round(3).to_string(), flush=True)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, variant in zip(axes, ["raw", "human_centred"]):
    a = pd.DataFrame(real[variant]["agreement"])
    for col, c in zip(["NMI_domain", "NMI_lineage", "NMI_source"], ["#7f7f7f", "#d62728", "#1f77b4"]):
        ax.plot(a.k, a[col], "o-", label=col.replace("NMI_", "NMI with "), color=c)
    for crit, ls in zip(["BIC", "ICL", "silhouette"], ["--", ":", "-."]):
        ax.axvline(real[variant]["picked_k"][crit], color="k", ls=ls, lw=.8, label=f"K chosen by {crit}")
    ax.set_title({"raw": "Raw representation", "human_centred": "Human-centred (domain removed)"}[variant], fontsize=9)
    ax.set_xlabel("number of mixture components K")
    ax.set_ylim(0, 1)
axes[0].set_ylabel("normalised mutual information")
axes[1].legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig_gmm_real.png", dpi=200)
plt.close(fig)

save_json({"synthetic_summary": syn_summary.to_dict(orient="records"),
           "synthetic_exact_rate": synth.groupby(["dist", "criterion"])["exact"].mean().unstack().to_dict(),
           "real": real}, "04_mixtures.json")

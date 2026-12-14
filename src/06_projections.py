"""Step 6 - dimension reduction & visualisation: PCA, t-SNE, UMAP.

Question: are the 'clusters' we see in 2-D real? We measure, on a stratified sample of texts,
(i) trustworthiness of the embedding (neighbourhood preservation), and
(ii) k-NN label accuracy in 2-D vs in the full space, for three labels: domain, lineage, source.
A large drop (or gain) tells us what the picture over- or under-sells.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

from common import FIG, HUMAN, LINEAGE, LINEAGE_COLORS, ORDER, PROC, SEED, save_json
from textfeat import human_centre, load_blocks, main_subset, standardise_blocks

df, blocks = load_blocks("corpus", False)
m = main_subset(df)
df = df[m].reset_index(drop=True)
Zs = standardise_blocks({k: v[m] for k, v in blocks.items()})
src, dom = df["source"].to_numpy(), df["domain"].to_numpy()

# stratified sample: up to 120 texts per source
idx = np.sort(np.concatenate([rng_.choice(np.where(src == s)[0], min((src == s).sum(), 120), replace=False)
                              for s, rng_ in zip(ORDER, [np.random.default_rng(SEED + i) for i in range(len(ORDER))])]))
labels = {"domain": dom[idx], "lineage": np.array([LINEAGE[s] for s in src[idx]]), "source": src[idx]}


def knn_acc(X, y):
    return float(cross_val_score(KNeighborsClassifier(10), X, y, cv=5).mean())


out = {}
emb2d = {}
for variant in ["raw", "human_centred"]:
    X = Zs["combined"]
    if variant == "human_centred":
        X = human_centre(X, dom, src == HUMAN)
    X = PCA(50, random_state=SEED).fit_transform(X)[idx]
    maps = {"PCA": PCA(2, random_state=SEED).fit_transform(X),
            "t-SNE": TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(X),
            "UMAP": umap.UMAP(n_neighbors=15, min_dist=.1, random_state=SEED,
                              compatibility_layout=True).fit_transform(X)}
    res = {"full_space_knn": {k: knn_acc(X, y) for k, y in labels.items()},
           "majority_baseline": {k: float(pd.Series(y).value_counts(normalize=True).iloc[0]) for k, y in labels.items()}}
    for name, Y in maps.items():
        res[name] = {"trustworthiness": float(trustworthiness(X, Y, n_neighbors=10)),
                     "knn": {k: knn_acc(Y, y) for k, y in labels.items()}}
    out[variant] = res
    emb2d[variant] = maps
    print(variant, res, flush=True)

# --- figure: 2 x 3 panels (variant x method), coloured by lineage; plus domain-coloured raw UMAP
fig, axes = plt.subplots(2, 3, figsize=(11, 7))
for r, variant in enumerate(["raw", "human_centred"]):
    for c, name in enumerate(["PCA", "t-SNE", "UMAP"]):
        ax = axes[r, c]
        Y = emb2d[variant][name]
        for lab in LINEAGE_COLORS:
            mk = labels["lineage"] == lab
            ax.scatter(Y[mk, 0], Y[mk, 1], s=2, alpha=.5, color=LINEAGE_COLORS[lab], label=lab)
        t = out[variant][name]
        ax.set_title(f"{name} - {variant.replace('_', '-')}\ntrust={t['trustworthiness']:.2f}  "
                     f"kNN lineage={t['knn']['lineage']:.2f}  domain={t['knn']['domain']:.2f}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
axes[0, 0].legend(markerscale=5, fontsize=6, loc="best")
fig.tight_layout()
fig.savefig(FIG / "fig_projections.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(4.5, 4))
Y = emb2d["raw"]["UMAP"]
for d in np.unique(labels["domain"]):
    mk = labels["domain"] == d
    ax.scatter(Y[mk, 0], Y[mk, 1], s=2, alpha=.5, label=d)
ax.legend(markerscale=5, fontsize=6)
ax.set_title("UMAP of raw representation, coloured by DOMAIN", fontsize=9)
ax.set_xticks([])
ax.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "fig_umap_domain.png", dpi=200)
plt.close(fig)

# --- map of the 28 source profiles (PCA of the human-centred profiles)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
out["profile_pca_explained"] = {}
for ax, rep in zip(axes, ["semantic", "style"]):
    P = np.load(PROC / f"profiles_{rep}.npy")
    pca = PCA(2, random_state=SEED).fit(P)
    Q = pca.transform(P)
    for i, s in enumerate(ORDER):
        ax.scatter(*Q[i], color=LINEAGE_COLORS[LINEAGE[s]], s=40, marker="*" if s == HUMAN else "o")
        ax.annotate(s, Q[i], fontsize=7, xytext=(3, 3), textcoords="offset points", color=LINEAGE_COLORS[LINEAGE[s]])
    ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.0f}% var.)")
    ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.0f}% var.)")
    ax.set_title(f"{rep.capitalize()} profiles of the 28 sources (human = origin)", fontsize=10)
    out["profile_pca_explained"][rep] = pca.explained_variance_ratio_.tolist()
fig.tight_layout()
fig.savefig(FIG / "fig_source_map.png", dpi=200)
plt.close(fig)
out["n_points"] = int(len(idx))
save_json(out, "06_projections.json")

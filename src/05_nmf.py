"""Step 5 - Non-negative Matrix Factorisation: interpretable 'dialects' of the generators.

Approach 1 (expected to fail, kept on purpose): NMF on the text x word TF-IDF matrix -> components = topics/domains.
Approach 2: NMF on the source x word matrix built from *domain-general* words only (words used in >= 8 of the 10
            domains), each source's word distribution being averaged over domains. Components are then shared
            writing habits ('dialects'); W tells how much each generator uses each dialect.
Model order K is chosen by the consensus/cophenetic criterion of Brunet et al. (2004) + reconstruction error.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import normalized_mutual_info_score

from common import FIG, HUMAN, LINEAGE, LINEAGE_COLORS, ORDER, PROC, SEED, save_json, truth_distance
from textfeat import main_subset

df = pd.read_parquet(PROC / "corpus.parquet")
df = df[main_subset(df)].reset_index(drop=True)
src, dom = df["source"].to_numpy(), df["domain"].to_numpy()
TOKEN = r"(?u)\b\w+\b|[^\w\s]"

# ------------------------------------------------------------- approach 1: text-level NMF on TF-IDF
tf = TfidfVectorizer(token_pattern=TOKEN, lowercase=True, min_df=5, max_features=8000, sublinear_tf=True)
Xt = tf.fit_transform(df["text_clean"])
nmf1 = NMF(10, init="nndsvda", random_state=SEED, max_iter=400).fit(Xt)
Wt = nmf1.transform(Xt)
dominant = Wt.argmax(1)
vocab1 = np.array(tf.get_feature_names_out())
approach1 = {"NMI_dominant_vs_domain": normalized_mutual_info_score(dom, dominant),
             "NMI_dominant_vs_source": normalized_mutual_info_score(src, dominant),
             "NMI_dominant_vs_lineage": normalized_mutual_info_score([LINEAGE[s] for s in src], dominant),
             "top_words": [list(vocab1[np.argsort(-h)[:8]]) for h in nmf1.components_]}
print("approach 1", {k: round(v, 3) for k, v in approach1.items() if k.startswith("NMI")}, flush=True)

# ------------------------------------------------------------- approach 2: source x domain-general words
cv = CountVectorizer(token_pattern=TOKEN, lowercase=True, min_df=10)
C = cv.fit_transform(df["text_clean"]).tocsr()
vocab = np.array(cv.get_feature_names_out())
present = np.zeros((len(np.unique(dom)), len(vocab)), bool)
for i, d in enumerate(np.unique(dom)):
    present[i] = np.asarray((C[dom == d] > 0).sum(0)).ravel() >= 3
general = present.sum(0) >= 8
C, vocab = C[:, general], vocab[general]
print("domain-general vocabulary:", len(vocab), flush=True)

F = np.zeros((len(ORDER), len(vocab)))
for i, s in enumerate(ORDER):
    rows = []
    for d in np.unique(dom[src == s]):
        cnt = np.asarray(C[(src == s) & (dom == d)].sum(0)).ravel()
        rows.append(cnt / cnt.sum())
    F[i] = np.mean(rows, 0)
# enrichment-weighted matrix: relative frequency x idf-like weight, so that very common tokens do not dominate
w = np.log(1 + F.mean(0).max() / (F.mean(0) + 1e-9))
M = F * w
M /= M.sum(1, keepdims=True)


def consensus(M, k, runs=30):
    n = M.shape[0]
    cons = np.zeros((n, n))
    errs, Hs = [], []
    for r in range(runs):
        model = NMF(k, init="random", random_state=SEED + r, max_iter=2000, tol=1e-6)
        W = model.fit_transform(M)
        errs.append(model.reconstruction_err_)
        Hs.append(model.components_ / (np.linalg.norm(model.components_, axis=1, keepdims=True) + 1e-12))
        a = W.argmax(1)
        cons += a[:, None] == a[None, :]
    cons /= runs
    Zc = linkage(squareform(1 - cons, checks=False), "average")
    rho = np.corrcoef(cophenet(Zc), squareform(1 - cons, checks=False))[0, 1]
    # stability of the components themselves: mean matched cosine between runs and run 0
    sims = []
    for H in Hs[1:]:
        S = Hs[0] @ H.T
        ri, ci = linear_sum_assignment(-S)
        sims.append(S[ri, ci].mean())
    return rho, float(np.mean(errs)), float(np.mean(sims))


ks = list(range(2, 11))
order_sel = []
for k in ks:
    rho, err, stab = consensus(M, k)
    order_sel.append({"k": k, "cophenetic": rho, "recon_err": err, "component_stability": stab})
    print("K", k, round(rho, 3), round(err, 4), round(stab, 3), flush=True)
order_sel = pd.DataFrame(order_sel)
# Brunet: pick the largest K before the first marked drop of the cophenetic coefficient; we use the K maximising
# cophenetic x stability among K >= 3 (documented in the report).
score = order_sel["cophenetic"] * order_sel["component_stability"]
k_best = int(order_sel.loc[order_sel["k"] >= 3].assign(s=score).sort_values("s", ascending=False)["k"].iloc[0])

model = NMF(k_best, init="nndsvda", random_state=SEED, max_iter=5000, tol=1e-7)
W = model.fit_transform(M)
H = model.components_
Wn = W / W.sum(1, keepdims=True)
# top words of each component, ranked by specificity (weight in this component relative to the others)
spec = H / (H.sum(0, keepdims=True) + 1e-12) * np.log1p(H / (H.mean(1, keepdims=True) + 1e-12))
top_words = [list(vocab[np.argsort(-spec[j])[:12]]) for j in range(k_best)]

# tree from NMF loadings vs truth
Pn = Wn
Zw = linkage(pdist(Pn, "cosine"), "average")
truth = np.array([[truth_distance(a, b) for b in ORDER] for a in ORDER], float)
coph_w = cophenet(Zw)
rho_tree = spearmanr(coph_w, squareform(truth)).correlation
_g = np.random.default_rng(SEED + 21)
_null = np.array([spearmanr(coph_w, squareform(truth[np.ix_(p, p)])).correlation
                  for p in (_g.permutation(len(ORDER)) for _ in range(2000))])
rho_tree_p = float((1 + (_null >= rho_tree).sum()) / 2001)

# signature words of each lineage: smoothed log-ratio vs human (domain-averaged frequencies)
hum = F[ORDER.index(HUMAN)]
sig = {}
for lab in ["LLaMA", "OPT", "T5", "BLOOM", "GLM", "GPT-J/NeoX", "GPT-3.x"]:
    idx = [i for i, s in enumerate(ORDER) if LINEAGE[s] == lab]
    f = F[idx].mean(0)
    lr = np.log((f + 1e-5) / (hum + 1e-5))
    ok = f > 2e-4
    sig[lab] = {"over": list(vocab[ok][np.argsort(-lr[ok])[:10]]), "under": list(vocab[ok][np.argsort(lr[ok])[:6]])}

# ---- figures
fig, ax1 = plt.subplots(figsize=(5.2, 3.2))
ax1.plot(order_sel.k, order_sel.cophenetic, "o-", label="cophenetic (consensus)", color="#1f77b4")
ax1.plot(order_sel.k, order_sel.component_stability, "s-", label="component stability", color="#2ca02c")
ax2 = ax1.twinx()
ax2.plot(order_sel.k, order_sel.recon_err, "^--", color="#7f7f7f", label="reconstruction error")
ax1.axvline(k_best, color="k", lw=.8, ls=":")
ax1.set_xlabel("NMF rank K")
ax1.legend(fontsize=7, loc="lower left")
ax2.legend(fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig_nmf_rank.png", dpi=200)
plt.close(fig)

leaf = [s for lab in ["Human", "LLaMA", "OPT", "T5", "BLOOM", "GLM", "GPT-J/NeoX", "GPT-3.x"]
        for s in ORDER if LINEAGE[s] == lab]
fig, ax = plt.subplots(figsize=(6.5, 7.5))
mat = Wn[[ORDER.index(s) for s in leaf]]
im = ax.imshow(mat, aspect="auto", cmap="viridis")
ax.set_yticks(range(len(leaf)))
ax.set_yticklabels(leaf, fontsize=8)
for t in ax.get_yticklabels():
    t.set_color(LINEAGE_COLORS[LINEAGE[t.get_text()]])
ax.set_xticks(range(k_best))
ax.set_xticklabels([f"D{j + 1}\n" + "\n".join(top_words[j][:3]) for j in range(k_best)], fontsize=7)
fig.colorbar(im, ax=ax, fraction=.04, label="share of the source's profile")
ax.set_title("NMF 'dialects' (domain-general vocabulary)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig_nmf_dialects.png", dpi=200)
plt.close(fig)

save_json({"approach1_text_level": approach1, "vocab_size_general": int(len(vocab)),
           "order_selection": order_sel.to_dict(orient="records"), "k_best": k_best,
           "top_words": top_words, "loadings": {s: Wn[i].round(3).tolist() for i, s in enumerate(ORDER)},
           "tree_from_loadings_coph_vs_truth": rho_tree, "tree_from_loadings_perm_p": rho_tree_p,
           "signature_words": sig}, "05_nmf.json")
print("k_best", k_best, "tree rho", round(rho_tree, 3))
for j, t in enumerate(top_words):
    print(j + 1, t)

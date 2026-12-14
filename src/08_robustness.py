"""Step 8 - robustness and robust regression.

A. Perturbation curves: classifiers trained on clean texts, tested on perturbed texts
   (random word deletion, adjacent-word swaps, character typos, truncation). Robust regression of the per-source
   recall on the perturbation intensity (OLS vs Huber vs Theil-Sen vs RANSAC).
B. 'Do bigger models write more human-like text?' - detectability (AUC human-vs-model, from step 7) regressed on
   log10(#parameters) for the 26 generators of known size, with OLS and robust estimators; bootstrap CIs.
C. Out-of-distribution: a human-vs-machine detector trained on MAGE, tested on unseen GPT-4 texts and on their
   paraphrases (public MAGE OOD sets).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import HuberRegressor, LinearRegression, LogisticRegression, RANSACRegressor, TheilSenRegressor
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from common import (FIG, GEN_NAMES, HUMAN, LINEAGE, LINEAGE_COLORS, ORDER, PARAMS, PROC, SEED, load_json, rng,
                    save_json)
from textfeat import load_blocks, main_subset

df, blocks = load_blocks("corpus", False)
m = main_subset(df)
df = df[m].reset_index(drop=True)
emb = blocks["semantic"][m]
y = df["source"].to_numpy()
tr, te = train_test_split(np.arange(len(df)), test_size=1500, stratify=y, random_state=SEED)
texts = df["text_clean"].to_numpy()
lin = np.array([LINEAGE[s] for s in y])

char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=3, max_features=60000, sublinear_tf=True)
Xc_tr = char_vec.fit_transform(texts[tr])
svm = LinearSVC(C=0.5).fit(Xc_tr, y[tr])
lr_sem = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(emb[tr], y[tr])
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


# ------------------------------------------------------------- perturbations
def perturb(t, kind, level, g):
    w = t.split()
    if kind == "deletion":
        keep = g.random(len(w)) >= level
        w = [x for x, k in zip(w, keep) if k] or w[:1]
    elif kind == "swap":
        w = w[:]
        for i in range(len(w) - 1):
            if g.random() < level / 2:
                w[i], w[i + 1] = w[i + 1], w[i]
    elif kind == "typo":
        chars = list(t)
        out = []
        for c in chars:
            r = g.random()
            if c.isalpha() and r < level / 5:
                op = g.integers(3)
                if op == 0:
                    continue
                if op == 1:
                    out.append(chr(97 + g.integers(26)))
                    continue
                out.extend([c, chr(97 + g.integers(26))])
                continue
            out.append(c)
        return "".join(out)
    elif kind == "truncation":
        w = w[:int(level)]
    return " ".join(w)


LEVELS = {"deletion": [0, .1, .2, .3, .4, .5], "swap": [0, .1, .2, .3, .4, .5], "typo": [0, .1, .2, .3, .4, .5],
          "truncation": [100, 60, 40, 30, 20, 10]}
hum_i = list(svm.classes_).index(HUMAN)
rows, per_source = [], []
for kind, levels in LEVELS.items():
    for lev in levels:
        g = rng(int(1000 * lev) + len(kind))
        pt = [perturb(t, kind, lev, g) for t in texts[te]]
        S_char = svm.decision_function(char_vec.transform(pt))
        E = st.encode(pt, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        P_sem = lr_sem.predict_proba(E)
        for name, S, classes in [("char_tfidf", S_char, svm.classes_), ("semantic", P_sem, lr_sem.classes_)]:
            pred = np.asarray(classes)[S.argmax(1)]
            hi = list(classes).index(HUMAN)
            mscore = -S[:, hi] if name == "char_tfidf" else 1 - S[:, hi]
            rows.append({"perturbation": kind, "level": lev, "features": name,
                         "acc_source": accuracy_score(y[te], pred),
                         "acc_lineage": float(np.mean(np.array([LINEAGE[p] for p in pred]) == lin[te])),
                         "auc_human_vs_machine": roc_auc_score(y[te] != HUMAN, mscore)})
            for s in ORDER:
                mk = y[te] == s
                per_source.append({"perturbation": kind, "level": lev, "features": name, "source": s,
                                   "recall": float(np.mean(pred[mk] == s))})
        print(kind, lev, rows[-1], flush=True)
curves = pd.DataFrame(rows)
per_source = pd.DataFrame(per_source)
per_source.to_csv(PROC / "robustness_per_source.csv", index=False)


def fit_all(x, yv):
    x2 = x.reshape(-1, 1)
    out = {}
    out["OLS"] = LinearRegression().fit(x2, yv)
    out["Huber"] = HuberRegressor(epsilon=1.35, max_iter=1000).fit(x2, yv)
    out["Theil-Sen"] = TheilSenRegressor(random_state=SEED).fit(x2, yv)
    resid = yv - out["OLS"].predict(x2)
    thr = 2.5 * 1.4826 * np.median(np.abs(resid - np.median(resid))) + 1e-9   # 2.5 robust sigmas
    out["RANSAC"] = RANSACRegressor(random_state=SEED, residual_threshold=thr).fit(x2, yv)
    res = {}
    for k, mdl in out.items():
        est = mdl.estimator_ if k == "RANSAC" else mdl
        res[k] = {"slope": float(est.coef_[0]), "intercept": float(est.intercept_)}
    res["RANSAC"]["n_outliers"] = int((~out["RANSAC"].inlier_mask_).sum())
    res["_huber_outliers"] = int(out["Huber"].outliers_.sum())
    return res, out


# recall *loss* relative to clean text, per source; slope = recall lost per +10 points of perturbation
base = per_source[per_source.level.isin([0, 100])].set_index(["perturbation", "features", "source"])["recall"]
per_source["delta_recall"] = per_source["recall"] - per_source.set_index(["perturbation", "features", "source"]).index.map(base).to_numpy()
degradation = {}
for kind in ["deletion", "swap", "typo"]:
    for feat in ["char_tfidf", "semantic"]:
        t = per_source[(per_source.perturbation == kind) & (per_source.features == feat) & (per_source.level > 0)]
        r, _ = fit_all(t["level"].to_numpy() * 10, t["delta_recall"].to_numpy())
        degradation[f"{kind}/{feat}"] = r
per_source.to_csv(PROC / "robustness_per_source.csv", index=False)

# ------------------------------------------------------------- B. detectability vs size
sup = load_json("07_supervised.json")
det = sup["detectability_auc"]
known = [s for s in GEN_NAMES if PARAMS[s] is not None]
x = np.log10([PARAMS[s] for s in known])
yv = np.array([det[s] for s in known])
size_fit, models = fit_all(x, yv)
g = rng(5)
boot = {k: [] for k in ["OLS", "Huber", "Theil-Sen"]}
for _ in range(500):
    b = g.integers(0, len(x), len(x))
    if len(np.unique(x[b])) < 3:
        continue
    r, _ = fit_all(x[b], yv[b])
    for k in boot:
        boot[k].append(r[k]["slope"])
for k in boot:
    size_fit[k]["slope_ci95"] = [float(np.quantile(boot[k], .025)), float(np.quantile(boot[k], .975))]
within = {}
for lab in ["OPT", "T5", "LLaMA"]:
    ss = [s for s in known if LINEAGE[s] == lab]
    xx = np.log10([PARAMS[s] for s in ss])
    within[lab] = float(np.polyfit(xx, [det[s] for s in ss], 1)[0])
size_fit["within_lineage_ols_slopes"] = within
ransac_out = [s for s, inl in zip(known, models["RANSAC"].inlier_mask_) if not inl]
size_fit["RANSAC_outlier_models"] = ransac_out
huber_out = [s for s, o in zip(known, models["Huber"].outliers_) if o]
size_fit["Huber_outlier_models"] = huber_out

fig, ax = plt.subplots(figsize=(6.5, 4.3))
for s, xi, yi in zip(known, x, yv):
    ax.scatter(xi, yi, color=LINEAGE_COLORS[LINEAGE[s]], s=30, edgecolor="k" if s in ransac_out else "none")
    ax.annotate(s, (xi, yi), fontsize=6, xytext=(2, 2), textcoords="offset points")
xs = np.linspace(x.min(), x.max(), 50)
for k, c, ls in [("OLS", "#444", "-"), ("Huber", "#1f77b4", "--"), ("Theil-Sen", "#2ca02c", "-."), ("RANSAC", "#d62728", ":")]:
    ax.plot(xs, size_fit[k]["intercept"] + size_fit[k]["slope"] * xs, ls, color=c,
            label=f"{k}: slope={size_fit[k]['slope']:+.3f}")
ax.set_xlabel("log10(parameters, billions)")
ax.set_ylabel("detectability: AUC(model vs human)")
ax.legend(fontsize=7)
ax.set_title("Are bigger models harder to tell apart from humans?", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig_size_regression.png", dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for ax, kind in zip(axes, LEVELS):
    for feat, c in [("char_tfidf", "#1f77b4"), ("semantic", "#ff7f0e")]:
        t = curves[(curves.perturbation == kind) & (curves.features == feat)]
        ax.plot(t.level, t.acc_lineage, "o-", color=c, label=f"{feat}: lineage acc.")
        ax.plot(t.level, t.auc_human_vs_machine, "s--", color=c, alpha=.6, label=f"{feat}: human/machine AUC")
    ax.set_title(kind, fontsize=9)
    ax.set_xlabel("words kept" if kind == "truncation" else "perturbation rate")
    if kind == "truncation":
        ax.invert_xaxis()
axes[0].set_ylabel("score")
axes[0].legend(fontsize=6)
fig.tight_layout()
fig.savefig(FIG / "fig_perturbations.png", dpi=200)
plt.close(fig)

# ------------------------------------------------------------- C. OOD GPT-4 and paraphrases
odf, ob = load_blocks("ood", False)
y_bin = (y != HUMAN).astype(int)
det_char = LinearSVC(C=0.5).fit(char_vec.transform(texts), y_bin)
det_sem = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)).fit(emb, y_bin)
odf["who"] = odf["src"].str.split("_", n=1).str[1]
ood_res = {}
for setname, machine_who, kind in [("GPT-4 original", "gpt4", "orig"), ("GPT-4 paraphrased", "gpt4_para", "para"),
                                   ("human paraphrased (as 'machine')", "human_para", "para")]:
    mk = ((odf["who"] == machine_who) & (odf["kind"] == kind)) | ((odf["who"] == "human") & (odf["kind"] == "orig"))
    mk = mk.to_numpy()
    yt = (odf.loc[mk, "who"] != "human").astype(int).to_numpy()
    sc_char = det_char.decision_function(char_vec.transform(odf.loc[mk, "text_clean"]))
    sc_sem = det_sem.predict_proba(ob["semantic"][mk])[:, 1]
    ood_res[setname] = {"auc_char": roc_auc_score(yt, sc_char), "auc_semantic": roc_auc_score(yt, sc_sem),
                        "n": int(mk.sum())}
print(ood_res)
save_json({"curves": curves.to_dict(orient="records"), "degradation_regression": degradation,
           "size_regression": size_fit, "ood_detection": ood_res}, "08_robustness.json")
print({k: v for k, v in size_fit.items()})
print(degradation)

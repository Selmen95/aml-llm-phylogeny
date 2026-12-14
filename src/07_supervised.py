"""Step 7 - supervised upper bound: 'which model wrote this text?'

* 28-way source classification (lineage accuracy and human-vs-machine AUC are derived from the same predictions);
* feature blocks: semantic / LM-profile / style / combined (standardised, not human-centred - no test-label leakage)
  and a classic authorship baseline: character 1-4-gram TF-IDF + linear SVM;
* protocols: stratified 5-fold CV and leave-one-domain-out (LODO) generalisation;
* 100-word texts vs 20-word texts (length control);
* the CV confusion matrix is turned into a distance and a 'supervised phylogeny' (UPGMA).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from common import FIG, HUMAN, LINEAGE, LINEAGE_COLORS, ORDER, PROC, SEED, SHORT_WORDS, save_json, truth_distance
from textfeat import load_blocks, main_subset

lab2i = {s: i for i, s in enumerate(ORDER)}
lin = np.array([LINEAGE[s] for s in ORDER])


def cv_predict(make_model, X, y, folds):
    """Return out-of-fold decision scores (n x 28)."""
    S = np.zeros((len(y), len(ORDER)))
    for tr, te in folds:
        mdl = make_model().fit(X[tr], y[tr])
        sc = mdl.decision_function(X[te]) if not hasattr(mdl, "predict_proba") else mdl.predict_proba(X[te])
        full = np.full((len(te), len(ORDER)), -1e9 if not hasattr(mdl, "predict_proba") else 0.)
        full[:, mdl.classes_] = sc
        S[te] = full
    return S


def summarise(S, y):
    pred = S.argmax(1)
    hum = lab2i[HUMAN]
    machine_score = -S[:, hum] if S.min() < 0 else 1 - S[:, hum]
    return {"acc_source": accuracy_score(y, pred), "bal_acc_source": balanced_accuracy_score(y, pred),
            "macroF1_source": f1_score(y, pred, average="macro"),
            "acc_lineage": float(np.mean(lin[y] == lin[pred])),
            "auc_human_vs_machine": roc_auc_score(y != hum, machine_score)}


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))


def charsvm():
    return LinearSVC(C=0.5)


results = {"cv": [], "lodo": []}
for short in [False, True]:
    df, blocks = load_blocks("corpus", short)
    m = main_subset(df)
    df = df[m].reset_index(drop=True)
    blocks = {k: v[m] for k, v in blocks.items()}
    blocks["combined"] = np.hstack([blocks["semantic"], blocks["lm"], blocks["style"]])
    y = df["source"].map(lab2i).to_numpy()
    dom = df["domain"].to_numpy()
    texts = df["text_clean"] if not short else df["text_clean"].map(lambda t: " ".join(t.split()[:SHORT_WORDS]))
    Xc = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=3, max_features=60000,
                         sublinear_tf=True).fit_transform(texts)
    feats = {**blocks, "char_tfidf": Xc}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    for name, X in feats.items():
        S = cv_predict(charsvm if name == "char_tfidf" else logreg, X, y, folds)
        r = {"features": name, "words": SHORT_WORDS if short else 100, **summarise(S, y)}
        results["cv"].append(r)
        print(r, flush=True)
        if not short and name in ("combined", "char_tfidf"):
            np.save(PROC / f"cv_scores_{name}.npy", S)
            np.save(PROC / "cv_labels.npy", y)
    if not short:
        lodo_folds = [(np.where(dom != d)[0], np.where(dom == d)[0]) for d in np.unique(dom)]
        for name in ["combined", "char_tfidf"]:
            for d, (tr, te) in zip(np.unique(dom), lodo_folds):
                S = cv_predict(charsvm if name == "char_tfidf" else logreg, feats[name], y, [(tr, te)])[te]
                r = {"features": name, "held_out_domain": d, **summarise(S, y[te])}
                results["lodo"].append(r)
            print("LODO", name, pd.DataFrame([x for x in results["lodo"] if x["features"] == name])
                  [["acc_source", "acc_lineage", "auc_human_vs_machine"]].mean().round(3).to_dict(), flush=True)

# --- confusion-based phylogeny + per-model detectability (combined features, 100 words)
y = np.load(PROC / "cv_labels.npy")
out_tree = {}
for name in ["combined", "char_tfidf"]:
    S = np.load(PROC / f"cv_scores_{name}.npy")
    pred = S.argmax(1)
    C = confusion_matrix(y, pred, labels=range(len(ORDER)), normalize="true")
    Dc = 1 - (C + C.T) / 2
    np.fill_diagonal(Dc, 0)
    Zc = linkage(squareform(Dc, checks=False), "average")
    truth = np.array([[truth_distance(a, b) for b in ORDER] for a in ORDER], float)
    out_tree[name] = {"coph_vs_truth_spearman": spearmanr(cophenet(Zc), squareform(truth)).correlation}
    if name == "combined":
        Cbest = C
        hum = lab2i[HUMAN]
        score = 1 - S[:, hum]
        det_auc = {s: roc_auc_score(np.r_[np.ones((y == lab2i[s]).sum()), np.zeros((y == hum).sum())],
                                    np.r_[score[y == lab2i[s]], score[y == hum]]) for s in ORDER if s != HUMAN}
        per_class_recall = {s: float(C[i, i]) for i, s in enumerate(ORDER)}

leaf = [s for l in ["Human", "LLaMA", "OPT", "T5", "BLOOM", "GLM", "GPT-J/NeoX", "GPT-3.x"] for s in ORDER if LINEAGE[s] == l]
ix = [lab2i[s] for s in leaf]
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(Cbest[np.ix_(ix, ix)], cmap="Blues", vmin=0, vmax=.6)
ax.set_xticks(range(len(leaf)))
ax.set_xticklabels(leaf, rotation=90, fontsize=7)
ax.set_yticks(range(len(leaf)))
ax.set_yticklabels(leaf, fontsize=7)
for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
    t.set_color(LINEAGE_COLORS[LINEAGE[t.get_text()]])
ax.set_xlabel("predicted source")
ax.set_ylabel("true source")
fig.colorbar(im, fraction=.04, label="row-normalised rate (capped at 0.6)")
ax.set_title("Who is mistaken for whom? (5-fold CV, combined features)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig_confusion.png", dpi=200)
plt.close(fig)

results["confusion_tree"] = out_tree
results["detectability_auc"] = det_auc
results["per_class_recall"] = per_class_recall
save_json(results, "07_supervised.json")
print(pd.DataFrame(results["cv"]).round(3).to_string())
print(out_tree)

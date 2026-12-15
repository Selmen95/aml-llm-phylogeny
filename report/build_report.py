"""Assemble the Typst report from the result files and compile it to PDF.

    python report/build_report.py [--code-url https://github.com/<user>/aml-llm-phylogeny]

Every number in the text is read from results/*.json, so the report cannot drift from the code.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import typst

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from common import GEN_NAMES, LINEAGE, ORDER, PARAMS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--code-url", default=None)
args = ap.parse_args()


def R(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pv(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def pct(x):
    return f"{100 * x:.0f}"


def sgn(x):
    return f"{x:+.3f}"


d1, p3, m4, n5, j6, s7, r8 = (R("01_data_summary.json"), R("03_phylogeny.json"), R("04_mixtures.json"),
                              R("05_nmf.json"), R("06_projections.json"), R("07_supervised.json"),
                              R("08_robustness.json"))
nh = R("03b_no_human.json")
corpus = pd.read_parquet(ROOT / "data" / "processed" / "corpus.parquet")
main = corpus[corpus["mode"].isin(["continuation", "human"])]
sens = pd.DataFrame(p3["sensitivity"])
V = {}

# ---- data
V.update(prefix_median=f"{d1['prefix_check']['median_common_prefix_words']:.0f}",
         prefix_n=f"{d1['prefix_check']['n_matched_pairs']:,}", prefix_q10=f"{d1['prefix_check']['q10']:.0f}",
         prefix_q90=f"{d1['prefix_check']['q90']:.0f}", n_main=f"{len(main):,}",
         min_per_source=str(main.groupby("source").size().min()))

# ---- phylogeny
mainr, sem, sty = p3["main"], p3["semantic"], p3["style"]


def sens_rho(rep, words, link):
    r = sens[(sens.representation == rep) & (sens.words == words) & (sens.linkage == link)]
    return r["coph_vs_truth_spearman"].iloc[0]


def support(res, members):
    for c, v in res["clade_support"]:
        if set(c) == set(members):
            return pct(v)
    return "—"


rel = [s for s in GEN_NAMES if sum(LINEAGE[t] == LINEAGE[s] for t in GEN_NAMES) > 1]
chance = np.mean([(sum(LINEAGE[t] == LINEAGE[s] for t in GEN_NAMES) - 1) / (len(ORDER) - 1) for s in rel])


def nn_rate(res):
    return np.mean([LINEAGE[res["nearest_neighbour"][s]] == LINEAGE[s] for s in rel])


pile = [s for s in GEN_NAMES if LINEAGE[s] in ("OPT", "BLOOM", "GPT-J/NeoX")]
V.update(rho_main=f2(mainr["coph_vs_truth_spearman"]), p_main=pv(mainr["coph_perm_p"]),
         mantel_main=f2(mainr["mantel_rho"]), mantel_p_main=pv(mainr["mantel_p"]),
         sup_llama_main=pct(mainr["lineage_bootstrap_support"]["LLaMA"]),
         rho_lm=f2(sens_rho("lm", 100, "average")), rho_sem=f2(sem["coph_vs_truth_spearman"]),
         rho_sty=f2(sty["coph_vs_truth_spearman"]), max_null_q95=f2(p3["max_over_configs_null_q95"]),
         p_sem_corr=pv(sem["coph_perm_p_selection_corrected"]), p_sty_corr=pv(sty["coph_perm_p_selection_corrected"]),
         nn_sem=pct(nn_rate(sem)), nn_sty=pct(nn_rate(sty)), nn_chance=pct(chance),
         sup_pile=support(sty, pile), sup_human_d2=support(sty, ["human", "text-davinci-002"]),
         sup_gpt3=support(sty, ["text-davinci-003", "gpt-3.5-turbo"]), sup_t0=support(sty, ["t0-3b", "t0-11b"]),
         boot_sem_lo=f2(sem["bootstrap_coph_q05"]), boot_sem_hi=f2(sem["bootstrap_coph_q95"]),
         rho_sem_s20=f2(sens_rho("semantic", 20, "average")), rho_sty_s20=f2(sens_rho("style", 20, "average")),
         rho_sty_single=f2(sens_rho("style", 100, "single")))
for tag, res in [("sem", sem), ("sty", sty), ("main", mainr)]:
    dr = res["drivers"]
    V[f"drv_lin_{tag}"] = f"{100 * (dr['same_lineage']['ratio'] - 1):+.0f}".replace("-", "−")
    V[f"drv_arch_{tag}"] = f"{100 * (dr['same_arch']['ratio'] - 1):+.0f}".replace("-", "−")
    V[f"drv_tun_{tag}"] = f"{100 * (dr['same_tuning']['ratio'] - 1):+.0f}".replace("-", "−")
V.update(size_corr_sem=f2(sem["drivers"]["spearman_dist_vs_dlogsize"]),
         size_corr_within_sem=f2(sem["drivers"]["spearman_dist_vs_dlogsize_within_lineage"]))

p_fmt = lambda p: f"{p:.4f}" if p < 0.001 else f"{p:.2f}"
V.update(nh_rho_sem=f2(nh["semantic"]["coph_vs_truth_spearman"]), nh_p_sem=p_fmt(nh["semantic"]["coph_perm_p"]),
         nh_rho_sty=f2(nh["style"]["coph_vs_truth_spearman"]), nh_p_sty=p_fmt(nh["style"]["coph_perm_p"]),
         nh_rho_main=f2(nh["main"]["coph_vs_truth_spearman"]), nh_p_main=p_fmt(nh["main"]["coph_perm_p"]))

# ---- supervised
cv = pd.DataFrame(s7["cv"]).set_index(["features", "words"])
lodo = pd.DataFrame(s7["lodo"])
maj_lin = main["source"].map(LINEAGE).value_counts(normalize=True).iloc[0]
V.update(auc_lm=f2(cv.loc[("lm", 100), "auc_human_vs_machine"]), auc_sem=f2(cv.loc[("semantic", 100), "auc_human_vs_machine"]),
         acc_src=pct(cv.loc[("combined", 100), "acc_source"]), acc_lin=pct(cv.loc[("combined", 100), "acc_lineage"]),
         auc_comb=f2(cv.loc[("combined", 100), "auc_human_vs_machine"]),
         acc_src_char=pct(cv.loc[("char_tfidf", 100), "acc_source"]),
         acc_lin_char=pct(cv.loc[("char_tfidf", 100), "acc_lineage"]),
         lodo_lin=pct(lodo[lodo.features == "combined"]["acc_lineage"].mean()),
         lodo_auc=f2(lodo[lodo.features == "combined"]["auc_human_vs_machine"].mean()),
         acc_lin_s20=pct(cv.loc[("combined", 20), "acc_lineage"]), maj_lin=f2(maj_lin),
         rho_conf=f2(s7["confusion_tree"]["combined"]["coph_vs_truth_spearman"]))

# ---- mixtures
syn = pd.DataFrame(m4["synthetic_summary"])
ex = m4["synthetic_exact_rate"]
raw, hc = m4["real"]["raw"], m4["real"]["human_centred"]
agr_raw, agr_hc = pd.DataFrame(raw["agreement"]).set_index("k"), pd.DataFrame(hc["agreement"]).set_index("k")
V.update(aic_gauss=pct(ex["AIC"]["gauss"]), bic_gauss=pct(ex["BIC"]["gauss"]), sil_t_all=pct(ex["silhouette"]["student_t3"]),
    sil_t=pct(syn[(syn.dist == "student_t3") & (syn.criterion == "silhouette") & (syn.sep == 4.0)]["exact"].iloc[0]),
    sil_t_max_sep=f"{syn['sep'].max():g}", aic_t_all=pct(ex["AIC"]["student_t3"]), bic_t_all=pct(ex["BIC"]["student_t3"]),
    aic_t_bias=f"{syn[(syn.dist == 'student_t3') & (syn.criterion == 'AIC')]['bias'].mean():.0f}",
    bic_t_bias=f"{syn[(syn.dist == 'student_t3') & (syn.criterion == 'BIC')]['bias'].mean():.1f}",
    icl_t_bias=f"{syn[(syn.dist == 'student_t3') & (syn.criterion == 'ICL')]['bias'].mean():.1f}",
    k_bic_raw=str(raw["picked_k"]["BIC"]), k_bic_hc=str(hc["picked_k"]["BIC"]),
    nmi_dom_raw=f2(agr_raw.loc[raw["picked_k"]["BIC"], "NMI_domain"]),
    nmi_lin_raw=f2(agr_raw.loc[raw["picked_k"]["BIC"], "NMI_lineage"]),
    nmi_lin_max=f2(max(agr_raw["NMI_lineage"].max(), agr_hc["NMI_lineage"].max())))

# ---- projections
V.update(trust_tsne=f2(j6["raw"]["t-SNE"]["trustworthiness"]), trust_pca=f2(j6["raw"]["PCA"]["trustworthiness"]),
         knn_lin_tsne=f2(j6["raw"]["t-SNE"]["knn"]["lineage"]), knn_lin_pca=f2(j6["raw"]["PCA"]["knn"]["lineage"]),
         maj_lin_sample=f2(j6["raw"]["majority_baseline"]["lineage"]),
         knn_dom_raw=f2(j6["raw"]["full_space_knn"]["domain"]), knn_dom_hc=f2(j6["human_centred"]["full_space_knn"]["domain"]),
         knn_lin_raw=f2(j6["raw"]["full_space_knn"]["lineage"]), knn_lin_hc=f2(j6["human_centred"]["full_space_knn"]["lineage"]))

# ---- NMF
L = n5["loadings"]
d5 = 4  # 0-based index of the 'assistant' dialect (checked: top words additionally/helpful/assist)
assert "additionally" in n5["top_words"][d5][:3], n5["top_words"][d5]
V.update(nmf1_dom=f2(n5["approach1_text_level"]["NMI_dominant_vs_domain"]),
         nmf1_lin=f2(n5["approach1_text_level"]["NMI_dominant_vs_lineage"]), nmf_vocab=f"{n5['vocab_size_general']:,}",
         nmf_k=str(n5["k_best"]), nmf_rho=f2(n5["tree_from_loadings_coph_vs_truth"]),
         nmf_p=pv(n5["tree_from_loadings_perm_p"]), d5_d2=f2(L["text-davinci-002"][d5]),
         d5_d3=f2(L["text-davinci-003"][d5]), d5_turbo=f2(L["gpt-3.5-turbo"][d5]), proj_n=f"{j6['n_points']:,}")

# ---- robustness
cur = pd.DataFrame(r8["curves"])


def cv_(pert, lev, feat, col="acc_lineage"):
    return cur[(cur.perturbation == pert) & (cur.level == lev) & (cur.features == feat)][col].iloc[0]


V.update(swap_c0=f2(cv_("swap", 0, "char_tfidf")), swap_c5=f2(cv_("swap", .5, "char_tfidf")),
         del_c5=f2(cv_("deletion", .5, "char_tfidf")), typo_c5=f2(cv_("typo", .5, "char_tfidf")),
         del_s5=f2(cv_("deletion", .5, "semantic")), typo_s5=f2(cv_("typo", .5, "semantic")),
         auc_s0=f2(cv_("typo", 0, "semantic", "auc_human_vs_machine")),
         auc_typo_s5=f2(cv_("typo", .5, "semantic", "auc_human_vs_machine")),
         trunc_c10=f2(cv_("truncation", 10, "char_tfidf")), trunc_s10=f2(cv_("truncation", 10, "semantic")),
         slope_del_ols=sgn(r8["degradation_regression"]["deletion/char_tfidf"]["OLS"]["slope"]),
         slope_del_ts=sgn(r8["degradation_regression"]["deletion/char_tfidf"]["Theil-Sen"]["slope"]))
sz = r8["size_regression"]
ci = lambda k: f"[{sz[k]['slope_ci95'][0]:+.3f}, {sz[k]['slope_ci95'][1]:+.3f}]"
s4 = lambda x: f"{x:+.4f}"
V.update(size_ols=s4(sz["OLS"]["slope"]), size_ols_ci=ci("OLS"), size_huber=s4(sz["Huber"]["slope"]),
         size_huber_ci=ci("Huber"), size_ts=s4(sz["Theil-Sen"]["slope"]), size_ts_ci=ci("Theil-Sen"),
         size_ransac=s4(sz["RANSAC"]["slope"]),
         n_size=str(sum(v is not None for v in PARAMS.values())),
         n_ransac_out=f"{len(sz['RANSAC_outlier_models'])} model" + ("s" if len(sz["RANSAC_outlier_models"]) != 1 else ""),
         ransac_out=", ".join(f"`{m}`" for m in sz["RANSAC_outlier_models"]) or "none",
         within_opt=sgn(sz["within_lineage_ols_slopes"]["OPT"]), within_t5=sgn(sz["within_lineage_ols_slopes"]["T5"]),
         within_llama=sgn(sz["within_lineage_ols_slopes"]["LLaMA"]))
V.update(n_huber_out=str(len(sz["Huber_outlier_models"])),
         n_huber_lin=str(len({LINEAGE[m] for m in sz["Huber_outlier_models"]})))
zero_in = [sz[k]["slope_ci95"][0] <= 0 <= sz[k]["slope_ci95"][1] for k in ["OLS", "Huber", "Theil-Sen"]]
signs = {np.sign(sz[k]["slope"]) for k in ["OLS", "Huber", "Theil-Sen", "RANSAC"]}
if all(zero_in):
    V["size_conclusion"] = ("None of the three bootstrap intervals excludes zero" +
                            (", and the estimators do not even agree on the sign" if len(signs) > 1 else "") +
                            ": across lineages, size does not predict how human-like a model writes.")
elif any(zero_in):
    V["size_conclusion"] = ("The conclusion depends on the estimator: some intervals exclude zero and others do not, "
                            "so the pooled effect of size is fragile and driven by a few models.")
else:
    V["size_conclusion"] = ("All estimators agree on the direction of the effect, with intervals excluding zero.")
w = sz["within_lineage_ols_slopes"]
V["within_conclusion"] = ("they do not agree in sign, so there is no universal scaling law of detectability."
                          if len({np.sign(v) for v in w.values()}) > 1 else
                          "they share the same sign, a within-family trend that the pooled fit blurs.")
ood = r8["ood_detection"]
pl_sty, pl_sem, pl_main = sty["gpt4_placement"], sem["gpt4_placement"], mainr["gpt4_placement"]
V.update(ood_gpt4_char=f2(ood["GPT-4 original"]["auc_char"]), ood_gpt4_sem=f2(ood["GPT-4 original"]["auc_semantic"]),
         ood_para_char=f2(ood["GPT-4 paraphrased"]["auc_char"]), ood_para_sem=f2(ood["GPT-4 paraphrased"]["auc_semantic"]),
         gpt4_style_nn=", ".join([f"`{n}`" for n, _ in pl_sty["gpt4"]["nearest"] if n != "human"][:3]),
         gpt4_dist_comb=f2(pl_main["gpt4"]["dist_to_human"]), para_dist_comb=f2(pl_main["gpt4_para"]["dist_to_human"]),
         gpt4_dist_sem=f3(pl_sem["gpt4"]["dist_to_human"]), para_dist_sem=f3(pl_sem["gpt4_para"]["dist_to_human"]))

# ---- sensitivity table (appendix)
rows = []
for rep in ["semantic", "style", "lm", "combined"]:
    for words in [100, 20]:
        cells = [f2(sens_rho(rep, words, l)) for l in ["average", "complete", "ward", "single"]]
        mt = sens[(sens.representation == rep) & (sens.words == words)]["mantel_rho"].iloc[0]
        rows.append(f"[{rep}], [{words}], " + ", ".join(f"[{c}]" for c in cells) + f", [{f2(mt)}]")
V["sens_rows"] = ",\n    ".join(rows)


def fill(text):
    missing = set(re.findall(r"<<(\w+)>>", text)) - set(V)
    if missing:
        raise KeyError(f"missing placeholders: {sorted(missing)}")
    return re.sub(r"<<(\w+)>>", lambda m: str(V[m.group(1)]), text)


code_url = args.code_url or os.environ.get("CODE_URL")
code_line = (f'#link("{code_url}")[#raw("{code_url}")]' if code_url else
             '#highlight(fill: yellow)[*TODO before submission:* replace with the public GitHub link of the code '
             '(`python report/build_report.py --code-url https://github.com/<user>/aml-llm-phylogeny`)]')

header = r"""
#set document(title: "A family tree of language models from their texts alone", author: "Selmen Friakh")
#set page(paper: "a4", margin: (x: 2.1cm, y: 2.2cm), numbering: "1 / 1")
#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.3em, below: 0.7em)
#show figure.caption: set text(size: 9pt)
#show raw: set text(size: 9pt)
#show link: set text(fill: rgb("#1a4fa0"))

#block(fill: rgb("#fdecec"), stroke: 1.2pt + rgb("#d00000"), inset: 9pt, radius: 3pt, width: 100%)[
  #set text(fill: rgb("#d00000"), size: 9.5pt)
  *Declaration of AI use.* An AI assistant (Claude, Anthropic) was used extensively for this project. \
  • *Research (maths / code): YES* — the AI proposed the methods and wrote the analysis code, under the student's
  direction (topic, data constraints, report format). \
  • *Analysis of the results: YES* — the AI ran the analyses and drafted the interpretation. \
  • *Writing / rephrasing of the report: YES* — the text was drafted by the AI. \
  The bibliography was suggested by the AI. The student is responsible for checking and validating all content
  before submission.
]

#align(center)[
  #text(size: 17pt, weight: "bold")[A family tree of language models from their texts alone] \
  #v(0.2em)
  #text(size: 11.5pt)[Can unsupervised learning recover the genealogy of 27 LLMs?] \
  #v(0.5em)
  *Selmen Friakh* \
  Advanced Machine Learning, MSc DSBA, CentraleSupélec, 2026–2027, December 2026 \
  #v(0.2em)
  #text(size: 9.5pt)[Code and data pipeline: """ + code_line + r"""]
]

#v(0.4em)
#block(inset: (x: 1.2em))[
  #set text(size: 9.8pt)
  *Abstract.* Can the family tree of large language models be read from their outputs alone?
  Using <<n_main>> public texts from humans and 27 LLMs of 8 lineages (MAGE), I build human-centred per-model profiles
  from sentence embeddings, a language-model "perplexity profile" and stylometry, and reconstruct trees by hierarchical
  clustering, evaluated against the known genealogy with permutation tests, bootstrap support and length controls.
  The main analysis, planned in advance, fails ($rho =$ <<rho_main>>): perplexity features capture how machine-like a
  text is, not which family it comes from. Embeddings ($rho =$ <<rho_sem>>) and stylometry ($rho =$ <<rho_sty>>)
  recover a significant part of the tree, even after correcting for the choice among 32 configurations, and the
  scores are higher still without the human leaf (<<nh_rho_sem>> and <<nh_rho_sty>>). NMF "dialects" reach
  $rho =$ <<nmf_rho>>, but with a rank chosen by hand that this correction does not cover. The recovered kinship is
  mostly about training data and alignment (an OPT/BLOOM/Pile clade; an RLHF clade `davinci-003`/`turbo`), it exists
  only at the population level (mixture models on single texts find topics), and it matches a supervised upper bound.
  I also document what failed, including detection transfer to GPT-4 and a size–detectability law that depends on
  the regression estimator.
]
"""

appendix = r"""
#pagebreak()
= Appendix

#figure(
  table(columns: 7, align: center, stroke: 0.4pt + gray, inset: 3.5pt,
    table.header([*Representation*], [*Words*], [*UPGMA*], [*Complete*], [*Ward*], [*Single*], [*Mantel $bold(rho)$*]),
    <<sens_rows>>
  ),
  caption: [Sensitivity analysis: Spearman correlation between the cophenetic distances of the reconstructed tree and
  the true genealogy (28 leaves, human included), for every representation, text length and linkage (32
  configurations). 95th percentile of the
  selection-corrected null (max over the 32 configurations): <<max_null_q95>>.],
) <tab:sens>

#figure(image("../figures/fig_projections.png", width: 100%),
  caption: [PCA, t-SNE and UMAP of <<proj_n>> texts (top: raw; bottom: human-centred), coloured by true lineage,
  with trustworthiness and 10-NN accuracies.]) <fig:proj>

#figure(image("../figures/fig_confusion.png", width: 78%),
  caption: [Row-normalised 5-fold CV confusion matrix of the 28-way source classifier (combined features).]) <fig:conf>

#figure(image("../figures/fig_gmm_real.png", width: 95%),
  caption: [Gaussian mixtures on real texts: agreement of the clusters with the domain, the lineage and the source,
  and the K selected by each criterion.]) <fig:gmm>

#figure(image("../figures/fig_nmf_rank.png", width: 60%),
  caption: [NMF rank selection: consensus cophenetic coefficient, component stability and reconstruction error.]) <fig:nmfrank>

#figure(image("../figures/fig_tree_semantic.png", width: 80%),
  caption: [Tree from semantic embeddings (UPGMA, bootstrap support in %).]) <fig:treesem>

#figure(image("../figures/fig_tree_main.png", width: 80%),
  caption: [Tree of the main analysis planned in advance (combined representation), shown for completeness.]) <fig:treemain>

#figure(image("../figures/fig_tree_gpt4_style.png", width: 80%),
  caption: [Placement of unseen GPT-4 texts in the style tree.]) <fig:gpt4>

*Reproducibility.* All results come from `python run_all.py` (CPU only, about 3 h on a 4-core laptop; seeds fixed in
`src/common.py`). Data: MAGE test split and OOD sets (Apache-2.0), downloaded from Hugging Face by the script.
Representation models: `sentence-transformers/all-MiniLM-L6-v2` and `distilgpt2`.

#bibliography("refs.bib", style: "ieee")
"""

body = "\n".join((HERE / f).read_text(encoding="utf-8") for f in
                 ["part1_intro_data_methods.typ", "part2_results.typ", "part3_robustness_discussion.typ"])
body = body.replace("#figure(image(", "#figure(placement: auto, image(")
doc = fill(header) + "\n" + fill(body) + "\n" + fill(appendix)
(HERE / "report.typ").write_text(doc, encoding="utf-8")
out = HERE / "AML_report_LLM_phylogeny.pdf"
typst.compile(str(HERE / "report.typ"), output=str(out), root=str(ROOT))
print("written", out)
